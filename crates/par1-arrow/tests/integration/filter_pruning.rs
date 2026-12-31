//! End-to-end differential tests for row filters, explicit [`Rows`]
//! selections, row-group statistics pruning, `Columns::None` with filter-only
//! columns,
//! `set_row_group_filter_enabled`, and static/dynamic global `OFFSET`/`LIMIT`
//! across `ParquetReader` and `ParquetScan::poll_batch`.

use crate::common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::types::Float16Type;
use arrow_array::*;
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Fields};
use bytes::Bytes;
use common::reference_eval::{
    RefGroupEntry, ReferenceQuery, assert_batches_eq_exact, evaluate_file, schema_of,
};
use par1_arrow::reader::*;
use par1_format::metadata::{
    FileProperties, MetadataOptions, RowGroupMetadata, decode_footer, encode_footer,
};
use par1_format::schema::{SchemaDescriptor, SchemaType};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    ColumnOrder, ConvertedType, DecimalType, IntType, LogicalType, PhysicalType, Repetition,
    SortOrder,
};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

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
    mutate: impl FnOnce(&mut FileProperties, &mut Arc<SchemaDescriptor>, &mut [RowGroupMetadata]),
) -> Bytes {
    let meta = decode_footer(bytes, &MetadataOptions::new()).unwrap();
    let mut properties = meta.properties().clone();
    let mut schema = Arc::clone(meta.schema_ptr());
    let mut row_groups = meta.row_groups().to_vec();
    mutate(&mut properties, &mut schema, &mut row_groups);
    let mut out = bytes.to_vec();
    encode_footer(&mut out, &properties, &schema, &row_groups, false).unwrap();
    Bytes::from(out)
}

fn answer_io(decoder: &mut ParquetScan, source: &dyn ReadAt) {
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert!(!reqs.is_empty(), "NeedIo with no drained requests");
    for req in reqs {
        let data = source.read_at(req.range).unwrap();
        decoder.complete(req.id, data).unwrap();
    }
}

fn run_poll_batch(
    mut decoder: ParquetScan,
    source: &dyn ReadAt,
) -> (Vec<RecordBatch>, Vec<(usize, SkipReason)>, ScanMetrics) {
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => batches.push(batch),
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => answer_io(&mut decoder, source),
            ScanPoll::Finished => break,
        }
    }
    (batches, skips, decoder.metrics())
}

/// Runs `query` via `ParquetReader` and `ParquetScan::poll_batch`
/// across `batch_sizes` and asserts bit-exact equivalence against
/// `common::reference_eval::evaluate_file`.
fn assert_matches_reference(
    source: &Bytes,
    meta: &ParquetFile,
    query: &ReferenceQuery,
    batch_sizes: &[usize],
    label: &str,
) {
    let expected = evaluate_file(source, meta, query).unwrap();
    for &batch_size in batch_sizes {
        let options = || {
            let mut opts = ScanOptions::new()
                .with_columns(query.columns.clone())
                .with_offset(query.offset)
                .with_batch_size(batch_size)
                .with_filters(query.filters.clone());
            if query.row_groups.is_some() {
                opts = opts.with_rows(query.to_rows());
            }
            if let Some(limit) = query.limit {
                opts = opts.with_limit(limit);
            }
            opts
        };

        // 1) ParquetReader
        let reader_batches: Vec<RecordBatch> = meta
            .scan(options())
            .map(|r| r.into_reader(source.clone()))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_batches_eq_exact(
            &reader_batches,
            &expected.batches,
            &format!("{label} [ParquetReader bs={batch_size}]"),
        );

        // 2) ParquetScan::poll_batch
        let (pb_batches, _, _) = run_poll_batch(meta.scan(options()).unwrap(), source);
        assert_batches_eq_exact(
            &pb_batches,
            &expected.batches,
            &format!("{label} [poll_batch bs={batch_size}]"),
        );
    }
}

struct MutableDynamicFilter {
    generation: AtomicU64,
    state: Mutex<(Option<ValuePredicate>, bool)>,
}

impl MutableDynamicFilter {
    fn new(initial: Option<ValuePredicate>) -> Arc<Self> {
        Self::with_null_allowed(initial, false)
    }

    fn with_null_allowed(initial: Option<ValuePredicate>, null_allowed: bool) -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            state: Mutex::new((initial, null_allowed)),
        })
    }

    fn set(&self, pred: Option<ValuePredicate>) {
        self.set_with_null_allowed(pred, false);
    }

    fn set_with_null_allowed(&self, pred: Option<ValuePredicate>, null_allowed: bool) {
        let mut slot = self.state.lock().unwrap();
        *slot = (pred, null_allowed);
        self.generation.fetch_add(1, Ordering::SeqCst);
    }
}

impl DynamicPredicateSource for MutableDynamicFilter {
    fn snapshot(&self) -> PredicateSnapshot {
        let state = self.state.lock().unwrap();
        PredicateSnapshot::new(self.generation.load(Ordering::SeqCst), state.0.clone())
            .with_null_allowed(state.1)
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }
}

struct TracingArrayFilter {
    tag: &'static str,
    trace: Arc<Mutex<Vec<&'static str>>>,
    null_matches: bool,
    predicate: fn(&dyn Array) -> BooleanArray,
}

impl ColumnFilter for TracingArrayFilter {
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

#[test]
fn duplicate_reordered_plan_selections_offset_limit_and_mutations() {
    let bytes = three_rg_int_file();
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let entries = vec![
        RefGroupEntry::all(1).with_ranges([0..1, 2..3]),
        RefGroupEntry::all(1)
            .with_ranges([1..2, 3..4])
            .with_apply_filters(false),
        RefGroupEntry::all(2).with_ranges([0..2, 3..4]),
        RefGroupEntry::all(1),
        RefGroupEntry::all(0).with_ranges(std::iter::once(1..3)),
    ];
    let rows = Rows::builder()
        .row_group(1, [0..1, 2..3])
        .row_group_unfiltered(1, [1..2, 3..4])
        .row_group(2, [0..2, 3..4])
        .row_group(1, ..)
        .row_group(0, 1..3)
        .build();
    let filter = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("id".into()),
        ValuePredicate::Range {
            lower: Some((ScalarValue::Int32(11), true)),
            upper: Some((ScalarValue::Int32(22), true)),
        },
    ));

    // Full static/dynamic check against reference_eval with OFFSET 1 LIMIT 1 and broader limits.
    for (offset, limit) in [(1, Some(1)), (0, None), (2, Some(3)), (5, Some(10))] {
        let mut q = ReferenceQuery::new()
            .with_entries(entries.clone())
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
    let mut decoder = meta
        .scan(
            ScanOptions::new()
                .with_rows(rows)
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
            ScanPoll::Ready(batch) => {
                actual_batches.push(batch);
                if !mutated {
                    mutated = true;
                    // Skip remaining occurrences of RG 1 (occ 1 and occ 3).
                    assert!(decoder.skip_row_group(1));
                    // Tighten remaining limit to 3 rows after this first row.
                    decoder.tighten_limit(3);
                }
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => answer_io(&mut decoder, &bytes),
            ScanPoll::Finished => break,
        }
    }

    // Expected: RG 1 occ 0 -> [12]; RG 1 occ 1 -> CallerSkipped;
    // RG 2 -> selection [20, 21, 23] & id<=22 -> [20, 21];
    // RG 1 occ 3 -> CallerSkipped;
    // RG 0 -> selection [1, 2] with filter disabled -> [1] (limit 3 reached!).
    let expected_entries = vec![
        entries[0].clone(),
        entries[2].clone(),
        entries[4].clone().with_apply_filters(false),
    ];
    let expected_q = ReferenceQuery::new()
        .with_entries(expected_entries)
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

#[test]
fn rg_fully_consumed_by_offset_advances_exact_remainder_to_fully_matched_next_rg() {
    let bytes = three_rg_int_file();
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Filter `id >= 2`:
    // - RG 0 ([0, 1, 2, 3]): Partial -> 2 survivors [2, 3], 100% consumed by OFFSET 3!
    // - RG 1 ([10, 11, 12, 13]): AllMatched (fully_matched static RG!) -> must see remaining OFFSET 1
    //   (NOT 3, and NOT preempted before RG 0!), emitting [11, 12] under LIMIT 2!
    let filter = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("id".into()),
        ValuePredicate::Range {
            lower: Some((ScalarValue::Int32(2), true)),
            upper: None,
        },
    ));
    let query = ReferenceQuery::new()
        .with_filter(filter.clone())
        .with_offset(3)
        .with_limit(2);
    assert_matches_reference(&bytes, &meta, &query, &[1, 2, 8], "offset consumes rg0");

    // Verify exact SkipReason::OffsetSkipped on RG 0 and LimitReached on RG 2.
    let dec = meta
        .scan(
            ScanOptions::new()
                .with_filter(filter)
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
}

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
    let meta = ParquetFile::open(&counting, OpenOptions::default()).unwrap();
    counting.reset_counts();

    let dyn_filter = MutableDynamicFilter::new(None);
    let mut decoder = meta
        .scan(
            ScanOptions::new()
                .with_filter(ScanFilter::dynamic(
                    ColumnSelector::Name("x".into()),
                    dyn_filter.clone(),
                ))
                .with_batch_size(4),
        )
        .unwrap();

    // Window 0 (rows 0..4): dynamic filter is None -> emits [0, 5, 10, 15].
    let first = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => answer_io(&mut decoder, &counting),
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
    dyn_filter.set(Some(ValuePredicate::Range {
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Fixed order: Batch registered FIRST, ColumnEval registered SECOND.
    let trace_fixed = Arc::new(Mutex::new(Vec::new()));
    let tf1 = Arc::clone(&trace_fixed);
    let tf2 = Arc::clone(&trace_fixed);
    let filters_fixed = vec![
        ScanFilter::Batch {
            columns: Columns::names(["a", "b"]),
            filter: Arc::new(move |b: &RecordBatch| {
                tf1.lock().unwrap().push("batch");
                let col_a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                Ok((0..col_a.len())
                    .map(|i| Some(col_a.value(i) >= 2))
                    .collect())
            }),
        },
        ScanFilter::Column {
            column: ColumnSelector::Name("b".into()),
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

    let dec_fixed = meta
        .scan(
            ScanOptions::new()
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
        ScanFilter::Batch {
            columns: Columns::names(["a", "b"]),
            filter: Arc::new(move |b: &RecordBatch| {
                ta1.lock().unwrap().push("batch");
                let col_a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                Ok((0..col_a.len())
                    .map(|i| Some(col_a.value(i) >= 2))
                    .collect())
            }),
        },
        ScanFilter::Column {
            column: ColumnSelector::Name("b".into()),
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
    let dec_adapt = meta
        .scan(
            ScanOptions::new()
                .with_filters(filters_adapt)
                .with_filter_order(FilterOrder::Adaptive),
        )
        .unwrap();
    let _ = run_poll_batch(dec_adapt, &bytes);
    assert_eq!(*trace_adapt.lock().unwrap(), vec!["col_eval", "batch"]);
}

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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // UInt8 Eq(-1) + null_allowed = true -> keeps NULL rows only (RG 1 pruned!).
    let q1 = ReferenceQuery::new().with_filter(
        ColumnPredicate::new(
            ColumnSelector::Name("u".into()),
            ValuePredicate::Eq(ScalarValue::Int64(-1)),
        )
        .or_null()
        .into(),
    );
    assert_matches_reference(&bytes, &meta, &q1, &[1, 3, 8], "uint8 eq(-1) null_allowed");

    // IsNull AND Eq(7, null_allowed = true) -> keeps NULL rows only.
    let q2 = ReferenceQuery::new().with_filters([
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("u".into()),
            ValuePredicate::IsNull,
        )),
        ColumnPredicate::new(
            ColumnSelector::Name("u".into()),
            ValuePredicate::Eq(ScalarValue::Int32(7)),
        )
        .or_null()
        .into(),
    ]);
    assert_matches_reference(&bytes, &meta, &q2, &[1, 3, 8], "is_null AND eq(7, true)");
}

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
    let td_bytes = rewrite_footer(&raw_type_defined, |file_meta, _, row_groups| {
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
    let td_meta = ParquetFile::open(&td_bytes, OpenOptions::default()).unwrap();

    // NotEq(5.0) on RG 0 (min == max == 5.0, nan_count == None) MUST return the NaN row!
    assert_matches_reference(
        &td_bytes,
        &td_meta,
        &ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("f".into()),
            ValuePredicate::NotEq(ScalarValue::Float32(5.0)),
        ))),
        &[1, 4],
        "float NotEq(5.0) with nan_count=None",
    );

    // [NaN, NULL] + IsNotNull -> keeps NaN rows, excludes NULL!
    assert_matches_reference(
        &td_bytes,
        &td_meta,
        &ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("f".into()),
            ValuePredicate::IsNotNull,
        ))),
        &[1, 4],
        "float [NaN, NULL] IsNotNull",
    );

    // IEEE_754_TOTAL_ORDER -0.0-only RG + Eq(+0.0) -> preserves -0.0 sign bits!
    let raw_ieee = write_parquet_rgs(&[rg1]);
    let ieee_bytes = rewrite_footer(&raw_ieee, |file_meta, _, row_groups| {
        file_meta.set_column_orders(Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]));
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(
                Some(StatValue::from(-0.0f32)),
                Some(StatValue::from(-0.0f32)),
            )
            .with_null_count(Some(0)),
        ));
    });
    let ieee_meta = ParquetFile::open(&ieee_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &ieee_bytes,
        &ieee_meta,
        &ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("f".into()),
            ValuePredicate::Eq(ScalarValue::Float32(0.0)),
        ))),
        &[1, 4],
        "IEEE_754_TOTAL_ORDER -0.0 == +0.0 sign bits",
    );
}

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
    let meta = ParquetFile::open(&bytes, open_cfg).unwrap();

    // `s < U+10000`: invalid byte [F1] replaces to U+FFFD (< U+10000), so it MUST match!
    let q = ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("s".into()),
        ValuePredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from("\u{10000}".as_bytes().to_vec())),
                false,
            )),
        },
    )));
    assert_matches_reference(&bytes, &meta, &q, &[1, 4], "utf8 replace s < U+10000");
}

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
    let dec_bytes = rewrite_footer(&dec_raw, |file_meta, schema, row_groups| {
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
        *schema = Arc::new(SchemaDescriptor::new(root));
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
    let dec_meta = ParquetFile::open(&dec_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &dec_bytes,
        &dec_meta,
        &ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("d".into()),
            ValuePredicate::Eq(ScalarValue::Int128(127)),
        ))),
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
    let mr150_bytes = rewrite_footer(&str_raw, |file_meta, _, row_groups| {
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
    let mr150_meta = ParquetFile::open(&mr150_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &mr150_bytes,
        &mr150_meta,
        &ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("s".into()),
            ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"target"))),
        ))),
        &[4],
        "PARQUET-251 1.5.0 ignores corrupt min==max",
    );

    // 1.5.0-cdh5.5.0 with valid min==max="target" DOES prune "other" with 0 data bytes read!
    let cdh_bytes = rewrite_footer(&str_raw, |file_meta, _, row_groups| {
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
    let cdh_meta = ParquetFile::open(&cdh_source, OpenOptions::default()).unwrap();
    cdh_source.reset_counts();
    let cdh_dec = cdh_meta
        .scan(
            ScanOptions::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("s".into()),
                ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
            ))),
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
    let empty_dec_bytes = rewrite_footer(&bin_raw, |file_meta, schema, row_groups| {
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
        file_meta.set_column_orders(Some(FileProperties::column_orders_for(&sd)));
        *schema = sd;
        file_meta.set_key_value_metadata(None);
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(Some(StatValue::new(&[])), Some(StatValue::new(&[0x05])))
                .with_null_count(Some(0)),
        ));
    });
    let empty_dec_meta = ParquetFile::open(&empty_dec_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &empty_dec_bytes,
        &empty_dec_meta,
        &ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("dec".into()),
            ValuePredicate::Eq(ScalarValue::Int128(0)),
        ))),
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
    let f16_meta = ParquetFile::open(&f16_bytes, OpenOptions::default()).unwrap();
    for null_allowed in [false, true] {
        assert_matches_reference(
            &f16_bytes,
            &f16_meta,
            &ReferenceQuery::new().with_filter(
                ColumnPredicate::new(
                    ColumnSelector::Name("h".into()),
                    ValuePredicate::Eq(ScalarValue::Float32(1.0001)),
                )
                .with_null_allowed(null_allowed)
                .into(),
            ),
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
    let u8_wrap_bytes = rewrite_footer(&i32_raw, |file_meta, schema, row_groups| {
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
        file_meta.set_column_orders(Some(FileProperties::column_orders_for(&sd)));
        *schema = sd;
        file_meta.set_key_value_metadata(None);
        row_groups[0].column_mut(0).set_statistics(Some(
            Statistics::new(Some(StatValue::from(1u32)), Some(StatValue::from(256u32)))
                .with_null_count(Some(0)),
        ));
    });
    let u8_wrap_meta = ParquetFile::open(&u8_wrap_bytes, OpenOptions::default()).unwrap();
    assert_matches_reference(
        &u8_wrap_bytes,
        &u8_wrap_meta,
        &ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("u".into()),
            ValuePredicate::Eq(ScalarValue::Int32(0)),
        ))),
        &[2],
        "INT32 UINT_8 wrapping 256 -> 0",
    );
}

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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Test both FilterAndOutput (Columns::All) and FilterOnly (Columns::names(["k"]) & None).
    for proj in [Columns::All, Columns::names(["k"]), Columns::None] {
        // s.x == 0: MUST match row 0 ONLY (row 1 has s = NULL -> logically NULL!).
        assert_matches_reference(
            &bytes,
            &meta,
            &ReferenceQuery::new()
                .with_columns(proj.clone())
                .with_filter(ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Path(vec!["s".into(), "x".into()]),
                    ValuePredicate::Eq(ScalarValue::Int32(0)),
                ))),
            &[1, 3],
            &format!("struct s.x == 0 proj={proj:?}"),
        );

        // s.x IS NULL: MUST match row 1 ONLY!
        assert_matches_reference(
            &bytes,
            &meta,
            &ReferenceQuery::new()
                .with_columns(proj.clone())
                .with_filter(ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Path(vec!["s".into(), "x".into()]),
                    ValuePredicate::IsNull,
                ))),
            &[1, 3],
            &format!("struct s.x IS NULL proj={proj:?}"),
        );
    }

    // Verify original parent & child validity buffers remain intact on Columns::All
    // when selecting row 1 via `s.x IS NULL`.
    let reader = meta
        .scan(
            ScanOptions::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Path(vec!["s".into(), "x".into()]),
                ValuePredicate::IsNull,
            ))),
        )
        .map(|r| r.into_reader(bytes))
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

#[test]
fn projection_none_batch_list_map_column_eval_stats_skip_and_fully_matched_bypass() {
    // A) Columns::None + FilterOnly across 3 RGs with OFFSET + LIMIT.
    let bytes = three_rg_int_file();
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let q_none = ReferenceQuery::new()
        .with_columns(Columns::None)
        .with_filter(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("id".into()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(2), true)),
                upper: Some((ScalarValue::Int32(21), true)),
            },
        )))
        .with_offset(1)
        .with_limit(5);
    assert_matches_reference(
        &bytes,
        &meta,
        &q_none,
        &[1, 2, 8],
        "Columns::None + FilterOnly + offset/limit",
    );

    // B) RG stats skip (0 data bytes read) AND fully_matched FilterOnly chunk bypass!
    // RG 0: id in [0..3], RG 1: id in [10..13], RG 2: id in [20..23].
    // Project ONLY `tag` (OutputOnly), filter on `id >= 10 AND id <= 15` (FilterOnly):
    // - RG 0 -> StatsPruned (0 bytes read!)
    // - RG 1 -> AllMatched (fully_matched: ONLY `tag` chunk read, `id` FilterOnly chunk NOT fetched!)
    // - RG 2 -> StatsPruned (0 bytes read!)
    let counting = CountingSource::new(bytes.clone());
    let c_meta = ParquetFile::open(&counting, OpenOptions::default()).unwrap();
    counting.reset_counts();
    let tag_leaf = c_meta.leaf_mapping().leaf_for_name("tag").unwrap();
    let rg1_tag_bytes = c_meta
        .row_group(1)
        .unwrap()
        .column(ColumnSelector::leaf(tag_leaf))
        .unwrap()
        .total_compressed_size() as u64;

    let dec = c_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["tag"]))
                .with_filter(ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Name("id".into()),
                    ValuePredicate::Range {
                        lower: Some((ScalarValue::Int32(10), true)),
                        upper: Some((ScalarValue::Int32(15), true)),
                    },
                ))),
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

    // C) ScanFilter::Batch on repeated List & Map + ScanFilter::ColumnEval (null_matches true/false).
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
    let nested_meta = ParquetFile::open(&nested_bytes, OpenOptions::default()).unwrap();

    // Keep rows where list is non-empty OR map is null, AND ColumnEval on `v` (`v >= 5`, null_matches=true).
    let batch_filter = ScanFilter::Batch {
        columns: Columns::names(["xs", "mp"]),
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
    let col_eval_filter = ScanFilter::Column {
        column: ColumnSelector::Name("v".into()),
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
        "ScanFilter::Batch(List/Map) + ColumnEval(null_matches=true)",
    );
}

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
    let meta = ParquetFile::open(&bytes, open_cfg).unwrap();

    // Sparse filter (matches ~1/5 of rows via In) forces multiple windows to coalesce
    // into batches of size 3 and 7 across Utf8View, BinaryView, and Dictionary.
    let sparse_filter = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("id".into()),
        ValuePredicate::In(Arc::from([
            ScalarValue::Int32(1),
            ScalarValue::Int32(6),
            ScalarValue::Int32(11),
            ScalarValue::Int32(16),
            ScalarValue::Int32(21),
            ScalarValue::Int32(26),
            ScalarValue::Int32(31),
            ScalarValue::Int32(36),
        ])),
    ));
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
    let dec = meta
        .scan(
            ScanOptions::new()
                .with_pruning(no_stats)
                .with_filter(ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Name("id".into()),
                    ValuePredicate::Eq(ScalarValue::Int32(999)),
                ))),
        )
        .unwrap();
    let (out, skips, metrics) = run_poll_batch(dec, &bytes);
    assert!(out.is_empty());
    assert_eq!(skips, vec![(0, SkipReason::FilteredOut)]);
    assert_eq!(metrics.row_groups_read, 1);
    assert_eq!(metrics.row_groups_pruned, 0);
}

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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let filter = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("x".into()),
        ValuePredicate::Range {
            lower: Some((ScalarValue::Int32(1), true)),
            upper: None,
        },
    ));

    for (tighten_to, expected_extra) in [
        (0usize, vec![]),
        (1, vec![50]),
        (2, vec![50, 60]),
        (4, vec![50, 60, 70, 80]),
    ] {
        let mut dec = meta
            .scan(
                ScanOptions::new()
                    .with_filter(filter.clone())
                    .with_batch_size(4),
            )
            .unwrap();
        let first = loop {
            match dec.poll_batch().unwrap() {
                ScanPoll::Ready(b) => break b,
                ScanPoll::NeedIo => answer_io(&mut dec, &bytes),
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
    // emit 2 rows (`0..2`), then `tighten_limit(3)` and drain via `poll_batch()`.
    // The tightened static budget must yield the 3 remaining rows at `7..10`.
    let rows = Rows::builder().row_group(0, [0..2, 7..12]).build();
    let mut static_dec = meta
        .scan(ScanOptions::new().with_rows(rows).with_batch_size(2))
        .unwrap();
    let b0 = loop {
        match static_dec.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => answer_io(&mut static_dec, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(b0.num_rows(), 2);
    static_dec.tighten_limit(3);
    let (rest_batches, _, _) = run_poll_batch(static_dec, &bytes);
    let rest_vals: Vec<i32> = rest_batches
        .iter()
        .flat_map(|b| {
            let a = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(rest_vals, vec![60, 70, 80]);
}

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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let dyn_source = MutableDynamicFilter::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int64(10), true)),
        upper: Some((ScalarValue::Int64(85), true)),
    }));
    let filters = vec![
        // Intentionally put Batch and ColumnEval first so Adaptive reorders them.
        ScanFilter::Batch {
            columns: Columns::names(["id", "score"]),
            filter: Arc::new(|b: &RecordBatch| {
                let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                let scores = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
                Ok((0..b.num_rows())
                    .map(|i| Some((ids.value(i) as i64 + scores.value(i)) % 3 != 0))
                    .collect())
            }),
        },
        ScanFilter::Column {
            column: ColumnSelector::Name("payload".into()),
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
        ScanFilter::dynamic(
            ColumnSelector::Name("score".into()),
            Arc::clone(&dyn_source) as Arc<dyn DynamicPredicateSource>,
        ),
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("opt_tag".into()),
            ValuePredicate::IsNotNull,
        )),
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("opt_tag".into()),
            ValuePredicate::In(Arc::from([
                ScalarValue::Bytes(Bytes::from_static(b"t1")),
                ScalarValue::Bytes(Bytes::from_static(b"t3")),
                ScalarValue::Bytes(Bytes::from_static(b"t4")),
            ])),
        )),
    ];

    let entries = vec![
        RefGroupEntry::all(0).with_ranges([0..150, 210..390]),
        RefGroupEntry::all(1).with_ranges(std::iter::once(50..350)),
        RefGroupEntry::all(2),
    ];

    for (columns, offset, limit, label) in [
        (
            Columns::names(["id", "payload"]),
            0usize,
            None,
            "adaptive_full",
        ),
        (
            Columns::names(["id", "score", "payload"]),
            17usize,
            Some(45),
            "adaptive_offset_limit",
        ),
        (Columns::None, 5usize, Some(30), "adaptive_proj_none"),
    ] {
        let query = ReferenceQuery {
            columns: columns.clone(),
            row_groups: Some(entries.clone()),
            offset,
            limit,
            filters: filters.clone(),
        };
        let expected = evaluate_file(&bytes, &meta, &query).unwrap();

        for &batch_size in &[32usize, 128, 512] {
            for policy in [
                FetchPolicy::Eager,
                FetchPolicy::FilterFirst,
                FetchPolicy::Adaptive,
            ] {
                let mut options = ScanOptions::new()
                    .with_columns(columns.clone())
                    .with_rows(query.to_rows())
                    .with_offset(offset)
                    .with_batch_size(batch_size)
                    .with_filters(filters.clone())
                    .with_filter_order(FilterOrder::Adaptive)
                    .with_fetch_policy(policy);
                if let Some(lim) = limit {
                    options = options.with_limit(lim);
                }
                let (got, _, _) = run_poll_batch(meta.scan(options).unwrap(), &bytes);
                assert_batches_eq_exact(
                    &got,
                    &expected.batches,
                    &format!("{label} [poll_batch policy={policy:?} bs={batch_size}]"),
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Register Batch FIRST, then IsNull (keeps only row 4 where fixed_col == 50),
    // then fixed-width Eq(999) (drops row 4 -> 0 survivors before Batch!).
    let batch_calls_adaptive = Arc::new(AtomicU64::new(0));
    let bca = Arc::clone(&batch_calls_adaptive);
    let make_filters = |counter: Arc<AtomicU64>| {
        vec![
            ScanFilter::Batch {
                columns: Columns::names(["opt_col", "fixed_col"]),
                filter: Arc::new(move |b: &RecordBatch| {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok(BooleanArray::from(vec![true; b.num_rows()]))
                }),
            },
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("fixed_col".into()),
                ValuePredicate::Eq(ScalarValue::Int32(999)),
            )),
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("opt_col".into()),
                ValuePredicate::IsNull,
            )),
        ]
    };

    // Adaptive: IsNull (tier 0) -> fixed_col Eq(999) (tier 2) eliminates all rows,
    // so Batch (tier 5) is short-circuited and NEVER invoked!
    let mut no_stats = PruningOptions::ALL;
    no_stats.row_group_stats = false;
    no_stats.page_index = false;
    let dec_adapt = meta
        .scan(
            ScanOptions::new()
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
    let dec_fixed = meta
        .scan(
            ScanOptions::new()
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
fn adaptive_reorders_within_rg_and_across_rgs() {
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Two ColumnEval filters on the same tier (tier 4, same column "a" vs "b"):
    // - Filter 0 ("unselective"): passes 100% of rows (0 drops)
    // - Filter 1 ("selective"): keeps only 5% of rows (drops 95%)
    // Cold-start places Filter 0 first because both are tier 4 on identical-size
    // columns (or registration id 0 < id 1).
    let make_eval_filters = |trace: Arc<Mutex<Vec<&'static str>>>| {
        let t0 = Arc::clone(&trace);
        let t1 = Arc::clone(&trace);
        vec![
            ScanFilter::Column {
                column: ColumnSelector::Name("a".into()),
                filter: Arc::new(TracingArrayFilter {
                    tag: "unselective",
                    trace: t0,
                    null_matches: false,
                    predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
                }),
            },
            ScanFilter::Column {
                column: ColumnSelector::Name("b".into()),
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
    let dec_rg = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_group(0))
                .with_batch_size(128)
                .with_filters(make_eval_filters(Arc::clone(&intra_trace)))
                .with_filter_order(FilterOrder::Adaptive)
                .with_fetch_policy(FetchPolicy::Eager),
        )
        .unwrap();
    let (rg0_batches, _, rg0_metrics) = run_poll_batch(dec_rg, &bytes);
    let rg0_rows: usize = rg0_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rg0_rows, 26); // 0, 20, 40, ..., 500 -> 26 rows
    assert_eq!(rg0_metrics.rows_emitted, 26);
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

    // 2. Cross-RG propagation in poll_batch():
    let batch_trace = Arc::new(Mutex::new(Vec::new()));
    let dec_batch = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_groups([0, 1]))
                .with_batch_size(512)
                .with_filters(make_eval_filters(Arc::clone(&batch_trace)))
                .with_filter_order(FilterOrder::Adaptive)
                .with_fetch_policy(FetchPolicy::Eager),
        )
        .unwrap();
    let _ = run_poll_batch(dec_batch, &bytes);
    assert_eq!(
        *batch_trace.lock().unwrap(),
        vec!["unselective", "selective", "selective", "unselective"],
        "poll_batch must propagate filter feedback from RG 0 to RG 1"
    );

    // 3. FilterOrder::Fixed never reorders even across windows or RGs:
    let fixed_trace = Arc::new(Mutex::new(Vec::new()));
    let dec_fixed = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_groups([0, 1]))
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
fn mid_load_dynamic_filter_generation_bump_invalidates_stale_adaptive_prior() {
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    struct CountingPassEval(Arc<AtomicU64>);
    impl ColumnFilter for CountingPassEval {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(BooleanArray::from(vec![true; values.len()]))
        }
    }

    // Filter 0: ColumnEval on `b` (0 drops on RG 0 -> Bucket 2 in prior_feedback).
    // Filter 1: DynamicColumn on `a` (starts `a >= 0`, 0 drops on RG 0 -> Bucket 2
    // in prior_feedback; bumped to `a == -999` while RG 1 is awaiting I/O).
    let dyn_filter = MutableDynamicFilter::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int32(0), true)),
        upper: None,
    }));
    let eval_calls = Arc::new(AtomicU64::new(0));
    let filters = vec![
        ScanFilter::Column {
            column: ColumnSelector::Name("b".into()),
            filter: Arc::new(CountingPassEval(Arc::clone(&eval_calls))),
        },
        ScanFilter::dynamic(
            ColumnSelector::Name("a".into()),
            Arc::clone(&dyn_filter) as Arc<dyn DynamicPredicateSource>,
        ),
    ];

    let mut no_stats = PruningOptions::ALL;
    no_stats.row_group_stats = false;
    no_stats.page_index = false;
    let mut dec = meta
        .scan(
            ScanOptions::new()
                .with_batch_size(32)
                .with_filters(filters)
                .with_filter_order(FilterOrder::Adaptive)
                .with_fetch_policy(FetchPolicy::Eager)
                .with_pruning(no_stats),
        )
        .unwrap();

    // 1. Complete RG 0 via poll_batch().
    let mut rg0_rows = 0usize;
    while rg0_rows < 256 {
        match dec.poll_batch().unwrap() {
            ScanPoll::Ready(b) => rg0_rows += b.num_rows(),
            ScanPoll::NeedIo => answer_io(&mut dec, &bytes),
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(rg0_rows, 256);
    assert!(eval_calls.load(Ordering::SeqCst) > 0);

    // 2. Poll once more: finalizes RG 0 (recording prior_feedback) and enters
    //    RG 1 loading (`FilterRuntime::new` captures prior_feedback + gen 0).
    assert!(matches!(dec.poll_batch().unwrap(), ScanPoll::NeedIo));

    // 3. Tighten DynamicPredicateSource AFTER RG 1 FilterRuntime was built and BEFORE
    //    RG 1 window 0 runs.
    eval_calls.store(0, Ordering::SeqCst);
    dyn_filter.set(Some(ValuePredicate::Eq(ScalarValue::Int32(-999))));

    // RG 1 window 0 (32 rows, below MIN_ADAPTIVE_SAMPLES) must detect generation
    // 0 -> 1 before evaluating filters, invalidate the stale Bucket 2 prior for
    // DynamicColumn (promoting it to Bucket 1 ahead of Bucket 2 ColumnEval), run
    // DynamicColumn first, drop every row, and short-circuit ColumnEval so it
    // runs 0 times across all windows of RG 1.
    answer_io(&mut dec, &bytes);
    let (rg1_batches, rg1_skips, _) = run_poll_batch(dec, &bytes);
    let rg1_rows: usize = rg1_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rg1_rows, 0);
    assert_eq!(rg1_skips, vec![(1, SkipReason::FilteredOut)]);
    assert_eq!(
        eval_calls.load(Ordering::SeqCst),
        0,
        "mid-load dynamic generation bump must invalidate stale prior before window 0"
    );
}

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

    let filter = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("cat".into()),
        ValuePredicate::Eq(sv_str("never-present")),
    ));

    // Both FilterOnly (`payload` only) and FilterAndOutput (`All`) skip every
    // RLE_DICTIONARY data page with 0 matches, bypassing decompression & CRC!
    for projection in [Columns::names(["payload"]), Columns::All] {
        let meta = ParquetFile::open(&corrupt, OpenOptions::default()).unwrap();
        let dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(projection.clone())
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
    let meta = ParquetFile::open(&corrupt, OpenOptions::default()).unwrap();
    let err = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_pruning(no_dict_pruning)
                .with_verify_checksums(true)
                .with_filter(filter),
        )
        .map(|r| r.into_reader(corrupt))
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

    // Data Page V2 optional column with all-non-null definition levels still
    // skips value-payload decompression when `null_allowed == true` by checking
    // the uncompressed V2 definition levels instead of trusting `num_nulls`.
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
    let absent_or_null: ScanFilter = ColumnPredicate::new(
        ColumnSelector::Name("cat".into()),
        ValuePredicate::Eq(sv_str("absent")),
    )
    .or_null()
    .into();

    // Clean V2 file with checksums enabled: 0 rows, only dictionary page decompressed.
    let v2_clean_meta = ParquetFile::open(&v2_clean, OpenOptions::default()).unwrap();
    let v2_clean_dec = v2_clean_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(200)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_filter(absent_or_null.clone()),
        )
        .unwrap();
    let (v2_clean_batches, _, v2_clean_metrics) = run_poll_batch(v2_clean_dec, &v2_clean);
    assert_eq!(
        v2_clean_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        0
    );
    assert!(v2_clean_metrics.pages_decompressed <= 1);

    // Corrupt Snappy value payloads with verify_checksums=false still return 0
    // rows without decompressing any data page's value payload.
    let v2_corrupt_meta = ParquetFile::open(&v2_corrupt, OpenOptions::default()).unwrap();
    let v2_corrupt_dec = v2_corrupt_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(200)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(false)
                .with_filter(absent_or_null.clone()),
        )
        .unwrap();
    let (v2_batches, _, v2_metrics) = run_poll_batch(v2_corrupt_dec, &v2_corrupt);
    assert_eq!(
        v2_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        0
    );
    assert!(v2_metrics.pages_decompressed <= 1);

    // With verify_checksums=true, reading V2 definition levels enforces page CRC.
    let v2_crc_err = v2_corrupt_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(200)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_filter(absent_or_null),
        )
        .map(|r| r.into_reader(v2_corrupt))
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap_err();
    assert!(
        matches!(
            v2_crc_err.kind(),
            par1_arrow::reader::ParquetErrorKind::ChecksumMismatch { .. }
        ),
        "expected ChecksumMismatch when verify_checksums=true on corrupt V2 page, got {v2_crc_err:?}"
    );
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Test single_hit (Eq), multi_hit (In / Range), NotEq with NULL/NaN, and
    // float ±0.0 preserving exact sign bits in output!
    let cases: Vec<(&str, Columns, Vec<ScanFilter>)> = vec![
        (
            "single_hit_rle_filter_only",
            Columns::names(["payload"]),
            vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("k_rle".into()),
                ValuePredicate::Eq(ScalarValue::Int32(3)),
            ))],
        ),
        (
            "single_hit_bp_filter_and_output",
            Columns::All,
            vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("k_bp".into()),
                ValuePredicate::Eq(ScalarValue::Int32(5)),
            ))],
        ),
        (
            "multi_hit_in_utf8_filter_only",
            Columns::names(["payload"]),
            vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("s".into()),
                ValuePredicate::In(Arc::from([
                    sv_str("tag-01"),
                    sv_str("tag-05"),
                    sv_str("tag-09"),
                ])),
            ))],
        ),
        (
            "float_eq_zero_preserves_neg_zero_and_excludes_nan",
            Columns::names(["f", "payload"]),
            vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("f".into()),
                ValuePredicate::Eq(ScalarValue::Float64(0.0)),
            ))],
        ),
        (
            "float_not_eq_zero_keeps_nan_filter_only",
            Columns::names(["payload"]),
            vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("f".into()),
                ValuePredicate::NotEq(ScalarValue::Float64(0.0)),
            ))],
        ),
        (
            "dict_zero_match_with_null_allowed_true",
            Columns::names(["payload"]),
            vec![
                ColumnPredicate::new(
                    ColumnSelector::Name("s".into()),
                    ValuePredicate::Eq(sv_str("not-in-dict")),
                )
                .or_null()
                .into(),
            ],
        ),
    ];

    for (label, proj, filters) in cases {
        let query = ReferenceQuery {
            columns: proj,
            filters,
            ..Default::default()
        };
        assert_matches_reference(&bytes, &meta, &query, &[64, 199, 512], label);
    }

    // Explicitly verify `-0.0` sign bit preservation in output for `f == 0.0`.
    let zero_batches: Vec<RecordBatch> = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["f"]))
                .with_batch_size(97)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Name("f".into()),
                    ValuePredicate::Eq(ScalarValue::Float64(0.0)),
                ))),
        )
        .map(|r| r.into_reader(bytes.clone()))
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

    // 2. ColumnFilter evaluated ONCE on dictionary across 16 windows (64 rows
    //    each) for BOTH FilterOnly and FilterAndOutput!
    struct CountingStringEval {
        calls: Arc<AtomicU64>,
        null_matches: bool,
    }
    impl ColumnFilter for CountingStringEval {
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
        ("col_eval_filter_only", Columns::names(["payload"]), false),
        ("col_eval_filter_and_output", Columns::All, true),
    ] {
        let calls = Arc::new(AtomicU64::new(0));
        let filter = ScanFilter::Column {
            column: ColumnSelector::Name("s".into()),
            filter: Arc::new(CountingStringEval {
                calls: Arc::clone(&calls),
                null_matches,
            }),
        };
        let expected = evaluate_file(
            &bytes,
            &meta,
            &ReferenceQuery {
                columns: proj.clone(),
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        calls.store(0, Ordering::SeqCst);

        let actual: Vec<RecordBatch> = meta
            .scan(
                ScanOptions::new()
                    .with_columns(proj)
                    .with_batch_size(64)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_filter(filter),
            )
            .map(|r| r.into_reader(bytes.clone()))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_batches_eq_exact(&actual, &expected.batches, label);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "{label}: ColumnFilter must run once on the dictionary, not per window"
        );
    }

    // 3. ColumnFilter on Arrow DataType::Dictionary(Int32, Utf8) target falls
    //    back so evaluators downcasting to DictionaryArray<Int32Type> work.
    struct DictArrayExpectingEval;
    impl ColumnFilter for DictArrayExpectingEval {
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
    let dict_eval_batches: Vec<RecordBatch> = dict_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(128)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(ScanFilter::Column {
                    column: ColumnSelector::Name("s".into()),
                    filter: Arc::new(DictArrayExpectingEval),
                }),
        )
        .map(|r| r.into_reader(bytes.clone()))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let expected_tag3 = evaluate_file(
        &bytes,
        &meta,
        &ReferenceQuery {
            columns: Columns::names(["payload"]),
            filters: vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("s".into()),
                ValuePredicate::Eq(sv_str("tag-03")),
            ))],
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
    let utf8_bad_bytes = rewrite_footer(&bin_bytes, |_, schema, _| {
        let mut fields = schema.root().fields().to_vec();
        fields[0] = SchemaType::Primitive(Arc::new(
            PrimitiveType::builder("txt", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String)
                .with_converted_type(ConvertedType::UTF8)
                .build()
                .unwrap(),
        ));
        let root = GroupType::builder(schema.root().name())
            .with_fields(fields)
            .build()
            .unwrap();
        *schema = Arc::new(SchemaDescriptor::new(root));
    });
    let replace_cfg =
        OpenOptions::new().with_schema(SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace));
    let replace_meta = ParquetFile::open(&utf8_bad_bytes, replace_cfg.clone()).unwrap();
    let replace_filter = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("txt".into()),
        ValuePredicate::Eq(sv_str("bad\u{FFFD}val")),
    ));
    for proj in [Columns::names(["id"]), Columns::All] {
        let query = ReferenceQuery {
            columns: proj,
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

    // 4b. `ValuePredicate::Like` under `Utf8Mode::Replace` on both dictionary
    //     and PLAIN encodings must match post-replacement U+FFFD characters.
    let plain_bin_props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(64)
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    let plain_bin_bytes = write_parquet_rgs_with_props(&[bin_batch], plain_bin_props);
    let utf8_bad_plain_bytes = rewrite_footer(&plain_bin_bytes, |_, schema, _| {
        let mut fields = schema.root().fields().to_vec();
        fields[0] = SchemaType::Primitive(Arc::new(
            PrimitiveType::builder("txt", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String)
                .with_converted_type(ConvertedType::UTF8)
                .build()
                .unwrap(),
        ));
        let root = GroupType::builder(schema.root().name())
            .with_fields(fields)
            .build()
            .unwrap();
        *schema = Arc::new(SchemaDescriptor::new(root));
    });
    let plain_replace_meta = ParquetFile::open(&utf8_bad_plain_bytes, replace_cfg).unwrap();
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
                columns: Columns::All,
                filters: vec![ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Name("txt".into()),
                    ValuePredicate::Like {
                        pattern: Bytes::copy_from_slice(pat),
                        escape: Some(b'\\'),
                        negated,
                    },
                ))],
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let cc = meta
        .row_group(0)
        .unwrap()
        .column(ColumnSelector::leaf(0))
        .unwrap();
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
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("s".into()),
            ValuePredicate::In(Arc::from([
                sv_str("small-2"),
                sv_str(&format!("unique-value-000500-{}", "x".repeat(24))),
            ])),
        )),
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("s".into()),
            ValuePredicate::Eq(sv_str(&format!("unique-value-000777-{}", "x".repeat(24)))),
        )),
        ScanFilter::Column {
            column: ColumnSelector::Name("s".into()),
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
        for proj in [Columns::names(["id"]), Columns::All] {
            let query = ReferenceQuery {
                columns: proj,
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
    // Reading only rows 0..128 via Rows must NOT fail on the unused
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
    let dec_bytes = rewrite_footer(&raw_bytes, |_, schema, _| {
        let mut fields = schema.root().fields().to_vec();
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
        let root = GroupType::builder(schema.root().name())
            .with_fields(fields)
            .build()
            .unwrap();
        *schema = Arc::new(SchemaDescriptor::new(root));
    });

    let base_meta = ParquetFile::open(&dec_bytes, OpenOptions::default()).unwrap();
    let req_schema = schema_of(vec![
        Field::new("dec", DataType::Decimal32(9, 2), true),
        Field::new("id", DataType::Int32, false),
    ]);
    let meta = base_meta.with_requested_schema(req_schema).unwrap();

    // Selecting only rows 0..128 (none of which select the overflowing dict entry)
    // with a filter on `dec == 100` succeeds without failing on the unused
    // overflowing entry, and matches exact expected rows (and matches reading
    // with dictionary_pages disabled).
    let sel_rows = Rows::builder().row_group(0, 0..128).build();
    let filter = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("dec".into()),
        ValuePredicate::Eq(ScalarValue::Int128(100)),
    ));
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
            Columns::names(["id"]),
            &expected_id_only,
        ),
        ("lossy_filter_and_output", Columns::All, &expected_all),
    ] {
        for bs in [32usize, 128] {
            let actual: Vec<RecordBatch> = meta
                .scan(
                    ScanOptions::new()
                        .with_columns(proj.clone())
                        .with_rows(sel_rows.clone())
                        .with_batch_size(bs)
                        .with_pruning(PruningOptions::DECODE_ONLY)
                        .with_filter(filter.clone()),
                )
                .map(|r| r.into_reader(dec_bytes.clone()))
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
    let err = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::All)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(filter),
        )
        .map(|r| r.into_reader(dec_bytes))
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap_err();
    assert!(
        err.to_string().contains("does not fit a 32-bit decimal"),
        "expected overflow error when reading overflowing rows, got {err:?}"
    );
}

#[test]
fn dictionary_dynamic_filter_rebuilds_mask_after_generation_bump() {
    #[derive(Default)]
    struct TightenOnSnapshot {
        snapshots_until_tightening: AtomicU64,
        generation: AtomicU64,
    }

    impl DynamicPredicateSource for TightenOnSnapshot {
        fn snapshot(&self) -> PredicateSnapshot {
            let countdown = self.snapshots_until_tightening.load(Ordering::SeqCst);
            if countdown != 0
                && self
                    .snapshots_until_tightening
                    .fetch_sub(1, Ordering::SeqCst)
                    == 1
            {
                self.generation.fetch_add(1, Ordering::SeqCst);
            }
            let generation = self.generation.load(Ordering::SeqCst);
            let pred = if generation == 0 {
                ValuePredicate::In(Arc::from([ScalarValue::Int32(1), ScalarValue::Int32(2)]))
            } else {
                ValuePredicate::Eq(ScalarValue::Int32(2))
            };
            PredicateSnapshot::new(generation, Some(pred))
        }

        // A cheap read that does not count as a snapshot.
        fn generation(&self) -> u64 {
            self.generation.load(Ordering::SeqCst)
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let run = |dictionary_pages| {
        let source = Arc::new(TightenOnSnapshot::default());
        let mut pruning = PruningOptions::DECODE_ONLY;
        pruning.dictionary_pages = dictionary_pages;
        let mut dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["payload"]))
                    .with_batch_size(128)
                    .with_fetch_policy(FetchPolicy::Eager)
                    .with_filter_order(FilterOrder::Fixed)
                    .with_pruning(pruning)
                    .with_filter(ScanFilter::dynamic(
                        ColumnSelector::Name("k".into()),
                        Arc::clone(&source) as Arc<dyn DynamicPredicateSource>,
                    )),
            )
            .unwrap();
        let payloads = |batch: &RecordBatch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        };
        let first_batch = loop {
            match dec.poll_batch().unwrap() {
                ScanPoll::Ready(b) => break b,
                ScanPoll::NeedIo => answer_io(&mut dec, &bytes),
                other => panic!("unexpected {other:?}"),
            }
        };
        let first = payloads(&first_batch);
        assert_eq!(first, (0..128).collect::<Vec<_>>());
        // The first window primed the generation-0 dictionary mask. Tighten on
        // the very next snapshot so the cached mask must be invalidated and
        // rebuilt for generation 1.
        source.snapshots_until_tightening.store(1, Ordering::SeqCst);
        let (rem_batches, _, _) = run_poll_batch(dec, &bytes);
        let remaining: Vec<_> = rem_batches.iter().flat_map(payloads).collect();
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
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // A) DynamicPredicateSource uses the current predicate on each window.
    let dyn_src = MutableDynamicFilter::new(Some(ValuePredicate::Eq(ScalarValue::Int32(1))));
    let mut dec = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::All)
                .with_batch_size(32)
                .with_window_bytes(512)
                .with_fetch_policy(FetchPolicy::Eager)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(ScanFilter::dynamic(
                    ColumnSelector::Name("k".into()),
                    Arc::clone(&dyn_src) as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    let poll_one = |d: &mut ParquetScan| -> RecordBatch {
        loop {
            match d.poll_batch().unwrap() {
                ScanPoll::Ready(b) => return b,
                ScanPoll::NeedIo => answer_io(d, &bytes),
                other => panic!("unexpected {other:?}"),
            }
        }
    };
    let b0 = poll_one(&mut dec);
    let k0 = b0.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert!(!k0.is_empty());
    assert!(k0.values().iter().all(|&v| v == 1));

    // Bump generation 0 -> 1 to `k == 2`: the next window uses the new input.
    dyn_src.set(Some(ValuePredicate::Eq(ScalarValue::Int32(2))));
    let b1 = poll_one(&mut dec);
    let k1 = b1.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert!(!k1.is_empty());
    assert!(k1.values().iter().all(|&v| v == 2));

    // Bump generation 1 -> 2 to `k == 999` (0 matches): remaining pages yield 0 rows.
    dyn_src.set(Some(ValuePredicate::Eq(ScalarValue::Int32(999))));
    let (rem_batches, _, _) = run_poll_batch(dec, &bytes);
    let rem_rows: usize = rem_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rem_rows, 0);

    // B) DictionaryMemoryBudget fail-open when prefetch_bytes == 0: falls back
    //    to row-level evaluation and matches reference_eval.
    struct CountingIntEval(Arc<AtomicU64>);
    impl ColumnFilter for CountingIntEval {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let ints = values.as_any().downcast_ref::<Int32Array>().unwrap();
            Ok((0..ints.len()).map(|i| Some(ints.value(i) == 3)).collect())
        }
    }
    let calls = Arc::new(AtomicU64::new(0));
    let filter = ScanFilter::Column {
        column: ColumnSelector::Name("k".into()),
        filter: Arc::new(CountingIntEval(Arc::clone(&calls))),
    };
    let expected = evaluate_file(
        &bytes,
        &meta,
        &ReferenceQuery {
            columns: Columns::names(["payload"]),
            filters: vec![filter.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    calls.store(0, Ordering::SeqCst);

    let actual: Vec<RecordBatch> = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(64)
                .with_prefetch_bytes(0)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(filter),
        )
        .map(|r| r.into_reader(bytes))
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

    let req_clean_meta = ParquetFile::open(&req_clean, OpenOptions::default()).unwrap();
    let req_corrupt_meta = ParquetFile::open(&req_corrupt, OpenOptions::default()).unwrap();
    for (pred, expect_rows) in [
        (ValuePredicate::IsNull, 0usize),
        (ValuePredicate::IsNotNull, n),
    ] {
        let filter = ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("req_col".into()),
            pred.clone(),
        ));
        let expected = evaluate_file(
            &req_clean,
            &req_clean_meta,
            &ReferenceQuery {
                columns: Columns::names(["payload"]),
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let dec = req_corrupt_meta
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["payload"]))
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
    //    - Page 0 (rows 0..128): 0 nulls
    //    - Page 1 (rows 128..256): all nulls
    //    - Page 2 (rows 256..384): mixed nulls
    //    All 3 evaluate uncompressed V2 definition levels via
    //    PageStage::LevelsOpened (0 value-payload decompression) without
    //    blindly trusting DataPageHeaderV2.num_nulls.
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

    // Corrupt the compressed Snappy value payloads of pages 0 and 2 (page 1 has
    // 0 non-null values, so its page body ends with its definition levels).
    let (v2_corrupt, v2_corrupted_count) = corrupt_column_data_pages(&v2_clean, 0, |ord, hdr| {
        if let par1_format::page_header::PageKind::DataPageV2(v2) = hdr.kind {
            if ord == 0 {
                assert_eq!(v2.num_nulls, Some(0));
                return true;
            }
            if ord == 1 {
                assert_eq!(v2.num_nulls, Some(v2.num_values));
                return false;
            }
            if ord == 2 {
                return true;
            }
        }
        false
    });
    assert_eq!(v2_corrupted_count, 2);

    let v2_clean_meta = ParquetFile::open(&v2_clean, OpenOptions::default()).unwrap();
    let v2_corrupt_meta = ParquetFile::open(&v2_corrupt, OpenOptions::default()).unwrap();
    for (label, pred) in [
        ("v2_is_null", ValuePredicate::IsNull),
        ("v2_is_not_null", ValuePredicate::IsNotNull),
    ] {
        let filter = ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("opt_col".into()),
            pred,
        ));
        let expected = evaluate_file(
            &v2_clean,
            &v2_clean_meta,
            &ReferenceQuery {
                columns: Columns::None,
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        // Clean V2 file with checksums enabled: 0 value payloads decompressed!
        let dec_clean = v2_clean_meta
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_batch_size(70)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_verify_checksums(true)
                    .with_filter(filter.clone()),
            )
            .unwrap();
        let (clean_batches, _, clean_metrics) = run_poll_batch(dec_clean, &v2_clean);
        assert_batches_eq_exact(&clean_batches, &expected.batches, label);
        assert_eq!(
            clean_metrics.pages_decompressed, 0,
            "{label}: V2 nulls-only fast path must decompress 0 pages (got {clean_metrics:?})"
        );

        // Corrupt compressed value payloads with verify_checksums=false still
        // match reference with 0 pages decompressed (proving value payloads are
        // never touched).
        let dec = v2_corrupt_meta
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_batch_size(70)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_verify_checksums(false)
                    .with_filter(filter.clone()),
            )
            .unwrap();
        let (batches, _, metrics) = run_poll_batch(dec, &v2_corrupt);
        assert_batches_eq_exact(&batches, &expected.batches, label);
        assert_eq!(
            metrics.pages_decompressed, 0,
            "{label}: V2 nulls-only fast path must decompress 0 pages (got {metrics:?})"
        );

        // With verify_checksums=true, reading V2 levels detects page corruption.
        let crc_err = v2_corrupt_meta
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_batch_size(70)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_verify_checksums(true)
                    .with_filter(filter.clone()),
            )
            .map(|r| r.into_reader(v2_corrupt.clone()))
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap_err();
        assert!(
            matches!(
                crc_err.kind(),
                par1_arrow::reader::ParquetErrorKind::ChecksumMismatch { .. }
            ),
            "{label}: expected ChecksumMismatch with verify_checksums=true, got {crc_err:?}"
        );

        // Also check with Columns::names(["payload"]) across straddling windows.
        let expected_payload = evaluate_file(
            &v2_clean,
            &v2_clean_meta,
            &ReferenceQuery {
                columns: Columns::names(["payload"]),
                filters: vec![filter.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        for bs in [50usize, 128, 200] {
            let dec = v2_corrupt_meta
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["payload"]))
                        .with_batch_size(bs)
                        .with_pruning(PruningOptions::DECODE_ONLY)
                        .with_verify_checksums(false)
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
    let v1_meta = ParquetFile::open(&v1_bytes, OpenOptions::default()).unwrap();
    for (label, pred) in [
        ("v1_is_null", ValuePredicate::IsNull),
        ("v1_is_not_null", ValuePredicate::IsNotNull),
    ] {
        let query = ReferenceQuery {
            columns: Columns::names(["payload"]),
            filters: vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("opt_col".into()),
                pred,
            ))],
            ..Default::default()
        };
        assert_matches_reference(&v1_bytes, &v1_meta, &query, &[47, 128, 300], label);
    }
}

#[test]
fn interval_daytime_rejects_value_predicates_and_preserves_null_and_hook_filters() {
    use arrow_buffer::IntervalDayTime;
    use arrow_schema::IntervalUnit;
    use par1_format::errors::ParquetErrorKind;

    // Build a Parquet INTERVAL (FIXED_LEN_BYTE_ARRAY(12), ConvertedType::INTERVAL)
    // file with 1 day, 256 days, 0 days 500ms, negative interval, and NULL.
    let schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("iv", DataType::Interval(IntervalUnit::DayTime), true),
    ]);
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(IntervalDayTimeArray::from(vec![
                Some(IntervalDayTime::new(1, 0)),
                Some(IntervalDayTime::new(256, 0)),
                Some(IntervalDayTime::new(0, 500)),
                Some(IntervalDayTime::new(-2, -100)),
                None,
            ])),
        ],
    )
    .unwrap();
    let bytes = write_parquet_rgs(&[batch]);

    // Retarget INTERVAL to Interval(DayTime) (unfiltered read keeps all 5 rows).
    let file = ParquetFile::open(&bytes, OpenOptions::default())
        .unwrap()
        .with_requested_schema(Arc::clone(&schema))
        .unwrap();
    let unfiltered: Vec<RecordBatch> = file
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    assert_eq!(unfiltered.len(), 1);
    assert_eq!(unfiltered[0].num_rows(), 5);

    // Value predicates (especially ordered ranges that previously used unsigned
    // big-endian byte order on little-endian `(days, milliseconds)`) must fail
    // with InvalidInput instead of returning wrong rows.
    let mut one_day = [0u8; 8];
    one_day[0..4].copy_from_slice(&1i32.to_le_bytes());
    one_day[4..8].copy_from_slice(&0i32.to_le_bytes());
    let one_day_scalar = ScalarValue::Bytes(Bytes::copy_from_slice(&one_day));
    for cond in [
        col("iv").gt(one_day_scalar.clone()),
        col("iv").lt(one_day_scalar.clone()),
        col("iv").ge(one_day_scalar.clone()),
        col("iv").le(one_day_scalar.clone()),
        col("iv").eq(one_day_scalar.clone()),
        col("iv").ne(one_day_scalar.clone()),
        col("iv").is_in([one_day_scalar.clone()]),
        col("iv").not_in([one_day_scalar]),
        col("iv").starts_with([1u8, 0]),
    ] {
        let Err(err) = file.scan(ScanOptions::new().with_filter(cond.clone())) else {
            panic!("Interval(DayTime) must reject value predicate {cond:?}");
        };
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput for {cond:?}, got {err}"
        );
    }

    // IsNull / IsNotNull continue to work end-to-end on Interval(DayTime).
    let collect_ids = |batches: Vec<RecordBatch>| -> Vec<i32> {
        batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect()
    };
    let null_batches: Vec<_> = file
        .scan(ScanOptions::new().with_filter(col("iv").is_null()))
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    assert_eq!(collect_ids(null_batches), vec![5]);

    let non_null_batches: Vec<_> = file
        .scan(ScanOptions::new().with_filter(col("iv").is_not_null()))
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    assert_eq!(collect_ids(non_null_batches), vec![1, 2, 3, 4]);

    // Callers with domain-specific interval ordering can still use ScanFilter::Column.
    struct GtOneDay;
    impl ColumnFilter for GtOneDay {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            let arr = values
                .as_any()
                .downcast_ref::<IntervalDayTimeArray>()
                .unwrap();
            Ok(BooleanArray::from_iter((0..arr.len()).map(|i| {
                if arr.is_null(i) {
                    Some(false)
                } else {
                    let v = arr.value(i);
                    Some((v.days, v.milliseconds) > (1, 0))
                }
            })))
        }
    }
    let gt_one_day = ScanFilter::Column {
        column: col("iv"),
        filter: Arc::new(GtOneDay),
    };
    let custom_batches: Vec<_> = file
        .scan(ScanOptions::new().with_filter(gt_one_day))
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    assert_eq!(collect_ids(custom_batches), vec![2]);

    // YearMonth intervals (single signed i32 month unit) remain filterable with
    // exact signed integer ordering (e.g. 256 months > 1 month, -12 months < 1 month).
    let ym_schema = schema_of(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("ym", DataType::Interval(IntervalUnit::YearMonth), true),
    ]);
    let ym_batch = RecordBatch::try_new(
        Arc::clone(&ym_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(IntervalYearMonthArray::from(vec![
                Some(1),
                Some(256),
                Some(-12),
                None,
            ])),
        ],
    )
    .unwrap();
    let ym_bytes = write_parquet_rgs(&[ym_batch]);
    let ym_file = ParquetFile::open(&ym_bytes, OpenOptions::default())
        .unwrap()
        .with_requested_schema(ym_schema)
        .unwrap();
    let ym_gt: Vec<_> = ym_file
        .scan(ScanOptions::new().with_filter(col("ym").gt(1i32)))
        .unwrap()
        .into_reader(ym_bytes.clone())
        .map(Result::unwrap)
        .collect();
    assert_eq!(collect_ids(ym_gt), vec![2]);
    let ym_lt: Vec<_> = ym_file
        .scan(ScanOptions::new().with_filter(col("ym").lt(1i32)))
        .unwrap()
        .into_reader(ym_bytes)
        .map(Result::unwrap)
        .collect();
    assert_eq!(collect_ids(ym_lt), vec![3]);
}

#[test]
fn v2_header_num_nulls_mismatch_uses_actual_definition_levels() {
    use par1_arrow::writer::{
        ColumnOptions, Compression as WCompression, DataPageVersion as WVer,
        StatisticsLevel as WStats, WriteOptions as WOpts,
    };
    use par1_format::page_header::{
        DataPageV2Header, PageHeaderOptions, PageKind, decode_page_header,
        encode_data_page_v2_header,
    };
    use par1_format::types::Encoding as FmtEncoding;

    // Rewrite `DataPageHeaderV2.num_nulls` in-place on every V2 data page of
    // every column chunk (requires equal varint-encoded header length).
    fn patch_v2_num_nulls(base: &Bytes, claimed_nulls: u32) -> Bytes {
        let meta = decode_footer(base, &MetadataOptions::new()).unwrap();
        let mut raw = base.to_vec();
        let mut patched = 0usize;
        for rg in meta.row_groups() {
            for col_idx in 0..rg.num_columns() {
                let cc = rg.column(col_idx);
                let chunk_start = cc
                    .dictionary_page_offset()
                    .map_or_else(|| cc.data_page_offset(), |d| d.min(cc.data_page_offset()))
                    as usize;
                let chunk_end = chunk_start + cc.total_compressed_size() as usize;
                let mut pos = chunk_start;
                while pos < chunk_end {
                    let (hdr, hdr_len) =
                        decode_page_header(&raw[pos..chunk_end], &PageHeaderOptions::new())
                            .unwrap();
                    let body_end = pos + hdr_len + hdr.compressed_size;
                    if let PageKind::DataPageV2(v2) = hdr.kind {
                        let mut encoded = Vec::with_capacity(hdr_len);
                        encode_data_page_v2_header(
                            &mut encoded,
                            &DataPageV2Header {
                                uncompressed_size: hdr.uncompressed_size,
                                compressed_size: hdr.compressed_size,
                                crc: hdr.crc,
                                num_values: v2.num_values,
                                num_nulls: claimed_nulls,
                                num_rows: v2.num_rows,
                                encoding: v2.encoding.known().unwrap(),
                                def_levels_byte_len: v2.def_levels_byte_len,
                                rep_levels_byte_len: v2.rep_levels_byte_len,
                                is_compressed: v2.is_compressed,
                                statistics: None,
                            },
                        )
                        .unwrap();
                        assert_eq!(
                            encoded.len(),
                            hdr_len,
                            "patched V2 header must keep identical byte length"
                        );
                        raw[pos..pos + hdr_len].copy_from_slice(&encoded);
                        patched += 1;
                    }
                    pos = body_end;
                }
            }
        }
        assert!(patched >= 2, "expected at least 2 V2 data pages patched");
        Bytes::from(raw)
    }

    // 4 rows with true definition levels [1, 0, 1, 0]:
    //   x = [10, NULL, 20, NULL] (PLAIN)
    //   s = ["a", NULL, "b", NULL] (RLE_DICTIONARY)
    let schema = schema_of(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
    ]);
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(10), None, Some(20), None])),
            Arc::new(StringArray::from(vec![Some("a"), None, Some("b"), None])),
        ],
    )
    .unwrap();
    let opts = WOpts::new()
        .with_data_page_version(WVer::V2)
        .with_compression(WCompression::UNCOMPRESSED)
        .with_statistics(WStats::None)
        .with_column(
            "x",
            ColumnOptions::new()
                .with_dictionary(false)
                .with_encoding(FmtEncoding::PLAIN),
        )
        .with_column("s", ColumnOptions::new().with_dictionary(true));
    let clean = write_par1_rgs_with_props(&[batch], opts);
    let clean_meta = ParquetFile::open(&clean, OpenOptions::default()).unwrap();

    for (tag, claimed_nulls) in [("num_nulls_zero", 0u32), ("num_nulls_all", 4u32)] {
        let patched = patch_v2_num_nulls(&clean, claimed_nulls);
        let patched_meta = ParquetFile::open(&patched, OpenOptions::default()).unwrap();

        let queries = [
            ("unfiltered", ReferenceQuery::new()),
            (
                "x_is_null_all",
                ReferenceQuery::new().with_filter(col("x").is_null().into()),
            ),
            (
                "x_is_not_null_all",
                ReferenceQuery::new().with_filter(col("x").is_not_null().into()),
            ),
            (
                "x_is_null_proj_s",
                ReferenceQuery {
                    columns: Columns::names(["s"]),
                    filters: vec![col("x").is_null().into()],
                    ..Default::default()
                },
            ),
            (
                "x_is_not_null_proj_s",
                ReferenceQuery {
                    columns: Columns::names(["s"]),
                    filters: vec![col("x").is_not_null().into()],
                    ..Default::default()
                },
            ),
            (
                "s_missing_or_null_all",
                ReferenceQuery::new().with_filter(col("s").eq("missing").or_null().into()),
            ),
            (
                "s_missing_or_null_proj_x",
                ReferenceQuery {
                    columns: Columns::names(["x"]),
                    filters: vec![col("s").eq("missing").or_null().into()],
                    ..Default::default()
                },
            ),
            (
                "s_eq_a",
                ReferenceQuery::new().with_filter(col("s").eq("a").into()),
            ),
            (
                "s_eq_a_or_null",
                ReferenceQuery::new().with_filter(col("s").eq("a").or_null().into()),
            ),
        ];

        for (qname, query) in &queries {
            let expected = evaluate_file(&clean, &clean_meta, query).unwrap();
            for bs in [1usize, 2, 4, 16] {
                let mut opts = ScanOptions::new()
                    .with_columns(query.columns.clone())
                    .with_batch_size(bs);
                for f in &query.filters {
                    opts = opts.with_filter(f.clone());
                }
                let actual: Vec<RecordBatch> = patched_meta
                    .scan(opts)
                    .unwrap()
                    .into_reader(patched.clone())
                    .map(Result::unwrap)
                    .collect();
                assert_batches_eq_exact(
                    &actual,
                    &expected.batches,
                    &format!("{tag}/{qname}/bs={bs}"),
                );
            }
        }
    }
}

#[test]
fn required_column_corrupt_null_count_and_column_index_do_not_corrupt_filters() {
    use par1_format::metadata::{ColumnIndexBuilder, OffsetIndexBuilder};

    let schema = schema_of(vec![Field::new("x", DataType::Int32, false)]);
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from((1..=10).collect::<Vec<_>>()))],
    )
    .unwrap();
    let base = write_parquet_rgs(&[batch]);

    let collect_x = |batches: Vec<RecordBatch>| -> Vec<i32> {
        batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect()
    };

    // 1. Corrupt row-group Statistics.null_count (both 10 == num_values and
    //    partial 3) on a REQUIRED column (max_def_level == 0).
    for (tag, bad_nulls, bogus_bounds) in [
        ("null_count_all_with_real_bounds", 10u64, false),
        ("null_count_all_with_bogus_bounds", 10u64, true),
        ("null_count_partial_with_bogus_bounds", 3u64, true),
    ] {
        let corrupt = rewrite_footer(&base, |_, _, rgs| {
            let mut col = rgs[0].column_mut(0);
            let (lo, hi) = if bogus_bounds {
                (50i32, 60i32)
            } else {
                (1, 10)
            };
            let stats = Statistics::new(Some(StatValue::from(lo)), Some(StatValue::from(hi)))
                .with_null_count(Some(bad_nulls));
            col.set_statistics(Some(stats));
        });
        let file = ParquetFile::open(&corrupt, OpenOptions::default()).unwrap();

        let all = collect_x(
            file.scan(ScanOptions::new())
                .unwrap()
                .into_reader(corrupt.clone())
                .map(Result::unwrap)
                .collect(),
        );
        assert_eq!(all, (1..=10).collect::<Vec<_>>(), "{tag}: unfiltered");

        let eq1 = collect_x(
            file.scan(ScanOptions::new().with_filter(col("x").eq(1i32)))
                .unwrap()
                .into_reader(corrupt.clone())
                .map(Result::unwrap)
                .collect(),
        );
        assert_eq!(eq1, vec![1], "{tag}: x = 1");

        let eq99 = collect_x(
            file.scan(ScanOptions::new().with_filter(col("x").eq(99i32)))
                .unwrap()
                .into_reader(corrupt.clone())
                .map(Result::unwrap)
                .collect(),
        );
        assert!(eq99.is_empty(), "{tag}: x = 99");

        let is_null = collect_x(
            file.scan(ScanOptions::new().with_filter(col("x").is_null()))
                .unwrap()
                .into_reader(corrupt.clone())
                .map(Result::unwrap)
                .collect(),
        );
        assert!(
            is_null.is_empty(),
            "{tag}: x IS NULL must return 0 rows, got {is_null:?}"
        );

        let is_not_null = collect_x(
            file.scan(ScanOptions::new().with_filter(col("x").is_not_null()))
                .unwrap()
                .into_reader(corrupt.clone())
                .map(Result::unwrap)
                .collect(),
        );
        assert_eq!(
            is_not_null,
            (1..=10).collect::<Vec<_>>(),
            "{tag}: x IS NOT NULL"
        );

        let eq1_or_null = collect_x(
            file.scan(ScanOptions::new().with_filter(col("x").eq(1i32).or_null()))
                .unwrap()
                .into_reader(corrupt)
                .map(Result::unwrap)
                .collect(),
        );
        assert_eq!(eq1_or_null, vec![1], "{tag}: x = 1 OR x IS NULL");
    }

    // 2. Corrupt page-level ColumnIndex (`null_pages = [true]`, `null_counts = [10]`)
    //    on the same REQUIRED column with row-group stats pruning disabled so
    //    page-index pruning runs directly.
    let base_meta = ParquetFile::open(&base, OpenOptions::default()).unwrap();
    let decoded = decode_footer(&base, &MetadataOptions::new()).unwrap();
    let cc = decoded.row_groups()[0].column(0);
    let chunk_start = cc
        .dictionary_page_offset()
        .unwrap_or_else(|| cc.data_page_offset());
    let data_page_size = (chunk_start + cc.total_compressed_size() - cc.data_page_offset()) as i32;
    let mut oib = OffsetIndexBuilder::new();
    oib.append(cc.data_page_offset(), data_page_size, 10, None);
    let oi = Arc::new(oib.build());

    #[derive(Debug)]
    struct StaticPageIndex {
        ci: Arc<par1_format::metadata::ColumnIndex>,
        oi: Arc<par1_format::metadata::OffsetIndex>,
    }
    impl PageIndexProvider for StaticPageIndex {
        fn has_column_indexes(&self) -> bool {
            true
        }
        fn has_offset_indexes(&self) -> bool {
            true
        }
        fn column_index(
            &self,
            rg: usize,
            leaf: usize,
        ) -> Option<SharedPageIndex<par1_format::metadata::ColumnIndex>> {
            (rg == 0 && leaf == 0).then(|| SharedPageIndex::new(Arc::clone(&self.ci)))
        }
        fn offset_index(
            &self,
            rg: usize,
            leaf: usize,
        ) -> Option<SharedPageIndex<par1_format::metadata::OffsetIndex>> {
            (rg == 0 && leaf == 0).then(|| SharedPageIndex::new(Arc::clone(&self.oi)))
        }
        fn memory_size(&self) -> usize {
            0
        }
    }

    let mut page_index_only = PruningOptions::DECODE_ONLY;
    page_index_only.page_index = true;

    // Sanity check: the OffsetIndex is valid and page-index pruning actually
    // fires with a valid ColumnIndex (zero data-page bytes read for x = 99).
    let mut valid_cib = ColumnIndexBuilder::new(PhysicalType::INT32);
    valid_cib.append(
        false,
        &1i32.to_le_bytes(),
        &10i32.to_le_bytes(),
        Some(0),
        None,
    );
    let file_valid_pi = base_meta.clone().with_page_index(Arc::new(StaticPageIndex {
        ci: Arc::new(valid_cib.build().unwrap()),
        oi: Arc::clone(&oi),
    }));
    let valid_plan = file_valid_pi
        .scan(
            ScanOptions::new()
                .with_pruning(page_index_only)
                .with_filter(col("x").eq(99i32)),
        )
        .unwrap();
    let (valid_batches, _valid_skips, valid_metrics) = run_poll_batch(valid_plan, &base);
    assert!(valid_batches.is_empty());
    assert_eq!(
        valid_metrics.pages_decompressed, 0,
        "valid ColumnIndex should prune x = 99"
    );
    assert_eq!(
        valid_metrics.compressed_bytes_consumed, 0,
        "valid ColumnIndex should consume zero compressed bytes for x = 99"
    );

    let mut cib = ColumnIndexBuilder::new(PhysicalType::INT32);
    cib.append(true, &[], &[], Some(10), None);
    let file_pi = base_meta.with_page_index(Arc::new(StaticPageIndex {
        ci: Arc::new(cib.build().unwrap()),
        oi,
    }));

    let pi_eq1 = collect_x(
        file_pi
            .scan(
                ScanOptions::new()
                    .with_pruning(page_index_only)
                    .with_filter(col("x").eq(1i32)),
            )
            .unwrap()
            .into_reader(base.clone())
            .map(Result::unwrap)
            .collect(),
    );
    assert_eq!(pi_eq1, vec![1], "corrupt ColumnIndex must not prune x = 1");

    let pi_is_null = collect_x(
        file_pi
            .scan(
                ScanOptions::new()
                    .with_pruning(page_index_only)
                    .with_filter(col("x").is_null()),
            )
            .unwrap()
            .into_reader(base.clone())
            .map(Result::unwrap)
            .collect(),
    );
    assert!(
        pi_is_null.is_empty(),
        "corrupt ColumnIndex must not match non-null rows on x IS NULL"
    );

    let pi_is_not_null = collect_x(
        file_pi
            .scan(
                ScanOptions::new()
                    .with_pruning(page_index_only)
                    .with_filter(col("x").is_not_null()),
            )
            .unwrap()
            .into_reader(base)
            .map(Result::unwrap)
            .collect(),
    );
    assert_eq!(pi_is_not_null, (1..=10).collect::<Vec<_>>());

    // 3. Control: REQUIRED leaf inside an OPTIONAL struct (max_def_level == 1)
    //    with all-NULL enclosing structs still prunes properly.
    let struct_fields = Fields::from(vec![Field::new("x", DataType::Int32, false)]);
    let nested_schema = schema_of(vec![Field::new(
        "s",
        DataType::Struct(struct_fields.clone()),
        true,
    )]);
    let nested_arr = StructArray::new(
        struct_fields,
        vec![Arc::new(Int32Array::from(vec![0; 5])) as ArrayRef],
        Some(NullBuffer::from(vec![false; 5])),
    );
    let nested_batch =
        RecordBatch::try_new(nested_schema, vec![Arc::new(nested_arr) as ArrayRef]).unwrap();
    let nested_bytes = write_parquet_rgs(&[nested_batch]);
    let nested_file = ParquetFile::open(&nested_bytes, OpenOptions::default()).unwrap();
    assert_eq!(nested_file.parquet_schema().column(0).max_def_level(), 1);

    let nested_eq0 = nested_file
        .scan(ScanOptions::new().with_filter(ColumnSelector::path(["s", "x"]).eq(0i32)))
        .unwrap();
    let (eq0_batches, eq0_skips, eq0_metrics) = run_poll_batch(nested_eq0, &nested_bytes);
    assert_eq!(
        eq0_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        0
    );
    assert!(
        !eq0_skips.is_empty()
            && eq0_metrics.row_groups_pruned == 1
            && eq0_metrics.compressed_bytes_consumed == 0,
        "REQUIRED leaf inside OPTIONAL struct (max_def_level == 1) should still prune via all-null stats"
    );

    let nested_null = nested_file
        .scan(ScanOptions::new().with_filter(ColumnSelector::path(["s", "x"]).is_null()))
        .unwrap();
    let (null_batches, _, _) = run_poll_batch(nested_null, &nested_bytes);
    assert_eq!(
        null_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        5
    );
}

#[test]
fn timestamp_timezone_retargeting_matches_filter_semantics() {
    use arrow_array::TimestampMicrosecondArray;
    use arrow_schema::TimeUnit;
    use par1_format::errors::ParquetErrorKind;

    let schema = schema_of(vec![
        Field::new(
            "ts_utc",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        ),
        Field::new(
            "ts_naive",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
    ]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(
                TimestampMicrosecondArray::from(vec![Some(1_000_000), Some(2_000_000)])
                    .with_timezone("UTC"),
            ) as ArrayRef,
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(1_000_000),
                Some(2_000_000),
            ])) as ArrayRef,
        ],
    )
    .unwrap();
    // Write without embedded Arrow schema so retargeting uses Parquet's
    // `isAdjustedToUTC` logical types directly (like DuckDB / Spark files).
    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    // Strip ARROW:schema metadata via rewrite_footer.
    let bytes = rewrite_footer(&Bytes::from(buf), |props, _, _| {
        props.set_key_value_metadata(None);
    });
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // 1. ts_utc (isAdjustedToUTC = true): non-empty TZ accepted & filters as UTC;
    //    None and Some("") are rejected as InvalidInput.
    let ny_schema = schema_of(vec![Field::new(
        "ts_utc",
        DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
        true,
    )]);
    let ny_file = file.with_requested_schema(ny_schema).unwrap();
    let utc_rows: usize = ny_file
        .scan(
            ScanOptions::new().with_filter(col("ts_utc").gt(ScalarValue::TimestampNanos {
                nanos: 1_500_000_000,
                utc: true,
            })),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .map(|b| b.unwrap().num_rows())
        .sum();
    assert_eq!(utc_rows, 1);

    for bad_tz in [None, Some("")] {
        let bad_schema = schema_of(vec![Field::new(
            "ts_utc",
            DataType::Timestamp(TimeUnit::Microsecond, bad_tz.map(Into::into)),
            true,
        )]);
        let err = file
            .with_requested_schema(bad_schema)
            .expect_err("ts_utc must reject naive/empty timezone");
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "bad_tz={bad_tz:?}: {err:?}"
        );
    }

    // 2. ts_naive (isAdjustedToUTC = false): None and Some("") accepted & filter
    //    consistently as timezone-naive; non-empty timezones are rejected.
    for naive_tz in [None, Some("")] {
        let naive_schema = schema_of(vec![Field::new(
            "ts_naive",
            DataType::Timestamp(TimeUnit::Microsecond, naive_tz.map(Into::into)),
            true,
        )]);
        let naive_file = file.with_requested_schema(naive_schema).unwrap();
        let naive_rows: usize = naive_file
            .scan(
                ScanOptions::new().with_filter(col("ts_naive").gt(ScalarValue::TimestampNanos {
                    nanos: 1_500_000_000,
                    utc: false,
                })),
            )
            .unwrap()
            .into_reader(bytes.clone())
            .map(|b| b.unwrap().num_rows())
            .sum();
        assert_eq!(naive_rows, 1, "naive_tz={naive_tz:?}");

        let err = naive_file
            .scan(
                ScanOptions::new().with_filter(col("ts_naive").gt(ScalarValue::TimestampNanos {
                    nanos: 1_500_000_000,
                    utc: true,
                })),
            )
            .expect_err("naive timestamp column must reject UTC scalar");
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "naive_tz={naive_tz:?}: {err:?}"
        );
    }

    for bad_tz in ["UTC", "America/New_York"] {
        let bad_schema = schema_of(vec![Field::new(
            "ts_naive",
            DataType::Timestamp(TimeUnit::Microsecond, Some(bad_tz.into())),
            true,
        )]);
        let err = file
            .with_requested_schema(bad_schema)
            .expect_err("ts_naive must reject non-empty timezone");
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "bad_tz={bad_tz}: {err:?}"
        );
    }
}

#[test]
fn uuid_stats_stay_untruncated_and_truncated_flba80_prunes_row_groups_and_pages() {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_schema::Schema;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::metadata::{MetadataOptions, decode_footer};
    use par1_ir::buffer::RawBuf;
    use par1_ir::schema::{IrField, IrSchema, IrType};
    use par1_ir::{IrBatch, IrColumn};

    // 1. UUID (FLBA(16)) written with truncate_length = 8 keeps full 16-byte
    //    exact bounds, readable by StatisticsConverter and prunable per RG & page.
    let uuid_schema = Arc::new(IrSchema::new(vec![IrField::new("u", IrType::Uuid, false)]));
    let make_uuid = |hi: u8, lo: u8| -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0] = hi;
        b[15] = lo;
        b
    };
    let uuid_batch = |vals: &[[u8; 16]]| {
        let mut raw = Vec::with_capacity(vals.len() * 16);
        for v in vals {
            raw.extend_from_slice(v);
        }
        IrBatch::try_new(
            Arc::clone(&uuid_schema),
            vec![
                IrColumn::from_fixed(&IrType::Uuid, RawBuf::from_vec(raw), 0, vals.len(), None)
                    .unwrap(),
            ],
            vals.len(),
        )
        .unwrap()
    };

    let uuid_opts = par1_writer::WriteOptions::new()
        .with_dictionary(false)
        .with_max_row_group_rows(Some(8))
        .with_data_page_rows(4)
        .with_statistics(par1_writer::StatisticsLevel::Page)
        .with_statistics_truncate_length(Some(8))
        .with_column_index_truncate_length(Some(8));
    let mut u_writer =
        par1_writer::ParquetWriter::try_new_with(Vec::new(), Arc::clone(&uuid_schema), uuid_opts)
            .unwrap();
    // RG 0: page 0 = hi 0x10, page 1 = hi 0x20.
    // RG 1: page 0 = hi 0x30, page 1 = hi 0x40.
    let all_uuids: Vec<[u8; 16]> = [0x10u8, 0x20, 0x30, 0x40]
        .into_iter()
        .flat_map(|hi| (1u8..=4).map(move |lo| make_uuid(hi, lo)))
        .collect();
    u_writer.write(&uuid_batch(&all_uuids[..8])).unwrap();
    u_writer.write(&uuid_batch(&all_uuids[8..])).unwrap();
    let (_, u_bytes) = u_writer.finish_into_inner().unwrap();
    let u_bytes = Bytes::from(u_bytes);

    let u_file = ParquetFile::open(
        &u_bytes,
        OpenOptions::default().with_page_index(PageIndexPolicy::Optional),
    )
    .unwrap();
    assert_eq!(u_file.num_row_groups(), 2);
    let u_conv = StatisticsConverter::for_name(&u_file, "u").unwrap();
    let u_mins = u_conv.row_group_mins(&[0, 1]).unwrap();
    let u_maxes = u_conv.row_group_maxes(&[0, 1]).unwrap();
    assert_eq!(u_mins.null_count(), 0);
    assert_eq!(u_maxes.null_count(), 0);
    let u_mins_arr = u_mins.as_fixed_size_binary();
    let u_maxes_arr = u_maxes.as_fixed_size_binary();
    assert_eq!(u_mins_arr.value(0), make_uuid(0x10, 1).as_slice());
    assert_eq!(u_maxes_arr.value(0), make_uuid(0x20, 4).as_slice());
    assert_eq!(u_mins_arr.value(1), make_uuid(0x30, 1).as_slice());
    assert_eq!(u_maxes_arr.value(1), make_uuid(0x40, 4).as_slice());
    assert_eq!(
        u_conv
            .row_group_is_min_exact(&[0, 1])
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some(true), Some(true)]
    );
    let u_page_mins = u_conv.page_mins(0).unwrap().unwrap();
    assert_eq!(u_page_mins.null_count(), 0);
    assert_eq!(
        u_page_mins.as_fixed_size_binary().value(1),
        make_uuid(0x20, 1).as_slice()
    );

    // Filter for a UUID in RG 1 / page 1: must prune RG 0 and page 0 of RG 1.
    let target_u = make_uuid(0x40, 2);
    let mut u_reader = u_file
        .scan(ScanOptions::new().with_filter(col("u").eq(target_u.as_slice())))
        .unwrap()
        .into_reader(u_bytes.clone());
    let got_u: Vec<RecordBatch> = u_reader.by_ref().collect::<Result<_, _>>().unwrap();
    let metrics = u_reader.metrics();
    assert_eq!(metrics.row_groups_pruned, 1);
    assert_eq!(metrics.pages_skipped, 1);
    assert_eq!(got_u.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(
        got_u[0].column(0).as_fixed_size_binary().value(0),
        target_u.as_slice()
    );

    // 2. Plain FixedSizeBinary(80) with default truncation (64B) AND explicit
    //    truncation (16B): writer truncates bounds and reader prunes both row
    //    groups and pages accurately, including prefix boundary literals.
    let make_flba80 = |prefix_byte: u8, tail_byte: u8| -> [u8; 80] {
        let mut b = [prefix_byte; 80];
        b[79] = tail_byte;
        b
    };
    let flba_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("f80", DataType::FixedSizeBinary(80), false),
    ]));
    // 3 row groups x 2 pages x 4 rows = 24 rows, distinct prefix bytes per page:
    // RG 0: page 0 = 0x10.., page 1 = 0x20..
    // RG 1: page 0 = 0x30.., page 1 = 0x40..
    // RG 2: page 0 = 0x50.., page 1 = 0xFF.. (max all-0xFF stays untruncated!)
    let page_prefixes = [0x10u8, 0x20, 0x30, 0x40, 0x50, 0xFF];
    let mut all_ids = Vec::new();
    let mut all_flba = Vec::new();
    for (p_idx, &pfx) in page_prefixes.iter().enumerate() {
        for j in 0..4usize {
            all_ids.push((p_idx * 4 + j) as i32);
            let tail = if pfx == 0xFF && j == 3 {
                0xFF
            } else {
                (j as u8) + 1
            };
            all_flba.push(make_flba80(pfx, tail));
        }
    }
    let make_flba_batch = |range: std::ops::Range<usize>| {
        RecordBatch::try_new(
            Arc::clone(&flba_schema),
            vec![
                Arc::new(Int32Array::from(all_ids[range.clone()].to_vec())),
                Arc::new(
                    FixedSizeBinaryArray::try_from_iter(
                        all_flba[range].iter().map(|b| b.as_slice()),
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap()
    };

    for (label, trunc_len) in [("default-64B", None), ("explicit-16B", Some(16))] {
        let mut opts = WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(8))
            .with_data_page_rows(4)
            .with_statistics(StatisticsLevel::Page);
        if let Some(len) = trunc_len {
            opts = opts
                .with_statistics_truncate_length(Some(len))
                .with_column_index_truncate_length(Some(len));
        }
        let expected_trunc = trunc_len.unwrap_or(64);
        let mut out = Vec::new();
        let mut w = ParquetWriter::try_new_with(&mut out, Arc::clone(&flba_schema), opts).unwrap();
        w.write(&make_flba_batch(0..8)).unwrap();
        w.write(&make_flba_batch(8..16)).unwrap();
        w.write(&make_flba_batch(16..24)).unwrap();
        w.finish().unwrap();
        let bytes = Bytes::from(out);

        // Verify raw footer bounds were actually truncated (RG 0 & RG 1).
        let raw_footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
        let rg0_stats = raw_footer.row_group(0).column(1).statistics().unwrap();
        assert_eq!(
            rg0_stats.min_bytes().map(<[u8]>::len),
            Some(expected_trunc),
            "{label} rg0 min len"
        );
        assert_eq!(
            rg0_stats.max_bytes().map(<[u8]>::len),
            Some(expected_trunc),
            "{label} rg0 max len"
        );
        assert_eq!(rg0_stats.raw_min_is_exact(), Some(false));
        assert_eq!(rg0_stats.raw_max_is_exact(), Some(false));

        let file = ParquetFile::open(
            &bytes,
            OpenOptions::default().with_page_index(PageIndexPolicy::Optional),
        )
        .unwrap();

        // Point lookup in RG 1 / page 1 (0x40..): prunes RG 0, RG 2, and RG 1 page 0!
        let target = make_flba80(0x40, 3);
        let mut reader = file
            .scan(ScanOptions::new().with_filter(col("f80").eq(target.as_slice())))
            .unwrap()
            .into_reader(bytes.clone());
        let got: Vec<RecordBatch> = reader.by_ref().collect::<Result<_, _>>().unwrap();
        let m = reader.metrics();
        assert_eq!(m.row_groups_pruned, 2, "{label} Eq RG pruning");
        assert!(m.pages_skipped >= 1, "{label} Eq page pruning: {m:?}");
        assert_eq!(got.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        assert_eq!(
            got[0].column(0).as_primitive::<Int32Type>().value(0),
            14,
            "{label} Eq matched row id"
        );

        // Prefix boundary probe: min of RG 0 page 0 is [0x10; expected_trunc];
        // literal [0x10; expected_trunc] ++ [0x00; ..] is > min_prefix and < real
        // rows -> must not falsely match, while real row [0x10; 79] ++ [0x01] MUST match!
        let real_first = make_flba80(0x10, 1);
        let mut boundary_below = [0x10u8; 80];
        for b in &mut boundary_below[expected_trunc..] {
            *b = 0x00;
        }
        let mut boundary_after_max = [0x10u8; 80];
        boundary_after_max[expected_trunc - 1] = 0x11;
        for b in &mut boundary_after_max[expected_trunc..] {
            *b = 0x00;
        }

        for (q_label, filter, want_ids, min_rg_pruned) in [
            ("eq-first", col("f80").eq(real_first.as_slice()), vec![0], 2),
            (
                "eq-boundary-below",
                col("f80").eq(boundary_below.as_slice()),
                vec![],
                2,
            ),
            (
                "eq-boundary-after-max",
                col("f80").eq(boundary_after_max.as_slice()),
                vec![],
                2,
            ),
            (
                "lt-0x20",
                col("f80").lt(make_flba80(0x20, 0).as_slice()),
                vec![0, 1, 2, 3],
                2,
            ),
            (
                "gt-0x50-tail",
                col("f80").gt(make_flba80(0x50, 4).as_slice()),
                vec![20, 21, 22, 23],
                2,
            ),
            (
                "between-0x30-0x40",
                col("f80").between(
                    make_flba80(0x30, 1).as_slice(),
                    make_flba80(0x40, 4).as_slice(),
                ),
                (8..16).collect(),
                2,
            ),
        ] {
            let mut r = file
                .scan(ScanOptions::new().with_filter(filter))
                .unwrap()
                .into_reader(bytes.clone());
            let batches: Vec<RecordBatch> = r.by_ref().collect::<Result<_, _>>().unwrap();
            let got_ids: Vec<i32> = batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_primitive::<Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(got_ids, want_ids, "{label} {q_label} rows");
            assert!(
                r.metrics().row_groups_pruned >= min_rg_pruned,
                "{label} {q_label} expected >= {min_rg_pruned} RGs pruned, got {}",
                r.metrics().row_groups_pruned
            );
        }
    }
}

#[test]
fn ieee_total_order_nan_pruning_f16_f32_f64() {
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::metadata::{
        ColumnIndexBuilder, decode_page_indexes, encode_column_index, encode_offset_index,
    };

    fn write_pages(batches: &[RecordBatch], data_page_rows: usize) -> Bytes {
        let opts = WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(data_page_rows)
            .with_statistics(StatisticsLevel::Page)
            .with_offset_index(true);
        let mut raw = Vec::new();
        let mut w = ParquetWriter::try_new_with(&mut raw, batches[0].schema(), opts).unwrap();
        for (idx, batch) in batches.iter().enumerate() {
            w.write(batch).unwrap();
            if idx + 1 < batches.len() {
                w.flush_row_group().unwrap();
            }
        }
        w.finish().unwrap();
        Bytes::from(raw)
    }

    fn strip_page_nan_counts(raw: &Bytes, phys: PhysicalType) -> Bytes {
        let footer = decode_footer(raw, &MetadataOptions::default()).unwrap();
        assert_eq!(
            footer.properties().column_orders(),
            Some(&[ColumnOrder::IEEE_754_TOTAL_ORDER][..])
        );
        let orig_rg = &footer.row_groups()[0];
        let orig_cc = orig_rg.column(0);
        let ci_off = orig_cc.column_index_offset().unwrap() as usize;
        let ci_len = orig_cc.column_index_length().unwrap() as usize;
        let oi_off = orig_cc.offset_index_offset().unwrap() as usize;
        let oi_len = orig_cc.offset_index_length().unwrap() as usize;
        let pi_start = ci_off.min(oi_off);
        let pi_end = (ci_off + ci_len).max(oi_off + oi_len);
        let pi_set = decode_page_indexes(&footer, &raw[pi_start..pi_end], pi_start as u64).unwrap();
        let orig_ci = pi_set.column_index(0, 0).unwrap();
        let orig_oi = pi_set.offset_index(0, 0).unwrap();

        let mut cib = ColumnIndexBuilder::new(phys);
        for p in 0..orig_ci.num_pages() {
            cib.append(
                orig_ci.is_null_page(p),
                orig_ci.min_value(p).unwrap_or(&[]),
                orig_ci.max_value(p).unwrap_or(&[]),
                orig_ci.null_counts().map(|nc| nc[p]),
                None,
            );
        }
        cib.set_boundary_order(orig_ci.boundary_order());
        let new_ci = cib.build().unwrap();
        assert!(new_ci.nan_counts().is_none());

        let mut out = raw[..pi_start].to_vec();
        let new_ci_off = out.len() as i64;
        encode_column_index(&mut out, &new_ci).unwrap();
        let new_ci_len = (out.len() as i64 - new_ci_off) as i32;

        let new_oi_off = out.len() as i64;
        encode_offset_index(&mut out, orig_oi).unwrap();
        let new_oi_len = (out.len() as i64 - new_oi_off) as i32;

        let mut new_rg = orig_rg.clone();
        {
            let mut cc = new_rg.column_mut(0);
            cc.set_column_index_offset(Some(new_ci_off));
            cc.set_column_index_length(Some(new_ci_len));
            cc.set_offset_index_offset(Some(new_oi_off));
            cc.set_offset_index_length(Some(new_oi_len));
        }

        encode_footer(
            &mut out,
            footer.properties(),
            footer.schema(),
            &[new_rg],
            true,
        )
        .unwrap();
        Bytes::from(out)
    }

    fn strip_chunk_nan_counts_without_page_index(raw: &Bytes) -> Bytes {
        rewrite_footer(raw, |props, _, rgs| {
            props.set_column_orders(Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]));
            for rg in rgs {
                let stats = rg.column(0).statistics().cloned();
                let mut cc = rg.column_mut(0);
                if let Some(stats) = stats {
                    cc.set_statistics(Some(stats.with_nan_count(None)));
                }
                cc.set_column_index_offset(None);
                cc.set_column_index_length(None);
                cc.set_offset_index_offset(None);
                cc.set_offset_index_length(None);
            }
        })
    }

    fn open_with_page_index(bytes: &Bytes) -> ParquetFile {
        ParquetFile::open(
            bytes,
            OpenOptions::default().with_page_index(PageIndexPolicy::Optional),
        )
        .unwrap()
    }

    fn scan_metrics(bytes: &Bytes, meta: &ParquetFile, filter: ScanFilter) -> ScanMetrics {
        let mut r = meta
            .scan(ScanOptions::new().with_filter(filter))
            .unwrap()
            .into_reader(bytes.clone());
        let _: Vec<RecordBatch> = r.by_ref().collect::<Result<_, _>>().unwrap();
        r.metrics()
    }

    struct FloatFixture {
        label: &'static str,
        phys: PhysicalType,
        batch_mixed_nan: RecordBatch,
        rg0_mixed_nan: RecordBatch,
        rg1_two: RecordBatch,
        batch_no_nan: RecordBatch,
        batch_all_nan_mixed_signs: RecordBatch,
        neg_nan_bytes: Vec<u8>,
        pos_nan_bytes: Vec<u8>,
        s1: ScalarValue,
        s1_5: ScalarValue,
        s2: ScalarValue,
    }

    let f16_schema = schema_of(vec![Field::new("x", DataType::Float16, false)]);
    let f16_neg_nan = F16::from_bits(0xfe00);
    let f16_pos_nan = F16::from_bits(0x7e00);
    let f16_one = F16::from_f32(1.0);
    let f16_two = F16::from_f32(2.0);

    let f32_schema = schema_of(vec![Field::new("x", DataType::Float32, false)]);
    let f32_neg_nan = f32::from_bits(0xffc0_0000);
    let f32_pos_nan = f32::from_bits(0x7fc0_0000);

    let f64_schema = schema_of(vec![Field::new("x", DataType::Float64, false)]);
    let f64_neg_nan = f64::from_bits(0xfff8_0000_0000_0000);
    let f64_pos_nan = f64::from_bits(0x7ff8_0000_0000_0000);

    let fixtures = [
        FloatFixture {
            label: "f16",
            phys: PhysicalType::FIXED_LEN_BYTE_ARRAY,
            batch_mixed_nan: RecordBatch::try_new(
                Arc::clone(&f16_schema),
                vec![Arc::new(Float16Array::from(vec![
                    f16_one,
                    f16_pos_nan,
                    f16_two,
                ]))],
            )
            .unwrap(),
            rg0_mixed_nan: RecordBatch::try_new(
                Arc::clone(&f16_schema),
                vec![Arc::new(Float16Array::from(vec![f16_one, f16_pos_nan]))],
            )
            .unwrap(),
            rg1_two: RecordBatch::try_new(
                Arc::clone(&f16_schema),
                vec![Arc::new(Float16Array::from(vec![f16_two]))],
            )
            .unwrap(),
            batch_no_nan: RecordBatch::try_new(
                Arc::clone(&f16_schema),
                vec![Arc::new(Float16Array::from(vec![
                    f16_one, f16_one, f16_two, f16_two,
                ]))],
            )
            .unwrap(),
            batch_all_nan_mixed_signs: RecordBatch::try_new(
                Arc::clone(&f16_schema),
                vec![Arc::new(Float16Array::from(vec![
                    f16_neg_nan,
                    f16_pos_nan,
                    f16_two,
                ]))],
            )
            .unwrap(),
            neg_nan_bytes: f16_neg_nan.to_le_bytes().to_vec(),
            pos_nan_bytes: f16_pos_nan.to_le_bytes().to_vec(),
            s1: ScalarValue::Float32(1.0),
            s1_5: ScalarValue::Float32(1.5),
            s2: ScalarValue::Float32(2.0),
        },
        FloatFixture {
            label: "f32",
            phys: PhysicalType::FLOAT,
            batch_mixed_nan: RecordBatch::try_new(
                Arc::clone(&f32_schema),
                vec![Arc::new(Float32Array::from(vec![1.0, f32_pos_nan, 2.0]))],
            )
            .unwrap(),
            rg0_mixed_nan: RecordBatch::try_new(
                Arc::clone(&f32_schema),
                vec![Arc::new(Float32Array::from(vec![1.0, f32_pos_nan]))],
            )
            .unwrap(),
            rg1_two: RecordBatch::try_new(
                Arc::clone(&f32_schema),
                vec![Arc::new(Float32Array::from(vec![2.0]))],
            )
            .unwrap(),
            batch_no_nan: RecordBatch::try_new(
                Arc::clone(&f32_schema),
                vec![Arc::new(Float32Array::from(vec![1.0, 1.0, 2.0, 2.0]))],
            )
            .unwrap(),
            batch_all_nan_mixed_signs: RecordBatch::try_new(
                Arc::clone(&f32_schema),
                vec![Arc::new(Float32Array::from(vec![
                    f32_neg_nan,
                    f32_pos_nan,
                    2.0,
                ]))],
            )
            .unwrap(),
            neg_nan_bytes: f32_neg_nan.to_le_bytes().to_vec(),
            pos_nan_bytes: f32_pos_nan.to_le_bytes().to_vec(),
            s1: ScalarValue::Float32(1.0),
            s1_5: ScalarValue::Float32(1.5),
            s2: ScalarValue::Float32(2.0),
        },
        FloatFixture {
            label: "f64",
            phys: PhysicalType::DOUBLE,
            batch_mixed_nan: RecordBatch::try_new(
                Arc::clone(&f64_schema),
                vec![Arc::new(Float64Array::from(vec![1.0, f64_pos_nan, 2.0]))],
            )
            .unwrap(),
            rg0_mixed_nan: RecordBatch::try_new(
                Arc::clone(&f64_schema),
                vec![Arc::new(Float64Array::from(vec![1.0, f64_pos_nan]))],
            )
            .unwrap(),
            rg1_two: RecordBatch::try_new(
                Arc::clone(&f64_schema),
                vec![Arc::new(Float64Array::from(vec![2.0]))],
            )
            .unwrap(),
            batch_no_nan: RecordBatch::try_new(
                Arc::clone(&f64_schema),
                vec![Arc::new(Float64Array::from(vec![1.0, 1.0, 2.0, 2.0]))],
            )
            .unwrap(),
            batch_all_nan_mixed_signs: RecordBatch::try_new(
                Arc::clone(&f64_schema),
                vec![Arc::new(Float64Array::from(vec![
                    f64_neg_nan,
                    f64_pos_nan,
                    2.0,
                ]))],
            )
            .unwrap(),
            neg_nan_bytes: f64_neg_nan.to_le_bytes().to_vec(),
            pos_nan_bytes: f64_pos_nan.to_le_bytes().to_vec(),
            s1: ScalarValue::Float64(1.0),
            s1_5: ScalarValue::Float64(1.5),
            s2: ScalarValue::Float64(2.0),
        },
    ];

    for f in fixtures {
        let pred_filter = |pred: ValuePredicate| {
            ScanFilter::expr(ColumnPredicate::new(ColumnSelector::Name("x".into()), pred))
        };
        let preds = [
            ("eq1", pred_filter(ValuePredicate::Eq(f.s1.clone()))),
            ("ne1", pred_filter(ValuePredicate::NotEq(f.s1.clone()))),
            (
                "le1",
                pred_filter(ValuePredicate::Range {
                    lower: None,
                    upper: Some((f.s1.clone(), true)),
                }),
            ),
            (
                "between1",
                pred_filter(ValuePredicate::Range {
                    lower: Some((f.s1.clone(), true)),
                    upper: Some((f.s1.clone(), true)),
                }),
            ),
            (
                "gt1.5",
                pred_filter(ValuePredicate::Range {
                    lower: Some((f.s1_5.clone(), false)),
                    upper: None,
                }),
            ),
            ("eq2", pred_filter(ValuePredicate::Eq(f.s2.clone()))),
            ("ne2", pred_filter(ValuePredicate::NotEq(f.s2.clone()))),
        ];

        // 1) Page-index pruning with omitted `ColumnIndex.nan_counts = None` on
        //    Page 0 = [1.0, NaN], Page 1 = [2.0].
        let raw_pages = write_pages(std::slice::from_ref(&f.batch_mixed_nan), 2);
        let no_page_nans = strip_page_nan_counts(&raw_pages, f.phys);
        let meta_no_page_nans = open_with_page_index(&no_page_nans);
        let ci = meta_no_page_nans
            .page_index()
            .unwrap()
            .column_index(0, 0)
            .unwrap();
        assert_eq!(ci.num_pages(), 2, "{} expected 2 pages", f.label);
        assert!(ci.nan_counts().is_none(), "{} nan_counts omitted", f.label);
        for (name, filter) in &preds {
            assert_matches_reference(
                &no_page_nans,
                &meta_no_page_nans,
                &ReferenceQuery::new().with_filter(filter.clone()),
                &[1, 4],
                &format!("{} page nan_counts=None {name}", f.label),
            );
        }
        assert_eq!(
            scan_metrics(&no_page_nans, &meta_no_page_nans, preds[4].1.clone()).pages_skipped,
            1,
            "{} gt1.5 still skips Page 0",
            f.label
        );
        assert_eq!(
            scan_metrics(&no_page_nans, &meta_no_page_nans, preds[5].1.clone()).pages_skipped,
            1,
            "{} eq2 still skips Page 0",
            f.label
        );

        // 2) Row-group Statistics pruning with omitted `Statistics.nan_count = None`
        //    on RG 0 = [1.0, NaN], RG 1 = [2.0].
        let raw_rgs = write_pages(&[f.rg0_mixed_nan, f.rg1_two], 100);
        let no_rg_nans = strip_chunk_nan_counts_without_page_index(&raw_rgs);
        let meta_no_rg_nans = ParquetFile::open(&no_rg_nans, OpenOptions::default()).unwrap();
        assert_eq!(
            meta_no_rg_nans.num_row_groups(),
            2,
            "{} expected 2 RGs",
            f.label
        );
        for (name, filter) in &preds {
            assert_matches_reference(
                &no_rg_nans,
                &meta_no_rg_nans,
                &ReferenceQuery::new().with_filter(filter.clone()),
                &[1, 4],
                &format!("{} rg nan_count=None {name}", f.label),
            );
        }
        assert_eq!(
            scan_metrics(&no_rg_nans, &meta_no_rg_nans, preds[4].1.clone()).row_groups_pruned,
            1,
            "{} gt1.5 still prunes RG 0",
            f.label
        );

        // 3) Explicit `ColumnIndex.nan_counts = Some([0, 0])` on [1.0, 1.0] + [2.0, 2.0]:
        //    pruning still proves AllExcluded/AllMatched accurately.
        let explicit_zero = write_pages(&[f.batch_no_nan], 2);
        let meta_explicit_zero = open_with_page_index(&explicit_zero);
        let ci_zero = meta_explicit_zero
            .page_index()
            .unwrap()
            .column_index(0, 0)
            .unwrap();
        assert_eq!(ci_zero.nan_counts(), Some(&[0, 0][..]));
        for (name, filter) in &preds {
            assert_matches_reference(
                &explicit_zero,
                &meta_explicit_zero,
                &ReferenceQuery::new().with_filter(filter.clone()),
                &[1, 4],
                &format!("{} explicit nan_counts=[0,0] {name}", f.label),
            );
        }
        assert_eq!(
            scan_metrics(&explicit_zero, &meta_explicit_zero, preds[0].1.clone()).pages_skipped,
            1,
            "{} eq1 skips Page 1 when nan_counts=[0,0]",
            f.label
        );
        assert_eq!(
            scan_metrics(&explicit_zero, &meta_explicit_zero, preds[1].1.clone()).pages_skipped,
            1,
            "{} ne1 skips Page 0 when nan_counts=[0,0]",
            f.label
        );

        // 4) All-NaN Page 0 = [-NaN, +NaN] (min = -NaN, max = +NaN) + Page 1 = [2.0]:
        //    both explicit `nan_counts = Some([2, 0])` and omitted `nan_counts = None`
        //    return exact rows and prune Page 0 for positive comparisons.
        let all_nan_explicit = write_pages(&[f.batch_all_nan_mixed_signs], 2);
        let all_nan_omitted = strip_page_nan_counts(&all_nan_explicit, f.phys);
        for (tag, bytes) in [
            ("explicit-nan-counts", all_nan_explicit),
            ("omitted-nan-counts", all_nan_omitted),
        ] {
            let meta = open_with_page_index(&bytes);
            let ci = meta.page_index().unwrap().column_index(0, 0).unwrap();
            assert_eq!(
                ci.min_value(0),
                Some(f.neg_nan_bytes.as_slice()),
                "{} {tag} Page 0 min should be -NaN",
                f.label
            );
            assert_eq!(
                ci.max_value(0),
                Some(f.pos_nan_bytes.as_slice()),
                "{} {tag} Page 0 max should be +NaN",
                f.label
            );
            for (name, filter) in preds.iter().chain(&[
                ("is_not_null", pred_filter(ValuePredicate::IsNotNull)),
                ("is_null", pred_filter(ValuePredicate::IsNull)),
            ]) {
                assert_matches_reference(
                    &bytes,
                    &meta,
                    &ReferenceQuery::new().with_filter(filter.clone()),
                    &[1, 4],
                    &format!("{} all-NaN [-NaN,+NaN] {tag} {name}", f.label),
                );
            }
            assert_eq!(
                scan_metrics(&bytes, &meta, preds[2].1.clone()).row_groups_pruned,
                1,
                "{} {tag} le1 prunes RG via chunk stats (min=max=2.0)",
                f.label
            );
            assert_eq!(
                scan_metrics(&bytes, &meta, preds[4].1.clone()).pages_skipped,
                1,
                "{} {tag} gt1.5 skips all-NaN Page 0",
                f.label
            );
            assert_eq!(
                scan_metrics(&bytes, &meta, preds[5].1.clone()).pages_skipped,
                1,
                "{} {tag} eq2 skips all-NaN Page 0",
                f.label
            );
        }
    }
}

#[test]
fn ieee_total_order_nullable_and_repeated_list_float_pages() {
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::metadata::{
        ColumnIndexBuilder, decode_page_indexes, encode_column_index, encode_offset_index,
    };

    let write_with_pages = |batch: &RecordBatch, data_page_rows: usize| -> Bytes {
        let opts = WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(data_page_rows)
            .with_statistics(StatisticsLevel::Page)
            .with_offset_index(true);
        let mut raw = Vec::new();
        let mut w = ParquetWriter::try_new_with(&mut raw, batch.schema(), opts).unwrap();
        w.write(batch).unwrap();
        w.finish().unwrap();
        Bytes::from(raw)
    };

    let strip_col0_nan_counts = |raw: &Bytes, phys: PhysicalType| -> Bytes {
        let footer = decode_footer(raw, &MetadataOptions::default()).unwrap();
        let orig_rg = &footer.row_groups()[0];
        let orig_cc = orig_rg.column(0);
        let ci_off = orig_cc.column_index_offset().unwrap() as usize;
        let ci_len = orig_cc.column_index_length().unwrap() as usize;
        let oi_off = orig_cc.offset_index_offset().unwrap() as usize;
        let oi_len = orig_cc.offset_index_length().unwrap() as usize;
        let pi_start = ci_off.min(oi_off);
        let pi_end = (ci_off + ci_len).max(oi_off + oi_len);
        let pi_set = decode_page_indexes(&footer, &raw[pi_start..pi_end], pi_start as u64).unwrap();
        let orig_ci = pi_set.column_index(0, 0).unwrap();
        let orig_oi = pi_set.offset_index(0, 0).unwrap();

        let mut cib = ColumnIndexBuilder::new(phys);
        for p in 0..orig_ci.num_pages() {
            cib.append(
                orig_ci.is_null_page(p),
                orig_ci.min_value(p).unwrap_or(&[]),
                orig_ci.max_value(p).unwrap_or(&[]),
                orig_ci.null_counts().map(|nc| nc[p]),
                None,
            );
        }
        cib.set_boundary_order(orig_ci.boundary_order());
        let new_ci = cib.build().unwrap();

        let mut out = raw[..pi_start].to_vec();
        let new_ci_off = out.len() as i64;
        encode_column_index(&mut out, &new_ci).unwrap();
        let new_ci_len = (out.len() as i64 - new_ci_off) as i32;
        let new_oi_off = out.len() as i64;
        encode_offset_index(&mut out, orig_oi).unwrap();
        let new_oi_len = (out.len() as i64 - new_oi_off) as i32;

        let mut new_rg = orig_rg.clone();
        {
            let mut cc = new_rg.column_mut(0);
            cc.set_column_index_offset(Some(new_ci_off));
            cc.set_column_index_length(Some(new_ci_len));
            cc.set_offset_index_offset(Some(new_oi_off));
            cc.set_offset_index_length(Some(new_oi_len));
        }
        encode_footer(
            &mut out,
            footer.properties(),
            footer.schema(),
            &[new_rg],
            true,
        )
        .unwrap();
        Bytes::from(out)
    };

    let neg_nan = f64::from_bits(0xfff8_0000_0000_0000);
    let pos_nan = f64::from_bits(0x7ff8_0000_0000_0000);

    // 1) Nullable Float64 across 5 pages:
    //    Page 0: [NULL, NULL]       (all-null)
    //    Page 1: [1.0, +NaN]        (mixed non-NaN + NaN)
    //    Page 2: [-NaN, +NaN]       (all-NaN mixed signs)
    //    Page 3: [-NaN, NULL]       (nullable all-NaN + NULL)
    //    Page 4: [2.0, NULL]        (nullable non-NaN)
    let nullable_schema = schema_of(vec![Field::new("x", DataType::Float64, true)]);
    let nullable_batch = RecordBatch::try_new(
        Arc::clone(&nullable_schema),
        vec![Arc::new(Float64Array::from(vec![
            None,
            None,
            Some(1.0),
            Some(pos_nan),
            Some(neg_nan),
            Some(pos_nan),
            Some(neg_nan),
            None,
            Some(2.0),
            None,
        ]))],
    )
    .unwrap();
    let nullable_explicit = write_with_pages(&nullable_batch, 2);
    let nullable_omitted = strip_col0_nan_counts(&nullable_explicit, PhysicalType::DOUBLE);

    let pred = |p: ValuePredicate, null_allowed: bool| -> ScanFilter {
        par1_reader::filter::ColumnPredicate::new(ColumnSelector::Name("x".into()), p)
            .with_null_allowed(null_allowed)
            .into()
    };
    let nullable_filters = [
        (
            "eq1",
            pred(ValuePredicate::Eq(ScalarValue::Float64(1.0)), false),
        ),
        (
            "ne1-no-null",
            pred(ValuePredicate::NotEq(ScalarValue::Float64(1.0)), false),
        ),
        (
            "ne1-with-null",
            pred(ValuePredicate::NotEq(ScalarValue::Float64(1.0)), true),
        ),
        (
            "le1",
            pred(
                ValuePredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Float64(1.0), true)),
                },
                false,
            ),
        ),
        (
            "eq2",
            pred(ValuePredicate::Eq(ScalarValue::Float64(2.0)), false),
        ),
        (
            "gt1.5",
            pred(
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Float64(1.5), false)),
                    upper: None,
                },
                false,
            ),
        ),
        ("is_null", pred(ValuePredicate::IsNull, false)),
        ("is_not_null", pred(ValuePredicate::IsNotNull, false)),
    ];

    for (tag, bytes) in [
        ("explicit-nan-counts", nullable_explicit),
        ("omitted-nan-counts", nullable_omitted),
    ] {
        let meta = ParquetFile::open(
            &bytes,
            OpenOptions::default().with_page_index(PageIndexPolicy::Optional),
        )
        .unwrap();
        let ci = meta.page_index().unwrap().column_index(0, 0).unwrap();
        assert_eq!(ci.num_pages(), 5, "{tag} expected 5 pages");
        assert!(ci.is_null_page(0), "{tag} page 0 all-null");
        assert_eq!(ci.min_value(2), Some(neg_nan.to_le_bytes().as_slice()));
        assert_eq!(ci.max_value(2), Some(pos_nan.to_le_bytes().as_slice()));
        assert_eq!(ci.min_value(3), Some(neg_nan.to_le_bytes().as_slice()));
        assert_eq!(ci.max_value(3), Some(neg_nan.to_le_bytes().as_slice()));

        for (name, filter) in &nullable_filters {
            assert_matches_reference(
                &bytes,
                &meta,
                &ReferenceQuery::new().with_filter(filter.clone()),
                &[1, 3, 10],
                &format!("nullable f64 {tag} {name}"),
            );
        }

        // Confirm validate_column_index accepted the page index and pruned
        // all-null, non-overlapping, and all-NaN pages.
        let mut r = meta
            .scan(ScanOptions::new().with_filter(nullable_filters[4].1.clone()))
            .unwrap()
            .into_reader(bytes.clone());
        let _: Vec<RecordBatch> = r.by_ref().collect::<Result<_, _>>().unwrap();
        assert_eq!(
            r.metrics().pages_skipped,
            4,
            "{tag} eq2 should skip Pages 0, 1, 2, 3"
        );

        let mut r_null = meta
            .scan(ScanOptions::new().with_filter(nullable_filters[6].1.clone()))
            .unwrap()
            .into_reader(bytes.clone());
        let _: Vec<RecordBatch> = r_null.by_ref().collect::<Result<_, _>>().unwrap();
        assert_eq!(
            r_null.metrics().pages_skipped,
            2,
            "{tag} is_null should skip non-null Pages 1 and 2"
        );
    }

    // 2) Repeated List<Float64> written by par1-writer where per-page nan_count
    //    exceeds page row_count (5 NaNs across 2 rows on Page 0; 3 NaNs across
    //    2 rows on Page 1 with non-NaN bounds [1.0, 2.0]) plus empty/null lists.
    let item_field = Arc::new(Field::new("item", DataType::Float64, true));
    let list_values = Float64Array::from(vec![
        Some(neg_nan),
        Some(pos_nan),
        Some(pos_nan), // row 0: 3 NaNs
        Some(neg_nan),
        Some(pos_nan), // row 1: 2 NaNs -> Page 0 has 2 rows, 5 NaNs (all-NaN)
        Some(1.0),
        Some(pos_nan),
        Some(pos_nan), // row 2: 1.0 + 2 NaNs
        Some(2.0),
        Some(pos_nan), // row 3: 2.0 + 1 NaN -> Page 1 has 2 rows, 3 NaNs, [1.0, 2.0]
                       // row 4: [], row 5: NULL -> Page 2 is all-null
    ]);
    let list_arr = ListArray::try_new(
        item_field,
        OffsetBuffer::new(vec![0i32, 3, 5, 8, 10, 10, 10].into()),
        Arc::new(list_values),
        Some(NullBuffer::from(vec![true, true, true, true, true, false])),
    )
    .unwrap();
    let k_arr = Int32Array::from(vec![1, 2, 3, 4, 5, 6]);
    let list_schema = schema_of(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("xs", list_arr.data_type().clone(), true),
    ]);
    let list_batch = RecordBatch::try_new(
        Arc::clone(&list_schema),
        vec![Arc::new(k_arr), Arc::new(list_arr)],
    )
    .unwrap();
    let list_bytes = write_with_pages(&list_batch, 2);
    let list_meta = ParquetFile::open(
        &list_bytes,
        OpenOptions::default().with_page_index(PageIndexPolicy::Optional),
    )
    .unwrap();

    // Verify repeated leaf metadata has IEEE_754_TOTAL_ORDER and per-page
    // nan_counts > row_count (Page 0: 3 NaNs in 1 row; Page 1: 2 NaNs in 1 row;
    // Page 2: 2 NaNs + 1.0 in 1 row; Page 3: 1 NaN + 2.0 in 1 row; Page 4: all-null).
    assert_eq!(
        list_meta.properties().column_orders().unwrap()[1],
        ColumnOrder::IEEE_754_TOTAL_ORDER
    );
    let xs_ci = list_meta.page_index().unwrap().column_index(0, 1).unwrap();
    assert_eq!(xs_ci.num_pages(), 5);
    assert_eq!(xs_ci.nan_counts(), Some(&[3, 2, 2, 1, 0][..]));
    assert!(xs_ci.is_null_page(4));

    // Verify StatisticsConverter preserves exact (-NaN, +NaN) page bounds on the repeated leaf.
    let xs_conv = StatisticsConverter::try_new(&list_meta, 1).unwrap();
    let page_mins = xs_conv.page_mins(0).unwrap().unwrap();
    let page_maxes = xs_conv.page_maxes(0).unwrap().unwrap();
    let min_arr = page_mins.as_any().downcast_ref::<Float64Array>().unwrap();
    let max_arr = page_maxes.as_any().downcast_ref::<Float64Array>().unwrap();
    for p in [0usize, 1] {
        assert_eq!(min_arr.value(p).to_bits(), neg_nan.to_bits());
        assert_eq!(max_arr.value(p).to_bits(), pos_nan.to_bits());
    }
    assert_eq!(min_arr.value(2), 1.0);
    assert_eq!(max_arr.value(2), 1.0);
    assert_eq!(min_arr.value(3), 2.0);
    assert_eq!(max_arr.value(3), 2.0);
    assert!(min_arr.is_null(4));
    assert!(max_arr.is_null(4));

    // Filtered reads using sibling scalar column + batch filter on `xs` match reference.
    for (name, query) in [
        ("unfiltered", ReferenceQuery::new()),
        (
            "k>=3",
            ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("k".into()),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(3), true)),
                    upper: None,
                },
            ))),
        ),
        (
            "k<=2",
            ReferenceQuery::new().with_filter(ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("k".into()),
                ValuePredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(2), true)),
                },
            ))),
        ),
        (
            "batch-non-empty-list",
            ReferenceQuery::new().with_filter(ScanFilter::Batch {
                columns: Columns::names(["xs"]),
                filter: Arc::new(|b: &RecordBatch| {
                    let xs = b.column(0).as_any().downcast_ref::<ListArray>().unwrap();
                    let out: Vec<Option<bool>> = (0..b.num_rows())
                        .map(|i| Some(!xs.is_null(i) && !xs.value(i).is_empty()))
                        .collect();
                    Ok(BooleanArray::from(out))
                }),
            }),
        ),
    ] {
        assert_matches_reference(
            &list_bytes,
            &list_meta,
            &query,
            &[1, 2, 6],
            &format!("repeated list<f64> {name}"),
        );
    }
}

#[test]
fn predicate_semantics_survive_pruning_and_page_evaluation() {
    let values = vec![
        Some("AB"),
        Some("ab"),
        Some("Ab"),
        Some("B"),
        Some("Ä"),
        Some("ä"),
        None,
    ];
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..7)) as ArrayRef,
        ),
        ("s", Arc::new(StringArray::from(values)) as ArrayRef),
        (
            "f",
            Arc::new(Float64Array::from(vec![
                f64::NAN,
                -f64::NAN,
                0.,
                1.,
                2.,
                3.,
                4.,
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let target = ColumnSelector::Name("s".into());
    let text = |s: &'static str| ScalarValue::Bytes(Bytes::from_static(s.as_bytes()));
    let ascii = Collation::AsciiCaseInsensitive;
    let defaults = PredicateSemantics::new()
        .with_collation(ascii)
        .with_float_comparison(FloatComparison::TotalOrder);
    let string = |pred| ColumnPredicate::new(target.clone(), pred);
    let nan = || {
        ColumnPredicate::new(
            ColumnSelector::Name("f".into()),
            ValuePredicate::Eq(ScalarValue::Float64(f64::NAN)),
        )
    };

    for dictionary in [false, true] {
        // The first group contains no literal "ab" in its byte statistics or Bloom filter.
        let file = write_parquet_rgs_with_props(
            &[batch.slice(0, 1), batch.slice(1, 6)],
            WriterProperties::builder()
                .set_dictionary_enabled(dictionary)
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_bloom_filter_enabled(true)
                .build(),
        );

        let mut disabled = PruningOptions::DECODE_ONLY;
        disabled.dictionary_pages = false;
        for pruning in [PruningOptions::ALL, disabled] {
            let ids = |opts: ScanOptions| -> Vec<i32> {
                let reader = ParquetReader::open_with(
                    file.clone(),
                    opts.with_predicate_semantics(defaults)
                        .with_columns(Columns::Roots(vec![0]))
                        .with_pruning(pruning),
                )
                .unwrap();
                let mut ids = Vec::new();
                for batch in reader {
                    let batch = batch.unwrap();
                    let col = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap();
                    ids.extend_from_slice(col.values());
                }

                ids
            };
            let eq = string(ValuePredicate::Eq(text("ab")));
            assert_eq!(
                ids(ScanOptions::new().with_filter(eq.clone().or_null())),
                [0, 1, 2, 6]
            );
            assert_eq!(
                ids(ScanOptions::new().with_filters([
                    eq.clone(),
                    string(ValuePredicate::Eq(text("AB"))).with_collation(Collation::Binary),
                ])),
                [0]
            );
            assert_eq!(
                ids(ScanOptions::new().with_filter(string(ValuePredicate::NotEq(text("AB"))))),
                [3, 4, 5]
            );
            assert_eq!(
                ids(
                    ScanOptions::new().with_filter(string(ValuePredicate::Range {
                        lower: Some((text("ab"), true)),
                        upper: Some((text("B"), false)),
                    }))
                ),
                [0, 1, 2]
            );

            let set = Arc::from([text("B"), text("ä"), text("AB"), text("ab")]);
            assert_eq!(
                ids(ScanOptions::new().with_filter(string(ValuePredicate::In(Arc::clone(&set))))),
                [0, 1, 2, 3, 5]
            );
            assert_eq!(
                ids(ScanOptions::new().with_filter(string(ValuePredicate::NotIn(set)))),
                [4]
            );

            // An exact LIKE may fold to equality internally but retains its own semantics.
            let like = string(ValuePredicate::Like {
                pattern: Bytes::from_static(b"ab"),
                escape: None,
                negated: false,
            });
            assert_eq!(ids(ScanOptions::new().with_filter(like)), [1]);

            let all_nans = nan().with_float_comparison(FloatComparison::NanGreatest);
            assert_eq!(
                ids(ScanOptions::new().with_filters([all_nans.clone(), eq])),
                [0, 1]
            );
            // Overriding only string comparisons still inherits TotalOrder for floats.
            let inherited = nan().with_collation(Collation::Binary);
            assert_eq!(
                ids(ScanOptions::new().with_filters([all_nans, inherited])),
                [0]
            );
            let dynamic = DynamicPredicate::new(
                ColumnSelector::Name("f".into()),
                MutableDynamicFilter::new(Some(nan().predicate)),
            )
            .with_semantics(
                PredicateSemantics::new().with_float_comparison(FloatComparison::NanGreatest),
            );
            assert_eq!(ids(ScanOptions::new().with_filter(dynamic)), [0, 1]);
        }
    }
}

#[test]
fn float_compare_mode_end_to_end_encodings_and_distinct_nans() {
    use par1_arrow::writer::{
        ColumnOptions, Encoding as WriteEncoding, ParquetWriter as ArrowPar1Writer,
        StatisticsLevel, WriteOptions,
    };

    let f16_neg_nan = F16::from_bits(0xfe01);
    let f16_qnan1 = F16::from_bits(0x7e01);
    let f16_qnan2 = F16::from_bits(0x7e02);

    let f32_neg_nan = f32::from_bits(0xffc0_0001);
    let f32_qnan1 = f32::from_bits(0x7fc0_0001);
    let f32_qnan2 = f32::from_bits(0x7fc0_0002);

    let f64_neg_nan = f64::from_bits(0xfff8_0000_0000_0001);
    let f64_qnan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let f64_qnan2 = f64::from_bits(0x7ff8_0000_0000_0002);

    let ids: Vec<i32> = (0..11).collect();
    let f16_vals: Vec<Option<F16>> = vec![
        None,
        Some(f16_neg_nan),
        Some(F16::NEG_INFINITY),
        Some(F16::from_f32(-1.0)),
        Some(F16::from_bits(0x8000)), // -0.0
        Some(F16::from_bits(0x0000)), // +0.0
        Some(F16::from_f32(42.0)),
        Some(F16::INFINITY),
        Some(f16_qnan1),
        Some(f16_qnan2),
        Some(F16::from_f32(42.0)),
    ];
    let f32_vals: Vec<Option<f32>> = vec![
        None,
        Some(f32_neg_nan),
        Some(f32::NEG_INFINITY),
        Some(-1.0),
        Some(-0.0),
        Some(0.0),
        Some(42.0),
        Some(f32::INFINITY),
        Some(f32_qnan1),
        Some(f32_qnan2),
        Some(42.0),
    ];
    let f64_vals: Vec<Option<f64>> = vec![
        None,
        Some(f64_neg_nan),
        Some(f64::NEG_INFINITY),
        Some(-1.0),
        Some(-0.0),
        Some(0.0),
        Some(42.0),
        Some(f64::INFINITY),
        Some(f64_qnan1),
        Some(f64_qnan2),
        Some(42.0),
    ];

    let schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("f16", DataType::Float16, true),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Float16Array::from(f16_vals.clone())),
            Arc::new(Float32Array::from(f32_vals.clone())),
            Arc::new(Float64Array::from(f64_vals.clone())),
        ],
    )
    .unwrap();

    // Build 3 files exercising PLAIN, RLE_DICTIONARY, and BYTE_STREAM_SPLIT (fallback).
    let write_with = |dict: bool, enc: Option<WriteEncoding>| -> Bytes {
        let mut col = ColumnOptions::new()
            .with_dictionary(dict)
            .with_statistics(StatisticsLevel::Page);
        if let Some(e) = enc {
            col = col.with_encoding(e);
        }
        let opts = WriteOptions::new()
            .with_column("f16", col.clone())
            .with_column("f32", col.clone())
            .with_column("f64", col);
        let mut buf = Vec::new();
        let mut writer =
            ArrowPar1Writer::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        Bytes::from(buf)
    };
    let files = [
        ("PLAIN", write_with(false, Some(WriteEncoding::PLAIN))),
        ("RLE_DICTIONARY", write_with(true, None)),
        (
            "BYTE_STREAM_SPLIT",
            write_with(false, Some(WriteEncoding::BYTE_STREAM_SPLIT)),
        ),
    ];

    let read_ids = |file: &Bytes,
                    mode: FloatComparison,
                    pruning: PruningOptions,
                    target: &str,
                    pred: ValuePredicate,
                    null_allowed: bool|
     -> Vec<i32> {
        let opts = ScanOptions::new()
            .with_float_comparison(mode)
            .with_pruning(pruning)
            .with_filter(
                ColumnPredicate::new(ColumnSelector::Name(target.into()), pred)
                    .with_null_allowed(null_allowed),
            );
        let reader = ParquetReader::open_with(file.clone(), opts).unwrap();
        let mut out = Vec::new();
        for b in reader {
            let b = b.unwrap();
            let col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            out.extend(col.values().iter().copied());
        }
        out
    };

    for (enc_name, file) in &files {
        for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
            let cols: &[(&str, ScalarValue, ScalarValue, ScalarValue, ScalarValue)] = &[
                (
                    "f16",
                    ScalarValue::Bytes(Bytes::copy_from_slice(&F16::from_f32(0.0).to_le_bytes())),
                    ScalarValue::Bytes(Bytes::copy_from_slice(&f16_qnan1.to_le_bytes())),
                    ScalarValue::Bytes(Bytes::copy_from_slice(
                        &F16::from_f32(65504.0).to_le_bytes(),
                    )),
                    ScalarValue::Bytes(Bytes::copy_from_slice(&F16::INFINITY.to_le_bytes())),
                ),
                (
                    "f32",
                    ScalarValue::Float32(0.0),
                    ScalarValue::Float32(f32_qnan1),
                    ScalarValue::Float32(1e38),
                    ScalarValue::Float32(f32::INFINITY),
                ),
                (
                    "f64",
                    ScalarValue::Float64(0.0),
                    ScalarValue::Float64(f64_qnan1),
                    ScalarValue::Float64(1e308),
                    ScalarValue::Float64(f64::INFINITY),
                ),
            ];
            for (col, zero, qnan1, max_fin, pos_inf) in cols {
                // Eq(0.0): matches -0.0 (4) and +0.0 (5) in ALL 3 modes.
                for mode in [
                    FloatComparison::Ieee,
                    FloatComparison::TotalOrder,
                    FloatComparison::NanGreatest,
                ] {
                    assert_eq!(
                        read_ids(
                            file,
                            mode,
                            pruning,
                            col,
                            ValuePredicate::Eq(zero.clone()),
                            false
                        ),
                        vec![4, 5],
                        "{enc_name} {col} Eq(0.0) in {mode:?}"
                    );
                }

                // Eq(qnan1): Ieee -> []; TotalOrder -> [8]; NanGreatest -> [1, 8, 9].
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::Ieee,
                        pruning,
                        col,
                        ValuePredicate::Eq(qnan1.clone()),
                        false
                    ),
                    Vec::<i32>::new(),
                    "{enc_name} {col} Eq(qnan1) Ieee"
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::TotalOrder,
                        pruning,
                        col,
                        ValuePredicate::Eq(qnan1.clone()),
                        false
                    ),
                    vec![8],
                    "{enc_name} {col} Eq(qnan1) TotalOrder"
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::NanGreatest,
                        pruning,
                        col,
                        ValuePredicate::Eq(qnan1.clone()),
                        false
                    ),
                    vec![1, 8, 9],
                    "{enc_name} {col} Eq(qnan1) NanGreatest"
                );

                // Upper-only x <= max_fin:
                // Ieee -> [2, 3, 4, 5, 6, 10]
                // TotalOrder -> [1, 2, 3, 4, 5, 6, 10] (-NaN passes; +NaN fails!)
                // NanGreatest -> [2, 3, 4, 5, 6, 10]
                let le_max = ValuePredicate::Range {
                    lower: None,
                    upper: Some((max_fin.clone(), true)),
                };
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::Ieee,
                        pruning,
                        col,
                        le_max.clone(),
                        false
                    ),
                    vec![2, 3, 4, 5, 6, 10],
                    "{enc_name} {col} <= max_fin Ieee"
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::TotalOrder,
                        pruning,
                        col,
                        le_max.clone(),
                        false
                    ),
                    vec![1, 2, 3, 4, 5, 6, 10],
                    "{enc_name} {col} <= max_fin TotalOrder"
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::NanGreatest,
                        pruning,
                        col,
                        le_max,
                        false
                    ),
                    vec![2, 3, 4, 5, 6, 10],
                    "{enc_name} {col} <= max_fin NanGreatest"
                );

                // Lower-only x > +inf:
                // Ieee -> []
                // TotalOrder -> [8, 9] (+NaNs only)
                // NanGreatest -> [1, 8, 9] (all NaNs)
                let gt_inf = ValuePredicate::Range {
                    lower: Some((pos_inf.clone(), false)),
                    upper: None,
                };
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::Ieee,
                        pruning,
                        col,
                        gt_inf.clone(),
                        false
                    ),
                    Vec::<i32>::new()
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::TotalOrder,
                        pruning,
                        col,
                        gt_inf.clone(),
                        false
                    ),
                    vec![8, 9]
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::NanGreatest,
                        pruning,
                        col,
                        gt_inf,
                        false
                    ),
                    vec![1, 8, 9]
                );

                // Lower-only x >= 0.0 with null_allowed = true:
                // Ieee -> [0, 4, 5, 6, 7, 10]
                // TotalOrder -> [0, 4, 5, 6, 7, 8, 9, 10] (+NaNs pass, -NaN fails)
                // NanGreatest -> [0, 1, 4, 5, 6, 7, 8, 9, 10] (all NaNs pass)
                let ge_zero = ValuePredicate::Range {
                    lower: Some((zero.clone(), true)),
                    upper: None,
                };
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::Ieee,
                        pruning,
                        col,
                        ge_zero.clone(),
                        true
                    ),
                    vec![0, 4, 5, 6, 7, 10]
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::TotalOrder,
                        pruning,
                        col,
                        ge_zero.clone(),
                        true
                    ),
                    vec![0, 4, 5, 6, 7, 8, 9, 10]
                );
                assert_eq!(
                    read_ids(
                        file,
                        FloatComparison::NanGreatest,
                        pruning,
                        col,
                        ge_zero,
                        true
                    ),
                    vec![0, 1, 4, 5, 6, 7, 8, 9, 10]
                );
            }
        }
    }
}

#[test]
fn float_compare_mode_pruning_nan_counts_bloom_and_dynamic() {
    use par1_arrow::writer::{
        BloomFilterOptions, ColumnOptions, Encoding as WriteEncoding,
        ParquetWriter as ArrowPar1Writer, StatisticsLevel, WriteOptions,
    };

    let schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("v", DataType::Float64, false),
    ]));
    let pos_qnan = f64::from_bits(0x7ff8_0000_0000_0001);
    let neg_qnan = f64::from_bits(0xfff8_0000_0000_0001);

    let make_batch = |ids: &[i32], vals: &[f64]| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(Float64Array::from(vals.to_vec())),
            ],
        )
        .unwrap()
    };

    // 4 row groups:
    // RG 0: [42.0, +qNaN]  (min=42, max=42, nan_count=1) -> critical f64 <= 1e308 test!
    // RG 1: [42.0, -qNaN]  (min=42, max=42, nan_count=1)
    // RG 2: [-0.0, 20.0]   (min=-0.0, max=20, nan_count=0)
    // RG 3: [1000.0, 2000.0] (min=1000, max=2000, nan_count=0)
    let rgs = [
        make_batch(&[0, 1], &[42.0, pos_qnan]),
        make_batch(&[2, 3], &[42.0, neg_qnan]),
        make_batch(&[4, 5], &[-0.0, 20.0]),
        make_batch(&[6, 7], &[1000.0, 2000.0]),
    ];

    // File A: written with par1-writer (populates RG nan_count, ColumnIndex nan_counts, Bloom).
    let file_with_nan_counts = {
        let col = ColumnOptions::new()
            .with_dictionary(false)
            .with_encoding(WriteEncoding::PLAIN)
            .with_statistics(StatisticsLevel::Page)
            .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.01)));
        let opts = WriteOptions::new()
            .with_column("v", col)
            .with_max_row_group_rows(Some(2));
        let mut buf = Vec::new();
        let mut writer =
            ArrowPar1Writer::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
        for b in &rgs {
            writer.write(b).unwrap();
            writer.flush_row_group().unwrap();
        }
        writer.finish().unwrap();
        Bytes::from(buf)
    };

    // File B: TYPE_DEFINED_ORDER file with RG `nan_count` and page-index offsets stripped.
    let file_without_nan_counts =
        rewrite_footer(&file_with_nan_counts, |file_meta, _, row_groups| {
            file_meta.set_column_orders(Some(vec![
                ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
                ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            ]));
            for rg in row_groups {
                let stripped = rg
                    .column(1)
                    .statistics()
                    .cloned()
                    .map(|s| s.with_nan_count(None));
                let mut chunk = rg.column_mut(1);
                chunk.set_statistics(stripped);
                chunk.set_column_index_offset(None);
                chunk.set_column_index_length(None);
                chunk.set_offset_index_offset(None);
                chunk.set_offset_index_length(None);
            }
        });

    // File C: IEEE_754_TOTAL_ORDER file with RG `nan_count` and page-index offsets stripped.
    let file_ieee_without_nan_counts = rewrite_footer(&file_with_nan_counts, |_, _, row_groups| {
        for rg in row_groups {
            let stripped = rg
                .column(1)
                .statistics()
                .cloned()
                .map(|s| s.with_nan_count(None));
            let mut chunk = rg.column_mut(1);
            chunk.set_statistics(stripped);
            chunk.set_column_index_offset(None);
            chunk.set_column_index_length(None);
            chunk.set_offset_index_offset(None);
            chunk.set_offset_index_length(None);
        }
    });

    let run = |file: &Bytes,
               mode: FloatComparison,
               pred: ValuePredicate|
     -> (Vec<i32>, ScanMetrics, Vec<(usize, SkipReason)>) {
        let meta = ParquetFile::open(
            file,
            OpenOptions::new().with_page_index(PageIndexPolicy::Optional),
        )
        .unwrap();
        let opts = ScanOptions::new()
            .with_float_comparison(mode)
            .with_pruning(PruningOptions::ALL)
            .with_filter(ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("v".into()),
                pred,
            )));
        let mut scan = meta.scan(opts).unwrap();
        let mut ids = Vec::new();
        let mut skips = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    let col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                    ids.extend(col.values().iter().copied());
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => {
                    skips.push((row_group, reason));
                }
                ScanPoll::NeedIo => {
                    let mut reqs = Vec::new();
                    scan.drain_requests(&mut reqs);
                    for req in reqs {
                        let start = usize::try_from(req.range.start).unwrap();
                        let end = usize::try_from(req.range.end).unwrap();
                        scan.complete(req.id, file.slice(start..end)).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        (ids, scan.metrics(), skips)
    };
    let count_skip = |skips: &[(usize, SkipReason)], target: SkipReason| {
        skips.iter().filter(|&&(_, r)| r == target).count()
    };

    // 1. WHERE v <= 1e308 across [42.0, +qNaN], [42.0, -qNaN], [-0.0, 20.0], [1000.0, 2000.0]:
    //    +qNaN (id=1) MUST NOT leak under ANY mode, with OR without nan_counts!
    let le_1e308 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Float64(1e308), true)),
    };
    for file in [
        &file_with_nan_counts,
        &file_without_nan_counts,
        &file_ieee_without_nan_counts,
    ] {
        assert_eq!(
            run(file, FloatComparison::Ieee, le_1e308.clone()).0,
            vec![0, 2, 4, 5, 6, 7]
        );
        assert_eq!(
            run(file, FloatComparison::TotalOrder, le_1e308.clone()).0,
            vec![0, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            run(file, FloatComparison::NanGreatest, le_1e308.clone()).0,
            vec![0, 2, 4, 5, 6, 7]
        );
    }

    // 2. WHERE v <= 50.0: RG 3 ([1000.0, 2000.0]):
    let le_50 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Float64(50.0), true)),
    };
    let (ids_a_to, _, skips_a_to) = run(
        &file_with_nan_counts,
        FloatComparison::TotalOrder,
        le_50.clone(),
    );
    assert_eq!(ids_a_to, vec![0, 2, 3, 4, 5]);
    assert_eq!(count_skip(&skips_a_to, SkipReason::StatsPruned), 1);

    for file in [&file_without_nan_counts, &file_ieee_without_nan_counts] {
        let (ids_to, _, skips_to) = run(file, FloatComparison::TotalOrder, le_50.clone());
        assert_eq!(ids_to, vec![0, 2, 3, 4, 5]);
        assert_eq!(count_skip(&skips_to, SkipReason::StatsPruned), 0);
    }

    let (ids_b_ng, _, skips_b_ng) = run(
        &file_without_nan_counts,
        FloatComparison::NanGreatest,
        le_50,
    );
    assert_eq!(ids_b_ng, vec![0, 2, 4, 5]);
    assert_eq!(count_skip(&skips_b_ng, SkipReason::StatsPruned), 1);

    // 3. Bounded 2-sided Range [10.0, 50.0] stats-prunes RG 3 in ALL 3 modes WITHOUT nan_counts.
    let between = ValuePredicate::Range {
        lower: Some((ScalarValue::Float64(10.0), true)),
        upper: Some((ScalarValue::Float64(50.0), true)),
    };
    for mode in [
        FloatComparison::Ieee,
        FloatComparison::TotalOrder,
        FloatComparison::NanGreatest,
    ] {
        let (ids, _, skips) = run(&file_without_nan_counts, mode, between.clone());
        assert_eq!(ids, vec![0, 2, 5]);
        assert_eq!(
            count_skip(&skips, SkipReason::StatsPruned),
            1,
            "bounded range stats prune in {mode:?}"
        );
    }

    // 4. Bloom filter pruning:
    for mode in [
        FloatComparison::Ieee,
        FloatComparison::TotalOrder,
        FloatComparison::NanGreatest,
    ] {
        let (ids, _, skips) = run(
            &file_without_nan_counts,
            mode,
            ValuePredicate::Eq(ScalarValue::Float64(1500.0)),
        );
        assert!(ids.is_empty());
        assert_eq!(count_skip(&skips, SkipReason::StatsPruned), 3);
        assert_eq!(
            count_skip(&skips, SkipReason::BloomPruned),
            1,
            "Bloom prune in {mode:?}"
        );
    }

    let (ids_ng_nan, _, skips_ng_nan) = run(
        &file_with_nan_counts,
        FloatComparison::NanGreatest,
        ValuePredicate::Eq(ScalarValue::Float64(f64::NAN)),
    );
    assert_eq!(ids_ng_nan, vec![1, 3]);
    assert_eq!(count_skip(&skips_ng_nan, SkipReason::StatsPruned), 2);
    assert_eq!(count_skip(&skips_ng_nan, SkipReason::BloomPruned), 0);

    // 5. Multi-page ColumnIndex nan_counts pruning:
    let mut mp_ids = Vec::with_capacity(400);
    let mut mp_vals = Vec::with_capacity(400);
    for i in 0..400i32 {
        mp_ids.push(i);
        mp_vals.push(if i == 399 { neg_qnan } else { 1000.0 });
    }
    let mp_batch = make_batch(&mp_ids, &mp_vals);
    let mp_file = {
        let col = ColumnOptions::new()
            .with_dictionary(false)
            .with_encoding(WriteEncoding::PLAIN)
            .with_statistics(StatisticsLevel::Page)
            .with_data_page_bytes(1024);
        let opts = WriteOptions::new()
            .with_column("v", col)
            .with_max_row_group_rows(Some(1000));
        let mut buf = Vec::new();
        let mut writer =
            ArrowPar1Writer::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
        writer.write(&mp_batch).unwrap();
        writer.finish().unwrap();
        Bytes::from(buf)
    };
    let (mp_to_ids, mp_to_metrics, _) = run(
        &mp_file,
        FloatComparison::TotalOrder,
        ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(50.0), true)),
        },
    );
    assert_eq!(mp_to_ids, vec![399]);
    assert!(
        mp_to_metrics.pages_skipped >= 1,
        "NaN-free page must be pruned by ColumnIndex::nan_counts under TotalOrder"
    );

    // 6. DynamicPredicateSource snapshot under TotalOrder and NanGreatest.
    let dyn_src =
        MutableDynamicFilter::new(Some(ValuePredicate::Eq(ScalarValue::Float64(pos_qnan))));
    for (mode, expected) in [
        (FloatComparison::TotalOrder, vec![1]),
        (FloatComparison::NanGreatest, vec![1, 3]),
    ] {
        let opts = ScanOptions::new()
            .with_float_comparison(mode)
            .with_filter(ScanFilter::dynamic(
                ColumnSelector::Name("v".into()),
                Arc::clone(&dyn_src) as Arc<dyn DynamicPredicateSource>,
            ));
        let reader = ParquetReader::open_with(file_with_nan_counts.clone(), opts).unwrap();
        let mut got = Vec::new();
        for b in reader {
            let b = b.unwrap();
            let col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            got.extend(col.values().iter().copied());
        }
        assert_eq!(got, expected, "DynamicPredicateSource mismatch in {mode:?}");
    }
}

#[cfg(feature = "snap")]
#[test]
fn dynamic_filter_dict_page_offload_and_generation_invalidation() {
    use par1_arrow::writer::{
        Compression as WCompression, DataPageVersion, StatisticsLevel as WStats,
        WriteOptions as WOpts,
    };

    // 1. Dictionary-page zero-match whole-page skip MUST be active for
    //    ScanFilter::Dynamic (corrupted SNAPPY data pages with CRC verification
    //    would fail with ChecksumMismatch if dictionary offload were disabled).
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
    let (corrupt, num_data_pages) = corrupt_column_data_pages(&clean, 0, |_, _| true);
    assert!(
        num_data_pages >= 4,
        "expected multiple RLE_DICTIONARY data pages, got {num_data_pages}"
    );

    let dyn_absent = MutableDynamicFilter::new(Some(ValuePredicate::Eq(sv_str("never-present"))));
    let dyn_filter = ScanFilter::dynamic(
        ColumnSelector::Name("cat".into()),
        Arc::clone(&dyn_absent) as Arc<dyn DynamicPredicateSource>,
    );

    for columns in [Columns::names(["payload"]), Columns::All] {
        let meta = ParquetFile::open(&corrupt, OpenOptions::default()).unwrap();
        let dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(columns.clone())
                    .with_batch_size(200)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_verify_checksums(true)
                    .with_filter(dyn_filter.clone()),
            )
            .unwrap();
        let (batches, _, metrics) = run_poll_batch(dec, &corrupt);
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 0, "columns {columns:?}");
        assert!(
            metrics.pages_skipped >= num_data_pages as u64,
            "columns {columns:?}: dynamic filter must skip dictionary data pages: {metrics:?}"
        );
        assert!(
            metrics.pages_decompressed <= 1,
            "columns {columns:?}: skipped data pages must not decompress: {metrics:?}"
        );
    }

    // 2. Data Page V2 optional column with zero nulls still skips value
    //    decompression under ScanFilter::Dynamic with null_allowed = true while
    //    reading V2 definition levels (and enforcing page CRC when enabled).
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
    let v2_dyn =
        MutableDynamicFilter::with_null_allowed(Some(ValuePredicate::Eq(sv_str("absent"))), true);
    let v2_dyn_filter = ScanFilter::dynamic(
        ColumnSelector::Name("cat".into()),
        Arc::clone(&v2_dyn) as Arc<dyn DynamicPredicateSource>,
    );

    // Clean V2 file with checksums enabled: 0 rows, only dictionary page decompressed.
    let v2_clean_meta = ParquetFile::open(&v2_clean, OpenOptions::default()).unwrap();
    let v2_clean_dec = v2_clean_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(200)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_filter(v2_dyn_filter.clone()),
        )
        .unwrap();
    let (v2_clean_batches, _, v2_clean_metrics) = run_poll_batch(v2_clean_dec, &v2_clean);
    assert_eq!(
        v2_clean_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        0
    );
    assert!(v2_clean_metrics.pages_decompressed <= 1);

    // Corrupt Snappy value payloads with verify_checksums=false still return 0
    // rows without decompressing any data page's value payload.
    let v2_corrupt_meta = ParquetFile::open(&v2_corrupt, OpenOptions::default()).unwrap();
    let v2_corrupt_dec = v2_corrupt_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(200)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(false)
                .with_filter(v2_dyn_filter.clone()),
        )
        .unwrap();
    let (v2_batches, _, v2_metrics) = run_poll_batch(v2_corrupt_dec, &v2_corrupt);
    assert_eq!(
        v2_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        0
    );
    assert!(v2_metrics.pages_decompressed <= 1);

    // With verify_checksums=true, reading V2 definition levels enforces page CRC.
    let v2_crc_err = v2_corrupt_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(200)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_verify_checksums(true)
                .with_filter(v2_dyn_filter),
        )
        .map(|r| r.into_reader(v2_corrupt))
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap_err();
    assert!(
        matches!(
            v2_crc_err.kind(),
            par1_arrow::reader::ParquetErrorKind::ChecksumMismatch { .. }
        ),
        "expected ChecksumMismatch when verify_checksums=true on corrupt V2 page, got {v2_crc_err:?}"
    );

    // 3. Generation bump mid-RG invalidates cached dictionary mask across
    //    predicate narrowing AND null_allowed tightening (true -> false).
    //    Rows 0..64: 32 NULL + 32 "category-00" (exact 64-row batch under gen 0).
    //    Rows 64..512: 4-way cycle (NULL, "category-00", "category-01", "category-02"),
    //    so rows 64..192 yield an exact 64-row batch under gen 1 (32 NULL + 32 "category-01")
    //    and rows 192..512 yield 80 non-null "category-01" rows under gen 2.
    let mid_n = 512usize;
    let mid_cats: StringArray = (0..mid_n)
        .map(|i| {
            if i < 64 {
                if i % 2 == 0 {
                    None
                } else {
                    Some("category-00")
                }
            } else {
                match i % 4 {
                    0 => None,
                    1 => Some("category-00"),
                    2 => Some("category-01"),
                    _ => Some("category-02"),
                }
            }
        })
        .collect();
    let mid_payload: Int32Array = (0..mid_n as i32).collect();
    let mid_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(mid_cats), Arc::new(mid_payload)],
    )
    .unwrap();
    let mid_props = WOpts::new()
        .with_compression(WCompression::SNAPPY)
        .with_dictionary(true)
        .with_data_page_rows(64)
        .with_statistics(WStats::None)
        .with_max_row_group_rows(Some(mid_n));
    let mid_bytes = write_par1_rgs_with_props(&[mid_batch], mid_props);
    let mid_meta = ParquetFile::open(&mid_bytes, OpenOptions::default()).unwrap();

    let dyn_mid = MutableDynamicFilter::with_null_allowed(
        Some(ValuePredicate::In(Arc::from([
            sv_str("category-00"),
            sv_str("category-01"),
        ]))),
        true,
    );
    let mut dec = mid_meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::All)
                .with_batch_size(64)
                .with_window_bytes(64 * 1024)
                .with_fetch_policy(FetchPolicy::Eager)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(ScanFilter::dynamic(
                    ColumnSelector::Name("cat".into()),
                    Arc::clone(&dyn_mid) as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    let next_batch = |dec: &mut ParquetScan| loop {
        match dec.poll_batch().unwrap() {
            ScanPoll::Ready(b) => return Some(b),
            ScanPoll::NeedIo => answer_io(dec, &mid_bytes),
            ScanPoll::Finished => return None,
            other @ ScanPoll::RowGroupSkipped { .. } => panic!("unexpected {other:?}"),
        }
    };
    let b0 = next_batch(&mut dec).unwrap();
    let c0 = b0.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(c0.len(), 64);
    assert_eq!(c0.null_count(), 32, "gen 0 must preserve NULLs");
    assert!(
        (0..c0.len())
            .all(|i| { c0.is_null(i) || matches!(c0.value(i), "category-00" | "category-01") })
    );

    // Tighten predicate keeping null_allowed = true (gen 0 -> 1).
    dyn_mid.set_with_null_allowed(Some(ValuePredicate::Eq(sv_str("category-01"))), true);
    let b1 = next_batch(&mut dec).unwrap();
    let c1 = b1.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(c1.len(), 64);
    assert_eq!(c1.null_count(), 32, "gen 1 must still preserve NULLs");
    assert!((0..c1.len()).all(|i| c1.is_null(i) || c1.value(i) == "category-01"));

    // Tighten null_allowed true -> false with the SAME predicate (gen 1 -> 2):
    // cached dictionary mask MUST invalidate so NULLs stop passing.
    dyn_mid.set_with_null_allowed(Some(ValuePredicate::Eq(sv_str("category-01"))), false);
    let mut rem_non_null = 0usize;
    while let Some(batch) = next_batch(&mut dec) {
        let c = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(c.null_count(), 0, "gen 2 must reject NULLs");
        assert!((0..c.len()).all(|i| c.value(i) == "category-01"));
        rem_non_null += c.len();
    }
    assert_eq!(rem_non_null, 80);
}

#[test]
fn dynamic_filter_null_allowed_topk_nulls_first_end_to_end() {
    use par1_arrow::writer::{
        BloomFilterOptions, BloomFilterPosition, ColumnOptions, StatisticsLevel as WStats,
        WriteOptions as WOpts,
    };

    // Build 4 row groups exercising all pruning tiers + dict & PLAIN decode:
    //   RG 0: all-null `k` and `cat`
    //   RG 1: mixed nulls + out-of-range values (`k` in 50..100, `cat` = "z-..")
    //   RG 2: zero nulls + out-of-range values (`k` in 50..100, `cat` = "z-..")
    //   RG 3: mixed nulls + in-range & out-of-range values (`k` in 0..20)
    let schema = schema_of(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("cat", DataType::Utf8, true),
        Field::new("payload", DataType::Int32, false),
    ]);
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![None; 64])),
            Arc::new(StringArray::from(vec![None::<&str>; 64])),
            Arc::new(Int32Array::from_iter_values(0..64)),
        ],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter(
                (0..64).map(|i| if i % 8 == 0 { None } else { Some(50 + i) }),
            )),
            Arc::new(StringArray::from_iter((0..64).map(|i| {
                if i % 8 == 0 {
                    None
                } else {
                    Some(format!("z-{:02}", i % 4))
                }
            }))),
            Arc::new(Int32Array::from_iter_values(100..164)),
        ],
    )
    .unwrap();
    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(50..114)),
            Arc::new(StringArray::from_iter_values(
                (0..64).map(|i| format!("z-{:02}", i % 4)),
            )),
            Arc::new(Int32Array::from_iter_values(200..264)),
        ],
    )
    .unwrap();
    let rg3 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter(
                (0..64).map(|i| if i % 9 == 0 { None } else { Some(i % 20) }),
            )),
            Arc::new(StringArray::from_iter((0..64).map(|i| {
                if i % 9 == 0 {
                    None
                } else if i % 4 == 0 {
                    Some("a-00".to_owned())
                } else {
                    Some(format!("m-{:02}", i % 4))
                }
            }))),
            Arc::new(Int32Array::from_iter_values(300..364)),
        ],
    )
    .unwrap();

    let props = WOpts::new()
        .with_statistics(WStats::Page)
        .with_data_page_rows(16)
        .with_max_row_group_rows(Some(64))
        .with_bloom_filter_position(BloomFilterPosition::End)
        .with_column(
            "k",
            ColumnOptions::new()
                .with_dictionary(false)
                .with_bloom_filter(Some(BloomFilterOptions::new().with_ndv(128))),
        )
        .with_column(
            "cat",
            ColumnOptions::new()
                .with_dictionary(true)
                .with_bloom_filter(Some(BloomFilterOptions::new().with_ndv(32))),
        );
    let bytes = write_par1_rgs_with_props(&[rg0, rg1, rg2, rg3], props);
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Case A: TopK `k ASC NULLS FIRST` (`k < 5 OR k IS NULL`) vs `k < 5`.
    for (null_allowed, expected_pruned_rgs) in [(true, vec![2usize]), (false, vec![0, 1, 2])] {
        let dyn_k = MutableDynamicFilter::with_null_allowed(
            Some(ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(5), false)),
            }),
            null_allowed,
        );
        let filter = ScanFilter::dynamic(
            ColumnSelector::Name("k".into()),
            Arc::clone(&dyn_k) as Arc<dyn DynamicPredicateSource>,
        );
        for columns in [Columns::All, Columns::names(["payload"])] {
            let query = ReferenceQuery {
                columns: columns.clone(),
                filters: vec![filter.clone()],
                ..Default::default()
            };
            assert_matches_reference(
                &bytes,
                &meta,
                &query,
                &[16, 64],
                &format!("topk_int_nulls_{null_allowed}_{columns:?}"),
            );
        }

        // Verify exact row-group pruning behavior under PruningOptions::ALL.
        let dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::All)
                    .with_pruning(PruningOptions::ALL)
                    .with_filter(filter),
            )
            .unwrap();
        let (_, skipped, _) = run_poll_batch(dec, &bytes);
        let pruned_rgs: Vec<usize> = skipped
            .into_iter()
            .filter(|(_, r)| *r == SkipReason::DynamicFilterPruned)
            .map(|(rg, _)| rg)
            .collect();
        assert_eq!(
            pruned_rgs, expected_pruned_rgs,
            "unexpected DynamicFilterPruned RGs for null_allowed={null_allowed}"
        );
    }

    // Case B: Dictionary-encoded `cat` with `Eq("a-00")` + `null_allowed = true`
    // vs `false` across full pruning and decode-only (with and without dict offload).
    for null_allowed in [true, false] {
        let dyn_cat = MutableDynamicFilter::with_null_allowed(
            Some(ValuePredicate::Eq(sv_str("a-00"))),
            null_allowed,
        );
        let filter = ScanFilter::dynamic(
            ColumnSelector::Name("cat".into()),
            Arc::clone(&dyn_cat) as Arc<dyn DynamicPredicateSource>,
        );
        let query = ReferenceQuery {
            columns: Columns::All,
            filters: vec![filter.clone()],
            ..Default::default()
        };
        assert_matches_reference(
            &bytes,
            &meta,
            &query,
            &[16, 64],
            &format!("topk_dict_cat_nulls_{null_allowed}"),
        );
    }
}

#[test]
fn adaptive_feedback_cross_file_handoff_preserves_order_and_resets_bumped_dynamic() {
    use par1_arrow::writer::{StatisticsLevel as WStats, WriteOptions as WOpts};

    // File with:
    //   - `i` (Int32 PLAIN, smaller): filter drops 0% of rows
    //   - `s` (Utf8 PLAIN, larger): filter drops 95% of rows
    //   - `d` (Int32 PLAIN, dynamic): gen 0 drops 0%, gen 1 drops 100%
    //   - `payload` (Int32)
    let n = 256usize;
    let schema = schema_of(vec![
        Field::new("i", DataType::Int32, false),
        Field::new("s", DataType::Utf8, false),
        Field::new("d", DataType::Int32, false),
        Field::new("payload", DataType::Int32, false),
    ]);
    let i_col: Int32Array = (0..n as i32).collect();
    let s_col: StringArray = (0..n)
        .map(|row| {
            Some(if row % 20 == 0 {
                "hit"
            } else {
                "miss-long-value"
            })
        })
        .collect();
    let d_col: Int32Array = (0..n as i32).collect();
    let payload: Int32Array = (0..n as i32).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(i_col),
            Arc::new(s_col),
            Arc::new(d_col),
            Arc::new(payload),
        ],
    )
    .unwrap();
    let bytes = write_par1_rgs_with_props(
        &[batch],
        WOpts::new()
            .with_dictionary(false)
            .with_statistics(WStats::None)
            .with_max_row_group_rows(Some(n)),
    );
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let run_scan = |opts: ScanOptions| {
        let mut scan = meta.scan(opts).unwrap();
        let mut rows = 0usize;
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => rows += b.num_rows(),
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => answer_io(&mut scan, &bytes),
                ScanPoll::Finished => break,
            }
        }
        (rows, scan.adaptive_feedback().clone())
    };

    // 1. Cross-file handoff preserves learned filter order on File 2 RG 0 window 0.
    //    Use two Column filters on `i` (smaller -> cold first) and `s` (larger ->
    //    cold second) so execution order and input row counts are observable.
    struct RecordingHook {
        tag: &'static str,
        trace: Arc<Mutex<Vec<&'static str>>>,
        rows_seen: Arc<AtomicU64>,
        predicate: fn(&dyn Array) -> BooleanArray,
    }
    impl ColumnFilter for RecordingHook {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.trace.lock().unwrap().push(self.tag);
            self.rows_seen
                .fetch_add(values.len() as u64, Ordering::SeqCst);
            Ok((self.predicate)(values))
        }
    }
    let make_hook_opts =
        |trace: Arc<Mutex<Vec<&'static str>>>, i_seen: Arc<AtomicU64>, s_seen: Arc<AtomicU64>| {
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(n)
                .with_window_bytes(1024 * 1024)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter_order(FilterOrder::Adaptive)
                .with_filter(ScanFilter::Column {
                    column: ColumnSelector::Name("i".into()),
                    filter: Arc::new(RecordingHook {
                        tag: "i",
                        trace: Arc::clone(&trace),
                        rows_seen: i_seen,
                        predicate: |arr| BooleanArray::from(vec![true; arr.len()]),
                    }),
                })
                .with_filter(ScanFilter::Column {
                    column: ColumnSelector::Name("s".into()),
                    filter: Arc::new(RecordingHook {
                        tag: "s",
                        trace,
                        rows_seen: s_seen,
                        predicate: |arr| {
                            let s = arr.as_any().downcast_ref::<StringArray>().unwrap();
                            (0..s.len())
                                .map(|idx| Some(s.value(idx) == "hit"))
                                .collect()
                        },
                    }),
                })
        };

    // Cold File 1: smaller `i` runs BEFORE larger `s`.
    let t1 = Arc::new(Mutex::new(Vec::new()));
    let i_seen1 = Arc::new(AtomicU64::new(0));
    let s_seen1 = Arc::new(AtomicU64::new(0));
    let (rows1, fb1) = run_scan(make_hook_opts(
        Arc::clone(&t1),
        Arc::clone(&i_seen1),
        Arc::clone(&s_seen1),
    ));
    assert_eq!(rows1, 13);
    assert_eq!(*t1.lock().unwrap(), vec!["i", "s"]);
    assert_eq!(i_seen1.load(Ordering::SeqCst), n as u64);
    assert_eq!(s_seen1.load(Ordering::SeqCst), n as u64);
    assert_eq!(fb1.filter_count(), 2);

    // Warm File 2 via Arrow ScanOptions::with_adaptive_feedback: selective `s`
    // runs FIRST on window 0, so `i` sees only the 13 surviving rows!
    let t2 = Arc::new(Mutex::new(Vec::new()));
    let i_seen2 = Arc::new(AtomicU64::new(0));
    let s_seen2 = Arc::new(AtomicU64::new(0));
    let (rows2, _) = run_scan(
        make_hook_opts(Arc::clone(&t2), Arc::clone(&i_seen2), Arc::clone(&s_seen2))
            .with_adaptive_feedback(fb1),
    );
    assert_eq!(rows2, 13);
    assert_eq!(*t2.lock().unwrap(), vec!["s", "i"]);
    assert_eq!(s_seen2.load(Ordering::SeqCst), n as u64);
    assert_eq!(
        i_seen2.load(Ordering::SeqCst),
        13,
        "learned order from file 1 must run selective filter first on file 2 window 0"
    );

    // Also verify ParquetReader::adaptive_feedback captures feedback cleanly
    // for structured predicates.
    let f0_int_noop = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("i".into()),
        ValuePredicate::Range {
            lower: Some((ScalarValue::Int32(0), true)),
            upper: None,
        },
    ));
    let f1_str_selective = ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("s".into()),
        ValuePredicate::Eq(sv_str("hit")),
    ));
    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(f0_int_noop)
                .with_filter(f1_str_selective),
        )
        .unwrap()
        .into_reader(bytes.clone());
    let reader_rows: usize = reader.by_ref().map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(reader_rows, 13);
    let reader_fb = reader.adaptive_feedback().clone();
    assert_eq!(reader_fb.filter_count(), 2);
    assert_eq!(reader_fb.row_group_hit_rate(), Some(1.0));

    // 2. Dynamic filter generation bump between File 1 and File 2 resets ONLY
    //    the bumped dynamic filter while preserving sibling filter feedback and
    //    file-level ratios.
    let hook_calls = Arc::new(AtomicU64::new(0));
    struct CountingHook(Arc<AtomicU64>);
    impl ColumnFilter for CountingHook {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let ints = values.as_any().downcast_ref::<Int32Array>().unwrap();
            Ok((0..ints.len())
                .map(|idx| Some(ints.value(idx) >= 128))
                .collect())
        }
    }

    let dyn_src = MutableDynamicFilter::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int32(0), true)),
        upper: None,
    }));
    let dyn_opts = ScanOptions::new()
        .with_columns(Columns::names(["payload"]))
        .with_batch_size(n)
        .with_window_bytes(1024 * 1024)
        .with_pruning(PruningOptions::DECODE_ONLY)
        .with_filter_order(FilterOrder::Adaptive)
        .with_filter(ScanFilter::Column {
            column: ColumnSelector::Name("i".into()),
            filter: Arc::new(CountingHook(Arc::clone(&hook_calls))),
        })
        .with_filter(ScanFilter::dynamic(
            ColumnSelector::Name("d".into()),
            Arc::clone(&dyn_src) as Arc<dyn DynamicPredicateSource>,
        ));

    // File 1: hook (filter 0) drops 50% -> Bucket 0; dynamic (filter 1) drops
    // 0% -> pushed to Bucket 2 behind hook.
    let (d_rows1, dyn_fb) = run_scan(dyn_opts.clone());
    assert_eq!(d_rows1, 128);
    assert_eq!(dyn_fb.row_group_hit_rate(), Some(1.0));
    let expected_surv = dyn_fb.survival_ratio();
    assert!(expected_surv.is_some());

    // Bump dynamic filter generation 0 -> 1 (now drops 100% of rows) before
    // constructing File 2. Verify survival_ratio and row_group_hit_rate
    // survive construction intact, and hook's prior stats are NOT wiped by
    // dynamic's bump!
    dyn_src.set(Some(ValuePredicate::Eq(ScalarValue::Int32(9999))));
    let dec_after_bump = meta.scan(dyn_opts.with_adaptive_feedback(dyn_fb)).unwrap();
    assert_eq!(
        dec_after_bump.adaptive_feedback().row_group_hit_rate(),
        Some(1.0)
    );
    assert_eq!(
        dec_after_bump.adaptive_feedback().survival_ratio(),
        expected_surv
    );
    // Sibling filter 0 (hook) still retains feedback, so filter_count remains 2.
    assert_eq!(dec_after_bump.adaptive_feedback().filter_count(), 2);

    // Repeat with hook dropping 0% on File 1 (Bucket 2) and dynamic dropping 0%
    // on File 1 (Bucket 2), then bump dynamic -> dynamic resets to Bucket 1 and
    // runs BEFORE hook on File 2 window 0, short-circuiting hook to 0 calls!
    let hook0_calls = Arc::new(AtomicU64::new(0));
    struct PassAllHook(Arc<AtomicU64>);
    impl ColumnFilter for PassAllHook {
        fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(BooleanArray::from(vec![true; values.len()]))
        }
    }
    let dyn_src2 = MutableDynamicFilter::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int32(0), true)),
        upper: None,
    }));
    let dyn_opts2 = ScanOptions::new()
        .with_columns(Columns::names(["payload"]))
        .with_batch_size(n)
        .with_window_bytes(1024 * 1024)
        .with_pruning(PruningOptions::DECODE_ONLY)
        .with_filter_order(FilterOrder::Adaptive)
        .with_filter(ScanFilter::Column {
            column: ColumnSelector::Name("i".into()),
            filter: Arc::new(PassAllHook(Arc::clone(&hook0_calls))),
        })
        .with_filter(ScanFilter::dynamic(
            ColumnSelector::Name("d".into()),
            Arc::clone(&dyn_src2) as Arc<dyn DynamicPredicateSource>,
        ));
    let (p_rows1, dyn_fb2) = run_scan(dyn_opts2.clone());
    assert_eq!(p_rows1, n);
    hook0_calls.store(0, Ordering::SeqCst);

    dyn_src2.set(Some(ValuePredicate::Eq(ScalarValue::Int32(9999))));
    let (p_rows2, _) = run_scan(dyn_opts2.with_adaptive_feedback(dyn_fb2));
    assert_eq!(p_rows2, 0);
    assert_eq!(
        hook0_calls.load(Ordering::SeqCst),
        0,
        "bumped dynamic filter must reset to Bucket 1 ahead of Bucket 2 hook on file 2"
    );
}
