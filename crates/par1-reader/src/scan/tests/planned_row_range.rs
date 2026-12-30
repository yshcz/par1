//! `ParquetScan::planned_row_range` soundness, laziness, and lifecycle tests.

use super::*;

#[test]
fn planned_row_range_and_virtual_filter_overflow_edge_cases() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};

    use super::{ScanOptions, ScanPoll};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::filter::{col, row_group_index, row_number};
    use crate::settings::{Columns, FooterMode, OpenOptions, PageIndexPolicy, Rows, SchemaOptions};

    // Synthetic metadata helper for overflow, i64::MAX boundary, and corrupt-RG tests.
    let make_synthetic = |rg_row_counts: &[i64]| {
        let c0 = PrimitiveType::builder("a", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let root = GroupType::builder("root")
            .with_fields(vec![c0])
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let total = rg_row_counts
            .iter()
            .fold(0_i64, |acc, &n| acc.saturating_add(n));
        let props = FileProperties::new(2, total, None, None, None);
        let rgs: Vec<_> = rg_row_counts
            .iter()
            .map(|&n| {
                RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n)
            })
            .collect();
        let footer = ParquetFooter::from_decoded(
            Arc::new(DecodedFooter::new(props, schema, rgs.into())),
            100,
        );
        ParquetFile::from_footer(footer, SchemaOptions::default()).unwrap()
    };

    // 1. Upfront i64::MAX overflow checks for virtual filters.
    let overflow_file = make_synthetic(&[i64::MAX - 5, 10]);
    let err = overflow_file
        .scan(ScanOptions::new().with_filter(row_number().eq(0_i64)))
        .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::General(_)));
    let ok_rg0 = overflow_file
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_group(0))
                .with_filter(row_number().eq(0_i64)),
        )
        .unwrap();
    assert_eq!(ok_rg0.planned_row_range().unwrap(), Some(0..1));
    let ok_rg_idx = overflow_file
        .scan(ScanOptions::new().with_filter(row_group_index().eq(0_i64)))
        .unwrap();
    assert_eq!(
        ok_rg_idx.planned_row_range().unwrap(),
        Some(0..(i64::MAX - 5) as u64)
    );

    // 2. Last row index == i64::MAX has representable exclusive u64 end `(i64::MAX as u64) + 1`.
    let max_i64_file = make_synthetic(&[1, i64::MAX]);
    let max_scan = max_i64_file.scan(ScanOptions::new()).unwrap();
    assert_eq!(
        max_scan.planned_row_range().unwrap(),
        Some(0..(i64::MAX as u64) + 1)
    );

    // 3. Corrupt negative trailing RG: planned_row_range succeeds when unplanned, errs when planned.
    let corrupt_trailing = make_synthetic(&[10, -5]);
    let ok_prefix = corrupt_trailing
        .scan(ScanOptions::new().with_rows(Rows::row_group(0)))
        .unwrap();
    assert_eq!(ok_prefix.planned_row_range().unwrap(), Some(0..10));
    let err_all = corrupt_trailing.scan(ScanOptions::new()).unwrap();
    assert!(matches!(
        err_all.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    // 4. Empty file -> Ok(None).
    let empty_file = make_synthetic(&[]);
    assert_eq!(
        empty_file
            .scan(ScanOptions::new())
            .unwrap()
            .planned_row_range()
            .unwrap(),
        None
    );

    // 5. Real 3-RG file (10 rows per RG) for reordered RGs, physical stats,
    //    FooterMode::Lazy, LoadingStatic `limit_taken`, and failed-scan checks.
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_max_row_group_rows(Some(10))
            .with_statistics(StatisticsLevel::Chunk),
    )
    .unwrap();
    for rg in 0..3_i64 {
        let base = rg * 100;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(base..base + 10))],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let open_lazy = || {
        ParquetFile::open(
            &file,
            OpenOptions::new()
                .with_footer_mode(FooterMode::Lazy)
                .with_page_index(PageIndexPolicy::Skip),
        )
        .unwrap()
    };

    // Rows::none() and with_limit(0) -> Ok(None) with 0 lazy chunk decodes.
    let pf = open_lazy();
    assert_eq!(
        pf.scan(ScanOptions::new().with_rows(Rows::none()))
            .unwrap()
            .planned_row_range()
            .unwrap(),
        None
    );
    assert_eq!(
        pf.scan(ScanOptions::new().with_limit(0))
            .unwrap()
            .planned_row_range()
            .unwrap(),
        None
    );
    assert_eq!(pf.footer().decoded_chunk_count(), Some(0));

    // Reordered and duplicate row groups: [2, 0, 2] -> bounding envelope 0..30.
    assert_eq!(
        pf.scan(ScanOptions::new().with_rows(Rows::row_groups([2, 0, 2])))
            .unwrap()
            .planned_row_range()
            .unwrap(),
        Some(0..30)
    );
    // Non-contiguous surviving RGs (RG 0 and RG 2 survive; RG 1 pruned): 0..30.
    assert_eq!(
        pf.scan(ScanOptions::new().with_filter(row_group_index().ne(1_i64)))
            .unwrap()
            .planned_row_range()
            .unwrap(),
        Some(0..30)
    );
    assert_eq!(pf.footer().decoded_chunk_count(), Some(0));

    // Physical stats pruning via planned_row_range narrows to RG 2 (rows 20..30).
    let pf_phys = open_lazy();
    assert_eq!(
        pf_phys
            .scan(ScanOptions::new().with_filter(col("k").ge(200_i64)))
            .unwrap()
            .planned_row_range()
            .unwrap(),
        Some(20..30)
    );
    // Virtual + physical: virtual prunes RG 0 and RG 1 first so only RG 2 decodes a chunk!
    let pf_vp = open_lazy();
    assert_eq!(
        pf_vp
            .scan(
                ScanOptions::new()
                    .with_filter(row_group_index().eq(2_i64))
                    .with_filter(col("k").ge(200_i64)),
            )
            .unwrap()
            .planned_row_range()
            .unwrap(),
        Some(20..30)
    );
    assert_eq!(pf_vp.footer().decoded_chunk_count(), Some(1));

    // FetchPhase::LoadingStatic budget reservation:
    // with_limit(5) reserves all 5 rows on RG 0 (`limit_taken = 5`, `budget.limit = Some(0)`)
    // while `plan_popped == false` and the scan awaits chunk I/O.
    // `planned_row_range()` must return `Some(0..5)` (not `None`), and tightening to 2
    // updates it to `Some(0..2)`.
    let pf_loading = open_lazy();
    let mut scan = pf_loading
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_limit(5)
                .with_prefetch_bytes(0),
        )
        .unwrap();
    assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert_eq!(scan.planned_row_range().unwrap(), Some(0..5));
    scan.tighten_limit(2);
    assert_eq!(scan.planned_row_range().unwrap(), Some(0..2));

    // Failed scan returns Err(General).
    let mut reqs = Vec::new();
    scan.drain_requests(&mut reqs);
    assert!(!reqs.is_empty());
    scan.fail(
        reqs[0].id,
        std::io::Error::new(std::io::ErrorKind::BrokenPipe, "boom"),
    );
    assert!(matches!(
        scan.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    // 6. Lookahead bloom targets skip future RGs excluded by virtual filters with
    //    zero bloom requests and zero lazy column-chunk decodes for those RGs.
    let bloom_schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let mut bloom_out = Vec::new();
    let mut bloom_writer = ParquetWriter::try_new_with(
        &mut bloom_out,
        Arc::clone(&bloom_schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(8))
            .with_bloom_filter(Some(par1_arrow::writer::BloomFilterOptions::new())),
    )
    .unwrap();
    for _ in 0..3 {
        let batch = RecordBatch::try_new(
            Arc::clone(&bloom_schema),
            vec![Arc::new(Int64Array::from(vec![
                0, 10, 20, 40, 60, 80, 90, 100,
            ]))],
        )
        .unwrap();
        bloom_writer.write(&batch).unwrap();
        bloom_writer.flush_row_group().unwrap();
    }
    bloom_writer.finish().unwrap();
    let bloom_file = Bytes::from(bloom_out);
    let pf_bloom = ParquetFile::open(
        &bloom_file,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    // Case A: only RG 0 survives -> future RGs 1 & 2 decode 0 chunks and emit 0 bloom requests.
    let mut bloom_scan_rg0 = pf_bloom
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_filter(col("k").eq(51_i64))
                .with_filter(row_group_index().eq(0_i64))
                .with_io_hints(crate::io::IoHints::REMOTE),
        )
        .unwrap();
    assert!(matches!(
        bloom_scan_rg0.poll_batch().unwrap(),
        ScanPoll::NeedIo
    ));
    let mut bloom_reqs_rg0 = Vec::new();
    bloom_scan_rg0.drain_requests(&mut bloom_reqs_rg0);
    let requested_rgs_rg0: Vec<Option<u32>> = bloom_reqs_rg0.iter().map(|r| r.row_group).collect();
    assert_eq!(requested_rgs_rg0, vec![Some(0)]);
    assert_eq!(pf_bloom.footer().decoded_chunk_count(), Some(1));

    // Case B: RG 0 and RG 2 survive while RG 1 is excluded -> lookahead batches RG 0 & RG 2,
    // never requesting RG 1.
    let pf_bloom2 = ParquetFile::open(
        &bloom_file,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    let mut bloom_scan = pf_bloom2
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_filter(col("k").eq(51_i64))
                .with_filter(row_group_index().is_in([0_i64, 2_i64]))
                .with_io_hints(crate::io::IoHints::REMOTE),
        )
        .unwrap();
    assert!(matches!(bloom_scan.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut bloom_reqs = Vec::new();
    bloom_scan.drain_requests(&mut bloom_reqs);
    let requested_rgs: Vec<Option<u32>> = bloom_reqs.iter().map(|r| r.row_group).collect();
    assert!(
        requested_rgs.contains(&Some(0)) && requested_rgs.contains(&Some(2)),
        "surviving RG 0 and lookahead RG 2 should request bloom filters, got {requested_rgs:?}"
    );
    assert!(
        !requested_rgs.contains(&Some(1)),
        "virtually excluded RG 1 must never request bloom filter, got {requested_rgs:?}"
    );
}

#[test]
fn planned_row_range_ignores_unplanned_corrupt_rg_and_preserves_ondemand_ready_rows() {
    use std::sync::{Arc, Mutex};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::pred::{ScalarValue, ValuePredicate, col, row_group_index, row_number};

    use super::{ScanOptions, ScanPhase, ScanPoll};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::filter::{DynamicPredicateSource, ScanFilter};
    use crate::io::IoHints;
    use crate::settings::{
        Columns, FetchPolicy, OpenOptions, PageIndexPolicy, PruningOptions, Rows, SchemaOptions,
    };

    // Helper building an in-memory ParquetFile with arbitrary RG row counts (for
    // zero-I/O pruning and `planned_row_range` consistency checks).
    let synthetic_file = |rg_rows: &[i64]| -> ParquetFile {
        let id = PrimitiveType::builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![id.into()])
                .build()
                .unwrap(),
        ));
        let rgs: Vec<RowGroupMetadata> = rg_rows
            .iter()
            .map(|&n| {
                RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n)
            })
            .collect();
        let props = FileProperties::new(2, 0, None, None, None);
        let decoded = Arc::new(DecodedFooter::new(props, schema, rgs.into()));
        let footer = ParquetFooter::from_decoded(decoded, 1024);
        ParquetFile::from_footer(footer, SchemaOptions::default()).unwrap()
    };

    // 1. `[10, -1, 10]`, plan `[0, 2]`, filter `row_group_index() == 0` (no RowNumber):
    //    RG 2 is pruned by virtual filter, so unplanned corrupt RG 1 must NOT fail
    //    `planned_row_range()`.
    let pf = synthetic_file(&[10, -1, 10]);
    let scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::builder().row_group(0, ..).row_group(2, ..).build())
                .with_filter(row_group_index().eq(0_i64)),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), Some(0..10));

    // 2. `[10, -1, 0]`, plan `[0, 2]`, no filters: zero-row RG 2 does not survive, so
    //    `planned_row_range()` returns `Some(0..10)` consistently with `poll_batch()`.
    let pf_zero = synthetic_file(&[10, -1, 0]);
    let mut scan_zero = pf_zero
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::builder().row_group(0, ..).row_group(2, ..).build()),
        )
        .unwrap();
    assert_eq!(scan_zero.planned_row_range().unwrap(), Some(0..10));
    let mut rows_seen = 0;
    loop {
        match scan_zero.poll_batch().unwrap() {
            ScanPoll::Ready(b) => rows_seen += b.num_rows(),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
            ScanPoll::NeedIo => panic!("Columns::None requires no I/O"),
        }
    }
    assert_eq!(rows_seen, 10);

    // 3. `[10, -1, 10]`, plan `[2]`, statically-false physical-only filter: RG 2 is
    //    pruned before needing its file offset, so `planned_row_range()` returns `Ok(None)`.
    let scan_false = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::builder().row_group(2, ..).build())
                .with_filter(col("id").gt(10_i64))
                .with_filter(col("id").lt(5_i64)),
        )
        .unwrap();
    assert_eq!(scan_false.planned_row_range().unwrap(), None);

    // 4. Statically-false plan WITH `RowNumber` filter + corrupt preceding RG:
    //    `start filtered` and `unfiltered -> enable(true)` BOTH fail consistently.
    let err_start = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::builder().row_group(2, ..).build())
                .with_filter(row_number().gt(10_i64))
                .with_filter(row_number().lt(5_i64)),
        )
        .unwrap_err();
    assert!(matches!(err_start.kind(), ParquetErrorKind::General(_)));

    let mut scan_enable_false = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::builder().row_group_unfiltered(2, ..).build())
                .with_filter(row_number().gt(10_i64))
                .with_filter(row_number().lt(5_i64)),
        )
        .unwrap();
    assert!(scan_enable_false.set_row_group_filter_enabled(2, true));
    assert!(matches!(
        scan_enable_false.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));
    assert!(matches!(
        scan_enable_false.poll_batch().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    // 5. `ScanFilter::Batch` targeting `row_number()` + `unfiltered -> enable(true)` on
    //    corrupt preceding RG fails rather than falling back to offset 0.
    let batch_filter = ScanFilter::Batch {
        columns: Columns::from([row_number()]),
        filter: Arc::new(|batch: &par1_ir::IrBatch| {
            let mut bb = BitBuilder::new(batch.num_rows());
            bb.append_n(batch.num_rows(), true);
            Ok(bb.finish_bit_buf())
        }),
    };
    let mut scan_batch_corrupt = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::builder().row_group_unfiltered(2, ..).build())
                .with_filter(batch_filter),
        )
        .unwrap();
    assert!(scan_batch_corrupt.set_row_group_filter_enabled(2, true));
    assert!(matches!(
        scan_batch_corrupt.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));
    assert!(matches!(
        scan_batch_corrupt.poll_batch().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    // 6. `FetchPhase::OnDemand` with buffered `ready_rows() > 0` + `tighten_limit(0)` +
    //    `VirtualDynamic` tightened to exclude RG 0: `planned_row_range()` MUST remain a
    //    sound superset covering the buffered rows that `poll_batch()` will still emit.
    #[derive(Debug)]
    struct DynBox(Mutex<(u64, Option<ValuePredicate>)>);
    impl DynamicPredicateSource for DynBox {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            let g = self.0.lock().unwrap();
            crate::filter::PredicateSnapshot::new(g.0, g.1.clone())
        }
    }

    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from((0..256_i64).collect::<Vec<_>>()))],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        schema,
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(64)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let bytes = Bytes::from(out);
    let pf_real = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let dyn_rn = Arc::new(DynBox(Mutex::new((0, None))));
    let mut scan_od = pf_real
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_batch_size(128)
                .with_window_bytes(64 * 8) // 64 rows per filter window = 1 page per window
                .with_prefetch_bytes(0)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_io_hints(IoHints::REMOTE)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(col("id").ge(0_i64))
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();

    // Drive page 0 so window 0 decodes 64 rows into `ready_rows` (below the 128-row
    // batch size) and pauses on `NeedIo` for page 1 while `!plan_popped`.
    let mut reqs = Vec::new();
    let mut saw_ondemand_ready = false;
    loop {
        match scan_od.poll_batch().unwrap() {
            ScanPoll::NeedIo => {
                if let ScanPhase::Reading(active) = &scan_od.active
                    && !active.plan_popped
                    && active.decoder.ready_rows() > 0
                {
                    saw_ondemand_ready = true;
                    break;
                }
                scan_od.drain_requests(&mut reqs);
                assert!(!reqs.is_empty());
                for req in std::mem::take(&mut reqs) {
                    let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                    scan_od.complete(req.id, data).unwrap();
                }
            }
            ScanPoll::Ready(_) | ScanPoll::Finished => break,
            ScanPoll::RowGroupSkipped { .. } => {}
        }
    }
    assert!(
        saw_ondemand_ready,
        "expected OnDemand phase with buffered ready_rows before plan_popped"
    );

    // Tighten limit to 32 (below the 64 buffered rows, so `budget.limit` becomes `Some(0)`
    // while `ready_rows == 32 > 0`) AND tighten `dyn_rn` to exclude RG 0.
    scan_od.tighten_limit(32);
    {
        let mut g = dyn_rn.0.lock().unwrap();
        g.0 += 1;
        g.1 = Some(ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(1000), true)),
            upper: None,
        });
    }
    let range = scan_od.planned_row_range().unwrap();
    assert_eq!(
        range,
        Some(0..256),
        "planned_row_range must remain a sound superset while OnDemand has buffered ready_rows"
    );
    let mut emitted = 0;
    loop {
        match scan_od.poll_batch().unwrap() {
            ScanPoll::Ready(b) => emitted += b.num_rows(),
            ScanPoll::NeedIo => {
                scan_od.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                    scan_od.complete(req.id, data).unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(emitted, 32);
}

#[test]
fn planned_row_range_stays_sound_across_ondemand_window_lifecycle_and_dynamic_tightening() {
    use std::sync::{Arc, Mutex};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::pred::{ScalarValue, ValuePredicate, col, row_number};

    use super::{FetchPhase, ScanOptions, ScanPhase, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{DynamicPredicateSource, ScanFilter};
    use crate::io::IoHints;
    use crate::settings::{
        Columns, FetchPolicy, OpenOptions, PageIndexPolicy, PruningOptions, VirtualColumn,
    };

    #[derive(Debug)]
    struct DynBox(Mutex<(u64, Option<ValuePredicate>)>);
    impl DynamicPredicateSource for DynBox {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            let g = self.0.lock().unwrap();
            crate::filter::PredicateSnapshot::new(g.0, g.1.clone())
        }
    }

    // 2 row groups of 256 rows each, 64 rows per page, two columns (`k`, `v`) with page indexes.
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(64)
            .with_max_row_group_rows(Some(256))
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..2_i64 {
        let base = rg * 256;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from((base..base + 256).collect::<Vec<_>>())),
                Arc::new(Int64Array::from(
                    (base..base + 256).map(|x| x * 10).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
    }
    writer.finish().unwrap();
    let bytes = Bytes::from(out);
    let pf = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    assert_eq!(pf.num_row_groups(), 2);

    // Helper: drain remaining emitted file row numbers from `scan`, verifying every
    // emitted row lies inside `expected_superset`.
    let drain_remaining_rows = |scan: &mut super::ParquetScan| -> Vec<i64> {
        let mut reqs = Vec::new();
        let mut rows = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    let rn_col = b.num_columns() - 1;
                    rows.extend_from_slice(
                        b.column(rn_col).unwrap().as_scalar_slice::<i64>().unwrap(),
                    );
                }
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                        scan.complete(req.id, data).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::Finished => break,
            }
        }
        rows
    };

    let tighten = |dyn_rn: &DynBox, min_row: i64| {
        let mut g = dyn_rn.0.lock().unwrap();
        g.0 += 1;
        g.1 = Some(ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(min_row), true)),
            upper: None,
        });
    };

    for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
        // 1. Before first poll (Idle): tightening to `row_number() >= 1000` prunes both RGs.
        let dyn_idle = Arc::new(DynBox(Mutex::new((0, None))));
        let mut scan_idle = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["v"]))
                    .with_virtual_column(VirtualColumn::row_number("_rn"))
                    .with_batch_size(64)
                    .with_window_bytes(64 * 8)
                    .with_prefetch_bytes(0)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_io_hints(IoHints::REMOTE)
                    .with_pruning(pruning)
                    .with_filter(ScanFilter::dynamic(
                        row_number(),
                        Arc::clone(&dyn_idle) as Arc<dyn DynamicPredicateSource>,
                    )),
            )
            .unwrap();
        assert_eq!(scan_idle.planned_row_range().unwrap(), Some(0..512));
        tighten(&dyn_idle, 1000);
        assert_eq!(scan_idle.planned_row_range().unwrap(), None);
        assert!(drain_remaining_rows(&mut scan_idle).is_empty());

        // 2. Payload-wait state (`SuspendedWindow::Payload`, `ready_rows() == 0`):
        //    only `ScanFilter::Dynamic(row_number())` -> prepass approves window 0 (rows 0..64),
        //    then suspends waiting for payload `v` I/O. Tightening to `>= 1000` must STILL
        //    report a range covering RG 0 (`0..256`), while pruning RG 1 (`256..512`)!
        let dyn_payload = Arc::new(DynBox(Mutex::new((0, None))));
        let mut scan_payload = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["v"]))
                    .with_virtual_column(VirtualColumn::row_number("_rn"))
                    .with_batch_size(64)
                    .with_window_bytes(64 * 8)
                    .with_prefetch_bytes(0)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_io_hints(IoHints::REMOTE)
                    .with_pruning(pruning)
                    .with_filter(ScanFilter::dynamic(
                        row_number(),
                        Arc::clone(&dyn_payload) as Arc<dyn DynamicPredicateSource>,
                    )),
            )
            .unwrap();
        assert!(matches!(
            scan_payload.poll_batch().unwrap(),
            ScanPoll::NeedIo
        ));
        assert!(scan_payload.is_at_row_group_boundary());
        assert_eq!(scan_payload.peek_row_group_index(), Some(0));
        match &scan_payload.active {
            ScanPhase::Reading(active) => {
                assert!(!active.plan_popped);
                assert!(matches!(active.phase, FetchPhase::OnDemand));
                assert_eq!(active.decoder.ready_rows(), 0);
            }
            other => panic!("expected OnDemand payload wait, got {other:?}"),
        }
        tighten(&dyn_payload, 1000);
        let range = scan_payload.planned_row_range().unwrap();
        assert_eq!(
            range,
            Some(0..256),
            "OnDemand suspended on payload I/O must cover RG 0 while pruning RG 1 ({pruning:?})"
        );
        let emitted = drain_remaining_rows(&mut scan_payload);
        assert_eq!(emitted, (0..64_i64).collect::<Vec<_>>());
        let superset = range.unwrap();
        for row in emitted {
            assert!(
                superset.contains(&(row as u64)),
                "emitted row {row} outside planned_row_range {superset:?}"
            );
        }

        // 3. Filter-wait state (`SuspendedWindow::Filter`, `ready_rows() == 0`):
        //    `VirtualDynamic(row_number())` passes window 0 in prepass, then suspends waiting
        //    for physical filter column `k` I/O. Tightening to `>= 1000` must still cover RG 0
        //    because window 0 already ran the `VirtualDynamic` step (`filter_progress`)!
        let dyn_filter_wait = Arc::new(DynBox(Mutex::new((0, None))));
        let mut scan_filter_wait = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["v"]))
                    .with_virtual_column(VirtualColumn::row_number("_rn"))
                    .with_batch_size(64)
                    .with_window_bytes(64 * 12)
                    .with_prefetch_bytes(0)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_io_hints(IoHints::REMOTE)
                    .with_pruning(pruning)
                    .with_filter(ScanFilter::dynamic(
                        row_number(),
                        Arc::clone(&dyn_filter_wait) as Arc<dyn DynamicPredicateSource>,
                    ))
                    .with_filter(col("k").ge(0_i64)),
            )
            .unwrap();
        assert!(matches!(
            scan_filter_wait.poll_batch().unwrap(),
            ScanPoll::NeedIo
        ));
        match &scan_filter_wait.active {
            ScanPhase::Reading(active) => {
                assert!(!active.plan_popped);
                assert!(matches!(active.phase, FetchPhase::OnDemand));
                assert_eq!(active.decoder.ready_rows(), 0);
            }
            other => panic!("expected OnDemand filter wait, got {other:?}"),
        }
        tighten(&dyn_filter_wait, 1000);
        let range = scan_filter_wait.planned_row_range().unwrap();
        assert_eq!(
            range,
            Some(0..256),
            "OnDemand suspended on filter I/O must cover RG 0 while pruning RG 1 ({pruning:?})"
        );
        let emitted = drain_remaining_rows(&mut scan_filter_wait);
        assert_eq!(emitted, (0..64_i64).collect::<Vec<_>>());
        let superset = range.unwrap();
        for row in emitted {
            assert!(
                superset.contains(&(row as u64)),
                "emitted row {row} outside planned_row_range {superset:?}"
            );
        }

        // 4. After first batch emitted from RG 0 (`plan_popped == true`):
        //    `planned_row_range()` covers only remaining unstarted RG 1 (`256..512`),
        //    and tightening to `>= 1000` prunes RG 1 to `None`.
        let dyn_after_b0 = Arc::new(DynBox(Mutex::new((0, None))));
        let mut scan_b0 = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["v"]))
                    .with_virtual_column(VirtualColumn::row_number("_rn"))
                    .with_batch_size(64)
                    .with_window_bytes(64 * 8)
                    .with_prefetch_bytes(0)
                    .with_fetch_policy(FetchPolicy::FilterFirst)
                    .with_io_hints(IoHints::REMOTE)
                    .with_pruning(pruning)
                    .with_filter(ScanFilter::dynamic(
                        row_number(),
                        Arc::clone(&dyn_after_b0) as Arc<dyn DynamicPredicateSource>,
                    )),
            )
            .unwrap();
        let mut reqs = Vec::new();
        let first_batch = loop {
            match scan_b0.poll_batch().unwrap() {
                ScanPoll::Ready(b) => break b,
                ScanPoll::NeedIo => {
                    scan_b0.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                        scan_b0.complete(req.id, data).unwrap();
                    }
                }
                other => panic!("unexpected poll before first batch: {other:?}"),
            }
        };
        assert_eq!(first_batch.num_rows(), 64);
        assert_eq!(scan_b0.planned_row_range().unwrap(), Some(256..512));
        tighten(&dyn_after_b0, 1000);
        assert_eq!(scan_b0.planned_row_range().unwrap(), None);
        assert!(drain_remaining_rows(&mut scan_b0).is_empty());
    }
}
