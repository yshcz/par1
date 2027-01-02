//! Virtual-column filter pushdown, pruning, DECODE_ONLY, and window execution tests.

use super::*;

#[test]
fn virtual_filter_pruning_lazy_footer_offset_index_and_filter_toggle() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::ParquetErrorKind;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{
        DynamicPredicateSource, ScalarValue, ScanFilter, ValuePredicate, col, row_group_index,
        row_number,
    };
    use crate::settings::{
        Columns, FooterMode, GroupRows, OpenOptions, PageIndexPolicy, Rows, VirtualColumn,
    };

    // Build a 3-RG file (60 rows per RG, 3 data pages of 20 rows per RG) with
    // page indexes so we verify RG pruning, OffsetIndex page skipping, and
    // FooterMode::Lazy zero-chunk-decode behavior together.
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(20)
            .with_max_row_group_rows(Some(60))
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..3_i64 {
        let start = rg * 60;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(start..start + 60))],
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

    // 1. Non-filter ColumnSelector rejection on output Columns and footer/file/RG lookup.
    let pf_check = open_lazy();
    for sel in [row_number(), row_group_index()] {
        let err = pf_check
            .scan(ScanOptions::new().with_columns(Columns::from([sel.clone()])))
            .unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        assert!(matches!(
            pf_check.column(sel.clone()).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        assert!(matches!(
            pf_check.footer().column(sel.clone()).unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        assert!(matches!(
            pf_check
                .footer()
                .row_group(0)
                .unwrap()
                .column(sel)
                .unwrap_err()
                .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }

    // Helper driving a scan to completion and collecting (x values, skipped RGs, requested pages).
    type ScanRun = (
        Vec<i64>,
        Vec<(usize, SkipReason)>,
        Vec<(Option<u32>, Option<u32>)>,
    );
    let run_scan = |scan: &mut super::ParquetScan| -> ScanRun {
        let mut xs = Vec::new();
        let mut skips = Vec::new();
        let mut pages = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    xs.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        if req.page.is_some() {
                            pages.push((req.row_group, req.page));
                        }
                        scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        (xs, skips, pages)
    };

    // 2. Unprojected virtual filter (`Columns::names(["x"])` with NO with_virtual_columns)
    //    selects middle page of RG 1 (file rows 80..100):
    //    - RG 0 & RG 2 skipped with `StatsPruned` and 0 lazy chunks decoded for them.
    //    - OffsetIndex requests ONLY page 1 of RG 1!
    let pf_pi = ParquetFile::open(
        &file,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let mut scan = pf_pi
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_filter(row_number().between(80_i64, 99_i64))
                .with_filter(row_group_index().eq(1_i64))
                .with_prefetch_bytes(0),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), Some(80..100));
    let (xs, skips, pages) = run_scan(&mut scan);
    assert_eq!(xs, (80..100).collect::<Vec<i64>>());
    assert_eq!(
        skips,
        vec![(0, SkipReason::StatsPruned), (2, SkipReason::StatsPruned)]
    );
    assert_eq!(pages, vec![(Some(1), Some(1))]);

    // Verify 0 lazy chunk decodes when ALL RGs are pruned by virtual filters (or IsNull).
    let pf_lazy_zero = open_lazy();
    for filt in [
        row_number().is_null(),
        row_number().gt(i64::MAX).or_null(),
        row_group_index().eq(99_i64),
    ] {
        let mut scan = pf_lazy_zero
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["x"]))
                    .with_filter(filt),
            )
            .unwrap();
        assert_eq!(scan.planned_row_range().unwrap(), None);
        let (xs, skips, _) = run_scan(&mut scan);
        assert!(xs.is_empty());
        assert_eq!(
            skips,
            vec![
                (0, SkipReason::StatsPruned),
                (1, SkipReason::StatsPruned),
                (2, SkipReason::StatsPruned),
            ]
        );
        assert_eq!(pf_lazy_zero.footer().decoded_chunk_count(), Some(0));
    }

    // 3. Registered shifted virtual column filter (positive & negative offsets) +
    //    cross-offset intersection & contradiction.
    let pf_shift = open_lazy();
    let mut scan = pf_shift
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_virtual_columns(vec![VirtualColumn::row_number_with_offset(
                    "_row_id", 10_000,
                )])
                .with_filter(col("_row_id").ge(10_150_i64)),
        )
        .unwrap();
    // planned_row_range is always 0-based file coordinates (unaffected by offset 10_000).
    assert_eq!(scan.planned_row_range().unwrap(), Some(150..180));
    assert_eq!(pf_shift.footer().decoded_chunk_count(), Some(0));
    let mut shifted_pairs = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                let xs = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                let rns = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                shifted_pairs.extend(xs.iter().copied().zip(rns.iter().copied()));
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        shifted_pairs,
        (150..180_i64).map(|i| (i, 10_000 + i)).collect::<Vec<_>>()
    );
    // Only RG 2 decoded its single chunk (`x`), RG 0 and RG 1 decoded 0 chunks!
    assert_eq!(pf_shift.footer().decoded_chunk_count(), Some(1));

    // Negative offset: file rows 5..=10 -> shifted values -95..=-90.
    let pf_neg = open_lazy();
    let mut scan = pf_neg
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("rn", -100)])
                .with_filter(col("rn").between(-95_i64, -90_i64)),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), Some(5..11));
    assert_eq!(pf_neg.footer().decoded_chunk_count(), Some(0));
    let (xs, skips, _) = run_scan(&mut scan);
    assert_eq!(xs, (5..=10).collect::<Vec<i64>>());
    assert_eq!(
        skips,
        vec![(1, SkipReason::StatsPruned), (2, SkipReason::StatsPruned)]
    );

    // Cross-offset intersection & contradiction.
    let pf_cross = open_lazy();
    let mut scan = pf_cross
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("pos"),
                    VirtualColumn::row_number_with_offset("row_id", 1_000),
                ])
                .with_filter(col("row_id").ge(1_010_i64))
                .with_filter(row_number().le(15_i64)),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), Some(10..16));
    let (xs, _, _) = run_scan(&mut scan);
    assert_eq!(xs, (10..=15).collect::<Vec<i64>>());

    let pf_contra = open_lazy();
    let mut scan = pf_contra
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("row_id", 1_000)])
                .with_filter(col("row_id").eq(1_005_i64))
                .with_filter(row_number().ge(15_i64)),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), None);
    let (xs, skips, _) = run_scan(&mut scan);
    assert!(xs.is_empty());
    assert_eq!(skips.len(), 3);
    assert_eq!(pf_contra.footer().decoded_chunk_count(), Some(0));

    // 4. `Rows::builder().row_group_unfiltered` and `set_row_group_filter_enabled(rg, false)`
    //    preserve unfiltered `front.selection` intact!
    let pf_toggle = open_lazy();
    let mut scan = pf_toggle
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_rows(
                    Rows::builder()
                        .row_group(0, GroupRows::range(10..30))
                        .row_group_unfiltered(1, GroupRows::range(0..5))
                        .build(),
                )
                .with_filter(row_number().between(15_i64, 19_i64)),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), Some(15..65));
    // Step into RG 0 `LoadingStatic` (`NeedIo`) with virtual selection 15..20 applied.
    assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));
    // Now disable filters on RG 0 before emitting: must restore full `10..30` selection!
    assert!(scan.set_row_group_filter_enabled(0, false));
    assert_eq!(scan.planned_row_range().unwrap(), Some(10..65));
    let (xs, skips, _) = run_scan(&mut scan);
    let want: Vec<i64> = (10..30).chain(60..65).collect();
    assert_eq!(xs, want);
    assert!(skips.is_empty());

    // 5. Dynamic virtual filter pruning excludes RGs with `DynamicFilterPruned` and 0 chunks.
    struct FixedDynRg;
    impl DynamicPredicateSource for FixedDynRg {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            crate::filter::PredicateSnapshot::new(
                1,
                Some(ValuePredicate::Eq(ScalarValue::Int64(99))),
            )
        }
    }
    let pf_dyn = open_lazy();
    let mut scan = pf_dyn
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_filter(ScanFilter::dynamic(row_group_index(), Arc::new(FixedDynRg))),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), None);
    let (xs, skips, _) = run_scan(&mut scan);
    assert!(xs.is_empty());
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::DynamicFilterPruned),
            (1, SkipReason::DynamicFilterPruned),
            (2, SkipReason::DynamicFilterPruned),
        ]
    );
    assert_eq!(pf_dyn.footer().decoded_chunk_count(), Some(0));
}

// =========================================================================
// Window-level virtual-column filter execution tests
// =========================================================================

#[test]
fn virtual_filter_decode_only_matches_pruning_all_across_predicates() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::ScanOptions;
    use crate::file::ParquetFile;
    use crate::filter::{FilterOrder, ScanFilter, col, row_group_index, row_number};
    use crate::settings::{
        Columns, GroupRows, OpenOptions, PageIndexPolicy, PruningOptions, Rows, VirtualColumn,
    };

    // 3 row groups * 25 rows = 75 rows; batch_size = 7 splits windows mid-RG.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_max_row_group_rows(Some(25))
            .with_dictionary(false)
            .with_statistics(StatisticsLevel::Chunk),
    )
    .unwrap();
    for rg in 0..3_i64 {
        let base = rg * 25;
        let ids: Vec<i64> = (base..base + 25).collect();
        let ks: Vec<i64> = ids.iter().map(|&v| v % 5).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(ks)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();

    let vcols = || {
        vec![
            VirtualColumn::row_number_with_offset("rn_pos", 10_000),
            VirtualColumn::row_number_with_offset("rn_neg", -100),
            VirtualColumn::row_group_index("rg_col"),
        ]
    };

    let sparse_rows = || {
        Rows::builder()
            .row_group(0, [2..10, 15..22])
            .row_group(1, GroupRows::all())
            .row_group(2, GroupRows::range(5..20))
            .build()
    };

    let run_ids = |filters: Vec<ScanFilter>,
                   rows: Option<Rows>,
                   pruning: PruningOptions,
                   order: FilterOrder,
                   with_vcols: bool|
     -> Vec<i64> {
        let mut opts = ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_batch_size(7)
            .with_pruning(pruning)
            .with_filter_order(order);
        if with_vcols {
            opts = opts.with_virtual_columns(vcols());
        }
        if let Some(r) = rows {
            opts = opts.with_rows(r);
        }
        for f in filters {
            opts = opts.with_filter(f);
        }
        let mut reader = pf.scan(opts).unwrap().into_reader(file.clone());
        let mut got = Vec::new();
        for batch in &mut reader {
            let batch = batch.unwrap();
            got.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        got
    };

    // Predicates covering Eq, NotEq, Range, In, NotIn, IsNull, IsNotNull on
    // RowNumber (offset 0, >0, <0) and RowGroupIndex.
    let cases: Vec<(&str, Vec<ScanFilter>, bool)> = vec![
        ("rn0_eq_hit", vec![row_number().eq(37_i64).into()], false),
        (
            "rn0_eq_boundary",
            vec![row_number().eq(0_i64).into()],
            false,
        ),
        ("rn0_eq_last", vec![row_number().eq(74_i64).into()], false),
        ("rn0_eq_miss", vec![row_number().eq(999_i64).into()], false),
        ("rn0_ne_hit", vec![row_number().ne(25_i64).into()], false),
        ("rn0_ne_miss", vec![row_number().ne(-1_i64).into()], false),
        (
            "rn0_range_between",
            vec![row_number().between(10_i64, 52_i64).into()],
            false,
        ),
        ("rn0_range_ge", vec![row_number().ge(60_i64).into()], false),
        ("rn0_range_lt", vec![row_number().lt(12_i64).into()], false),
        (
            "rn0_range_empty",
            vec![row_number().gt(100_i64).into()],
            false,
        ),
        (
            "rn0_in_sparse",
            vec![
                row_number()
                    .is_in([0_i64, 6, 7, 24, 25, 49, 70, 999])
                    .into(),
            ],
            false,
        ),
        (
            "rn0_in_full_window",
            vec![row_number().is_in(7_i64..14).into()],
            false,
        ),
        (
            "rn0_not_in_sparse",
            vec![row_number().not_in([0_i64, 1, 7, 25, 26, 73, 74]).into()],
            false,
        ),
        (
            "rn0_not_in_full_window",
            vec![row_number().not_in(0_i64..25).into()],
            false,
        ),
        ("rn0_is_null", vec![row_number().is_null().into()], false),
        (
            "rn0_is_not_null",
            vec![row_number().is_not_null().into()],
            false,
        ),
        (
            "rn0_gt_max_or_null",
            vec![row_number().gt(i64::MAX).or_null().into()],
            false,
        ),
        ("rn_pos_eq", vec![col("rn_pos").eq(10_030_i64).into()], true),
        ("rn_pos_ne", vec![col("rn_pos").ne(10_025_i64).into()], true),
        (
            "rn_pos_range",
            vec![col("rn_pos").between(10_018_i64, 10_055_i64).into()],
            true,
        ),
        (
            "rn_pos_in",
            vec![
                col("rn_pos")
                    .is_in([10_002_i64, 10_020, 10_040, 10_074])
                    .into(),
            ],
            true,
        ),
        (
            "rn_pos_not_in",
            vec![col("rn_pos").not_in([10_005_i64, 10_025, 10_050]).into()],
            true,
        ),
        ("rn_pos_is_null", vec![col("rn_pos").is_null().into()], true),
        (
            "rn_pos_is_not_null",
            vec![col("rn_pos").is_not_null().into()],
            true,
        ),
        ("rn_neg_eq", vec![col("rn_neg").eq(-75_i64).into()], true),
        ("rn_neg_ne", vec![col("rn_neg").ne(-50_i64).into()], true),
        (
            "rn_neg_range",
            vec![col("rn_neg").between(-92_i64, -35_i64).into()],
            true,
        ),
        (
            "rn_neg_in",
            vec![col("rn_neg").is_in([-100_i64, -80, -40, -26]).into()],
            true,
        ),
        (
            "rn_neg_not_in",
            vec![col("rn_neg").not_in([-99_i64, -75, -50, -27]).into()],
            true,
        ),
        ("rn_neg_is_null", vec![col("rn_neg").is_null().into()], true),
        (
            "rn_neg_is_not_null",
            vec![col("rn_neg").is_not_null().into()],
            true,
        ),
        ("rg_eq", vec![row_group_index().eq(1_i64).into()], false),
        (
            "rg_eq_miss",
            vec![row_group_index().eq(9_i64).into()],
            false,
        ),
        ("rg_ne", vec![row_group_index().ne(1_i64).into()], false),
        (
            "rg_range",
            vec![row_group_index().between(1_i64, 2_i64).into()],
            false,
        ),
        (
            "rg_in",
            vec![row_group_index().is_in([0_i64, 2]).into()],
            false,
        ),
        (
            "rg_not_in",
            vec![row_group_index().not_in([0_i64, 2]).into()],
            false,
        ),
        (
            "rg_is_null",
            vec![row_group_index().is_null().into()],
            false,
        ),
        (
            "rg_is_not_null",
            vec![row_group_index().is_not_null().into()],
            false,
        ),
        (
            "rg_col_named",
            vec![
                col("rg_col").is_in([1_i64, 2]).into(),
                col("rn_neg").ge(-65_i64).into(),
            ],
            true,
        ),
        (
            "cross_offset_conjunction",
            vec![
                col("rn_pos").ge(10_010_i64).into(),
                col("rn_neg").le(-40_i64).into(),
            ],
            true,
        ),
        (
            "cross_offset_contradiction",
            vec![
                col("rn_pos").eq(10_005_i64).into(),
                row_number().ge(20_i64).into(),
            ],
            true,
        ),
    ];

    for (label, filters, with_vcols) in &cases {
        for rows in [None, Some(sparse_rows())] {
            let expected = run_ids(
                filters.clone(),
                rows.clone(),
                PruningOptions::ALL,
                FilterOrder::Fixed,
                *with_vcols,
            );
            let decode_fixed = run_ids(
                filters.clone(),
                rows.clone(),
                PruningOptions::DECODE_ONLY,
                FilterOrder::Fixed,
                *with_vcols,
            );
            let decode_adaptive = run_ids(
                filters.clone(),
                rows.clone(),
                PruningOptions::DECODE_ONLY,
                FilterOrder::Adaptive,
                *with_vcols,
            );
            assert_eq!(
                decode_fixed, expected,
                "DECODE_ONLY (Fixed) mismatch for {label}"
            );
            assert_eq!(
                decode_adaptive, expected,
                "DECODE_ONLY (Adaptive) mismatch for {label}"
            );
        }
    }

    // Chained physical + virtual filters (physical first under Fixed exercises
    // `WindowColumn::Selected` compaction and dropping when virtual narrows
    // `win.sel`; Adaptive puts virtual Tier 0 first).
    for vfilter in [
        ScanFilter::from(row_number().between(8_i64, 58_i64)),
        ScanFilter::from(row_number().eq(15_i64)),
        ScanFilter::from(row_number().ne(15_i64)),
        ScanFilter::from(row_number().is_in([5_i64, 15, 25, 35, 65])),
        ScanFilter::from(row_number().not_in([10_i64, 20, 30, 40])),
        ScanFilter::from(row_group_index().eq(1_i64)),
    ] {
        let chained = vec![ScanFilter::from(col("k").ge(2_i64)), vfilter];
        let expected = run_ids(
            chained.clone(),
            Some(sparse_rows()),
            PruningOptions::ALL,
            FilterOrder::Fixed,
            false,
        );
        let fixed = run_ids(
            chained.clone(),
            Some(sparse_rows()),
            PruningOptions::DECODE_ONLY,
            FilterOrder::Fixed,
            false,
        );
        let adaptive = run_ids(
            chained,
            Some(sparse_rows()),
            PruningOptions::DECODE_ONLY,
            FilterOrder::Adaptive,
            false,
        );
        assert_eq!(fixed, expected);
        assert_eq!(adaptive, expected);
    }
}

#[test]
fn virtual_dynamic_filter_tightening_mid_rg_across_rgs_and_adaptive() {
    use std::sync::Mutex;

    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::ParquetErrorKind;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{
        DynamicPredicateSource, FilterOrder, ScalarValue, ScanFilter, ValuePredicate, col,
        row_group_index, row_number,
    };
    use crate::settings::{Columns, FooterMode, OpenOptions, PageIndexPolicy, PruningOptions};

    struct MutableDyn {
        state: Mutex<(u64, Option<ValuePredicate>)>,
    }
    impl MutableDyn {
        fn new(pred: Option<ValuePredicate>) -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new((1, pred)),
            })
        }
        fn set(&self, pred: Option<ValuePredicate>) {
            let mut guard = self.state.lock().unwrap();
            guard.0 += 1;
            guard.1 = pred;
        }
    }
    impl DynamicPredicateSource for MutableDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            let guard = self.state.lock().unwrap();
            crate::filter::PredicateSnapshot::new(guard.0, guard.1.clone())
        }
    }

    // 3 row groups * 40 rows = 120 rows.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_max_row_group_rows(Some(40))
            .with_dictionary(false)
            .with_statistics(StatisticsLevel::Chunk),
    )
    .unwrap();
    for rg in 0..3_i64 {
        let base = rg * 40;
        let ids: Vec<i64> = (base..base + 40).collect();
        let ks: Vec<i64> = ids.clone();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(ks)),
            ],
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

    let poll_next = |scan: &mut super::ParquetScan, skips: &mut Vec<(usize, SkipReason)>| {
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => return Some(b),
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::Finished => return None,
            }
        }
    };

    // 1. Mid-RG + across-RG tightening on `row_number()` under ALL and DECODE_ONLY.
    for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
        let pf = open_lazy();
        let dyn_rn = MutableDyn::new(None);
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_batch_size(10)
                    .with_pruning(pruning)
                    .with_filter(ScanFilter::dynamic(
                        row_number(),
                        Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
                    )),
            )
            .unwrap();
        let mut skips = Vec::new();
        let mut got = Vec::new();

        // Batch 0 emits rows 0..10 while dynamic filter is None.
        let b0 = poll_next(&mut scan, &mut skips).unwrap();
        got.extend_from_slice(b0.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        assert_eq!(got, (0..10_i64).collect::<Vec<_>>());

        // Tighten mid-RG 0 to `row_number() < 25`: windows 10..20 and 20..25 emit,
        // 25..40 drop mid-RG, and RG 1 & RG 2 prune with DynamicFilterPruned under
        // both ALL and DECODE_ONLY.
        dyn_rn.set(Some(ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Int64(25), false)),
        }));
        while let Some(b) = poll_next(&mut scan, &mut skips) {
            got.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        assert_eq!(got, (0..25_i64).collect::<Vec<_>>());
        assert_eq!(
            skips,
            vec![
                (1, SkipReason::DynamicFilterPruned),
                (2, SkipReason::DynamicFilterPruned),
            ]
        );
        // Only RG 0's `id` column chunk was decoded; RG 1 and RG 2 decoded 0 chunks.
        assert_eq!(pf.footer().decoded_chunk_count(), Some(1));
    }

    // 2. Mid-RG + across-RG tightening on `row_group_index()`.
    let pf_rg = open_lazy();
    let dyn_rg = MutableDyn::new(None);
    let mut scan_rg = pf_rg
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_batch_size(10)
                .with_filter(ScanFilter::dynamic(
                    row_group_index(),
                    Arc::clone(&dyn_rg) as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    let mut skips = Vec::new();
    let mut got = Vec::new();
    // Batch 0 of RG 0 emits rows 0..10.
    let b0 = poll_next(&mut scan_rg, &mut skips).unwrap();
    got.extend_from_slice(b0.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    assert_eq!(got, (0..10_i64).collect::<Vec<_>>());
    // Tighten mid-RG 0 to `row_group_index() != 0`: drops remaining rows 10..40 of RG 0.
    dyn_rg.set(Some(ValuePredicate::NotEq(ScalarValue::Int64(0))));
    // Next batch comes from RG 1 (40..50).
    let b1 = poll_next(&mut scan_rg, &mut skips).unwrap();
    got.extend_from_slice(b1.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    assert_eq!(got, (0..10_i64).chain(40..50_i64).collect::<Vec<_>>());
    // Tighten to `row_group_index() == 1`: rest of RG 1 emits, RG 2 pruned with 0 chunk decodes.
    dyn_rg.set(Some(ValuePredicate::Eq(ScalarValue::Int64(1))));
    while let Some(b) = poll_next(&mut scan_rg, &mut skips) {
        got.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    assert_eq!(got, (0..10_i64).chain(40..80_i64).collect::<Vec<_>>());
    assert_eq!(skips, vec![(2, SkipReason::DynamicFilterPruned)]);
    assert_eq!(pf_rg.footer().decoded_chunk_count(), Some(2));

    // 3. Dynamic virtual `IsNotNull` (`AlwaysTrue`) tightened to `IsNull` (`AlwaysFalse`) mid-RG.
    let pf_null = open_lazy();
    let dyn_null = MutableDyn::new(Some(ValuePredicate::IsNotNull));
    let mut scan_null = pf_null
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_batch_size(10)
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&dyn_null) as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    let mut skips = Vec::new();
    let b0 = poll_next(&mut scan_null, &mut skips).unwrap();
    assert_eq!(
        b0.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
        &(0..10_i64).collect::<Vec<_>>()
    );
    dyn_null.set(Some(ValuePredicate::IsNull));
    assert!(poll_next(&mut scan_null, &mut skips).is_none());
    assert_eq!(
        skips,
        vec![
            (1, SkipReason::DynamicFilterPruned),
            (2, SkipReason::DynamicFilterPruned),
        ]
    );

    // 4. Type-mismatched dynamic virtual predicate surfaces `InvalidInput` on first window.
    let pf_bad = open_lazy();
    let dyn_bad = MutableDyn::new(Some(ValuePredicate::Eq(ScalarValue::Bytes(
        Bytes::from_static(b"bad"),
    ))));
    let mut reader_bad = pf_bad
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(ScanFilter::dynamic(row_number(), dyn_bad)),
        )
        .unwrap()
        .into_reader(file.clone());
    let err = reader_bad.next().unwrap().unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // 5. Adaptive order generation refresh at window start (`next_filter_pos() == Some(0)`)
    //    when a previously non-selective `VirtualDynamic` tightens after >= 64 rows.
    let single_rg_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
    ]));
    let mut big_out = Vec::new();
    let mut big_writer = ParquetWriter::try_new_with(
        &mut big_out,
        Arc::clone(&single_rg_schema),
        WriteOptions::new()
            .with_max_row_group_rows(Some(200))
            .with_dictionary(false),
    )
    .unwrap();
    let ids: Vec<i64> = (0..200).collect();
    let ks: Vec<i64> = (0..200).map(|v| v % 2).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&single_rg_schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Int64Array::from(ks)),
        ],
    )
    .unwrap();
    big_writer.write(&batch).unwrap();
    big_writer.finish().unwrap();
    let big_file = Bytes::from(big_out);
    let pf_adapt = ParquetFile::open(&big_file, OpenOptions::new()).unwrap();
    let dyn_adapt = MutableDyn::new(None);
    let mut scan_adapt = pf_adapt
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_batch_size(20)
                .with_filter_order(FilterOrder::Adaptive)
                .with_filter(col("k").eq(0_i64))
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&dyn_adapt) as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    let mut got_adapt = Vec::new();
    let mut tightened = false;
    let mut reqs = Vec::new();
    loop {
        match scan_adapt.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                let slice = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                got_adapt.extend_from_slice(slice);
                // After > 64 rows have passed with `dyn_adapt == None` (demoting it
                // to Bucket 2), tighten mid-RG to `row_number() < 120`.
                if !tightened && *slice.last().unwrap() >= 80 {
                    dyn_adapt.set(Some(ValuePredicate::Range {
                        lower: None,
                        upper: Some((ScalarValue::Int64(120), false)),
                    }));
                    tightened = true;
                }
            }
            ScanPoll::NeedIo => {
                scan_adapt.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan_adapt
                        .complete(req.id, slice_for(&big_file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert!(tightened);
    let want_adapt: Vec<i64> = (0..120_i64).filter(|v| v % 2 == 0).collect();
    assert_eq!(got_adapt, want_adapt);
}

#[test]
fn virtual_column_filter_hooks_and_batch_filters() {
    use std::sync::Mutex;

    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};
    use par1_format::errors::{ParquetErrorKind, Result};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::schema::IrType;
    use par1_ir::{IrBatch, IrColumn};

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnFilter, FilterOrder, ScanFilter, col, row_group_index, row_number};
    use crate::settings::{Columns, FooterMode, OpenOptions, PageIndexPolicy, VirtualColumn};

    // 3 row groups * 20 rows = 60 rows.
    // `physical_row_id` is nullable: every 3rd row has an inherited ID `1_000_000 + row`,
    // other rows are NULL (simulating Iceberg V3 COALESCE(physical_row_id, row_number)).
    let schema = Arc::new(Schema::new(vec![
        Field::new("physical_row_id", DataType::Int64, true),
        Field::new("x", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_max_row_group_rows(Some(20))
            .with_dictionary(false),
    )
    .unwrap();
    for rg in 0..3_i64 {
        let base = rg * 20;
        let phys: Vec<Option<i64>> = (base..base + 20)
            .map(|r| (r % 3 == 0).then_some(1_000_000 + r))
            .collect();
        let xs: Vec<i64> = (base..base + 20).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(phys)),
                Arc::new(Int64Array::from(xs)),
            ],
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

    struct ModColumnFilter {
        pred: fn(i64) -> bool,
    }
    impl ColumnFilter for ModColumnFilter {
        fn filter(&self, column: &IrColumn, data_type: &IrType) -> Result<par1_ir::BitBuf> {
            assert_eq!(*data_type, IrType::Int64);
            let vals = column.as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append((self.pred)(v));
            }
            Ok(bb.finish_bit_buf())
        }
    }

    let collect_x = |opts: ScanOptions| -> Vec<i64> {
        let pf = open_lazy();
        let mut r = pf.scan(opts).unwrap().into_reader(file.clone());
        let mut out = Vec::new();
        for batch in &mut r {
            let batch = batch.unwrap();
            out.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        out
    };

    // 1. ScanFilter::Column on `row_number()` and `row_group_index()` WITHOUT with_virtual_columns.
    let rn_col_x = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_batch_size(9)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(ModColumnFilter {
                    pred: |v| v % 4 == 1,
                }),
            }),
    );
    assert_eq!(
        rn_col_x,
        (0..60_i64).filter(|v| v % 4 == 1).collect::<Vec<_>>()
    );

    let rg_col_x = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_batch_size(9)
            .with_filter(ScanFilter::Column {
                column: row_group_index(),
                filter: Arc::new(ModColumnFilter {
                    pred: |rg| rg == 0 || rg == 2,
                }),
            }),
    );
    assert_eq!(rg_col_x, (0..20_i64).chain(40..60_i64).collect::<Vec<_>>());

    // 2. ScanFilter::Column on shifted `col("rn")` (positive & negative offsets) WITH
    //    with_virtual_columns, plus confirming explicit `row_number()` stays 0-based
    //    and chaining after a physical filter exercises `apply_relative_mask`.
    let shifted_pos_x = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_virtual_columns(vec![
                VirtualColumn::row_number_with_offset("rn", 1_000),
                VirtualColumn::row_number_with_offset("rn_neg", -50),
            ])
            .with_batch_size(7)
            .with_filter_order(FilterOrder::Fixed)
            .with_filter(col("x").ge(10_i64))
            .with_filter(ScanFilter::Column {
                column: col("rn"),
                filter: Arc::new(ModColumnFilter {
                    pred: |v| (1_015..1_045).contains(&v) && v % 2 == 0,
                }),
            })
            .with_filter(ScanFilter::Column {
                column: col("rn_neg"),
                filter: Arc::new(ModColumnFilter {
                    pred: |v| (-30..-10).contains(&v),
                }),
            })
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(ModColumnFilter { pred: |v| v < 36 }),
            }),
    );
    // File rows matching all four: >= 10, in 15..45 & even, in 20..40, and < 36.
    assert_eq!(
        shifted_pos_x,
        (20..36_i64).filter(|v| v % 2 == 0).collect::<Vec<_>>()
    );

    // Wrong mask length from virtual ScanFilter::Column returns InvalidInput.
    struct BadLenFilter;
    impl ColumnFilter for BadLenFilter {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<par1_ir::BitBuf> {
            let mut bb = BitBuilder::new(column.len() + 1);
            bb.append_n(column.len() + 1, true);
            Ok(bb.finish_bit_buf())
        }
    }
    let pf_bad = open_lazy();
    let mut r_bad = pf_bad
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_filter(ScanFilter::Column {
                    column: row_number(),
                    filter: Arc::new(BadLenFilter),
                }),
        )
        .unwrap()
        .into_reader(file.clone());
    let err = r_bad.next().unwrap().unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // 3. Pure-virtual ScanFilter::Batch (`Columns::from([row_number()])`) with
    //    Columns::None + FooterMode::Lazy performs 0 physical I/O and 0 chunk decodes.
    let pf_pure = open_lazy();
    let seen_pure_names: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_pure_clone = Arc::clone(&seen_pure_names);
    let mut scan_pure = pf_pure
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vec![VirtualColumn::row_number("my_rn")])
                .with_filter(ScanFilter::Batch {
                    columns: Columns::from([col("my_rn"), row_number(), row_number()]),
                    filter: Arc::new(move |b: &IrBatch| {
                        let mut guard = seen_pure_clone.lock().unwrap();
                        if guard.is_empty() {
                            *guard = b
                                .schema()
                                .fields()
                                .iter()
                                .map(|f| f.name().to_owned())
                                .collect();
                        }
                        let my_rn = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                        let rn = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                        assert_eq!(my_rn, rn);
                        let mut bb = BitBuilder::new(b.num_rows());
                        for &v in rn {
                            bb.append(v % 5 == 0);
                        }
                        Ok(bb.finish_bit_buf())
                    }),
                }),
        )
        .unwrap();
    let mut pure_rns = Vec::new();
    loop {
        match scan_pure.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                pure_rns.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::NeedIo => panic!("pure-virtual ScanFilter::Batch must not request I/O"),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    // Distinct BatchVirtualKey preserves both `my_rn` and `row_number`, while
    // repeating `row_number()` deduplicates cleanly to 2 columns total.
    assert_eq!(
        *seen_pure_names.lock().unwrap(),
        vec!["my_rn".to_owned(), "row_number".to_owned()]
    );
    assert_eq!(
        pure_rns,
        (0..60_i64).filter(|v| v % 5 == 0).collect::<Vec<_>>()
    );
    assert_eq!(pf_pure.footer().decoded_chunk_count(), Some(0));
    assert_eq!(scan_pure.metrics().compressed_bytes_consumed, 0);

    // 4. Mixed physical + virtual ScanFilter::Batch simulating Iceberg V3
    //    `COALESCE(physical_row_id, first_row_id + row_number)`.
    let seen_mixed_names: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_mixed_clone = Arc::clone(&seen_mixed_names);
    let mixed_x = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("_pos", 10_000)])
            .with_batch_size(11)
            .with_filter(ScanFilter::Batch {
                columns: Columns::from([col("physical_row_id"), col("_pos")]),
                filter: Arc::new(move |b: &IrBatch| {
                    let mut guard = seen_mixed_clone.lock().unwrap();
                    if guard.is_empty() {
                        *guard = b
                            .schema()
                            .fields()
                            .iter()
                            .map(|f| f.name().to_owned())
                            .collect();
                    }
                    let phys = b.column(0).unwrap();
                    let phys_vals = phys.as_scalar_slice::<i64>().unwrap();
                    let pos_vals = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                    let mut bb = BitBuilder::new(b.num_rows());
                    for i in 0..b.num_rows() {
                        let effective_id = if phys.is_valid(i) {
                            phys_vals[i]
                        } else {
                            pos_vals[i]
                        };
                        // Keep inherited IDs >= 1_000_030 OR synthesized IDs in 10_010..10_020.
                        bb.append(
                            effective_id >= 1_000_030 || (10_010..10_020).contains(&effective_id),
                        );
                    }
                    Ok(bb.finish_bit_buf())
                }),
            }),
    );
    assert_eq!(
        *seen_mixed_names.lock().unwrap(),
        vec!["physical_row_id".to_owned(), "_pos".to_owned()]
    );
    let want_mixed: Vec<i64> = (0..60_i64)
        .filter(|&r| {
            let eff = if r % 3 == 0 {
                1_000_000 + r
            } else {
                10_000 + r
            };
            eff >= 1_000_030 || (10_010..10_020).contains(&eff)
        })
        .collect();
    assert_eq!(mixed_x, want_mixed);

    // Same mixed ScanFilter::Batch using explicit `row_number()` WITHOUT with_virtual_columns.
    let mixed_unproj = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_batch_size(13)
            .with_filter(ScanFilter::Batch {
                columns: Columns::from([col("physical_row_id"), row_number()]),
                filter: Arc::new(|b: &IrBatch| {
                    assert_eq!(b.num_columns(), 2);
                    let phys = b.column(0).unwrap();
                    let phys_vals = phys.as_scalar_slice::<i64>().unwrap();
                    let rn_vals = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                    let mut bb = BitBuilder::new(b.num_rows());
                    for i in 0..b.num_rows() {
                        let eff = if phys.is_valid(i) {
                            phys_vals[i]
                        } else {
                            rn_vals[i]
                        };
                        bb.append(eff == 1_000_012 || eff == 25 || eff == 59);
                    }
                    Ok(bb.finish_bit_buf())
                }),
            }),
    );
    assert_eq!(mixed_unproj, vec![12, 25, 59]);

    // 5. `ScanFilter::Batch { columns: Columns::All, .. }` stays strictly physical-only
    //    even when `with_virtual_columns` is configured on the scan.
    let seen_all_names: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_all_clone = Arc::clone(&seen_all_names);
    let all_x = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_virtual_columns(vec![
                VirtualColumn::row_number("rn"),
                VirtualColumn::row_group_index("rg"),
            ])
            .with_filter(ScanFilter::Batch {
                columns: Columns::All,
                filter: Arc::new(move |b: &IrBatch| {
                    let mut guard = seen_all_clone.lock().unwrap();
                    if guard.is_empty() {
                        *guard = b
                            .schema()
                            .fields()
                            .iter()
                            .map(|f| f.name().to_owned())
                            .collect();
                    }
                    let xs = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                    let mut bb = BitBuilder::new(b.num_rows());
                    for &x in xs {
                        bb.append(x < 5);
                    }
                    Ok(bb.finish_bit_buf())
                }),
            }),
    );
    assert_eq!(
        *seen_all_names.lock().unwrap(),
        vec!["physical_row_id".to_owned(), "x".to_owned()]
    );
    assert_eq!(all_x, vec![0, 1, 2, 3, 4]);

    // 6. FilterOrder::Adaptive cold-start runs virtual hooks (Tier 1) before
    //    physical column hooks (Tier 6), skipping physical invocation on dropped windows.
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct CountingPhysFilter(Arc<AtomicUsize>);
    impl ColumnFilter for CountingPhysFilter {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<par1_ir::BitBuf> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let mut bb = BitBuilder::new(column.len());
            bb.append_n(column.len(), true);
            Ok(bb.finish_bit_buf())
        }
    }
    let phys_calls = Arc::new(AtomicUsize::new(0));
    let adaptive_dropped = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_filter_order(FilterOrder::Adaptive)
            .with_filter(ScanFilter::Column {
                column: col("x"),
                filter: Arc::new(CountingPhysFilter(Arc::clone(&phys_calls))),
            })
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(ModColumnFilter { pred: |_| false }),
            }),
    );
    assert!(adaptive_dropped.is_empty());
    assert_eq!(phys_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn virtual_filter_first_and_adaptive_skip_dropped_payload_pages() {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    use arrow_array::{Int64Array, StringArray};
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::Result;
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::schema::IrType;
    use par1_ir::{IrBatch, IrColumn};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{
        ColumnFilter, DynamicPredicateSource, ScalarValue, ScanFilter, ValuePredicate, row_number,
    };
    use crate::io::{IoHints, RangeKind};
    use crate::settings::{Columns, FetchPolicy, OpenOptions, PageIndexPolicy};

    // Build a 1-RG file with 256 rows and 4 distinct data pages (64 rows each)
    // of a wide string payload (> 1.2 MiB total so remote Adaptive also chooses
    // FilterFirst over the 1 MiB coalesce gap).
    const ROWS: usize = 256;
    const PAGE_ROWS: usize = 64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let wide_val = "x".repeat(5_000);
    let payloads: Vec<String> = (0..ROWS).map(|i| format!("{i:04}_{wide_val}")).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..ROWS as i64)),
            Arc::new(StringArray::from(payloads)),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        schema,
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(PAGE_ROWS)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let payload_oi = pf.page_index().unwrap().offset_index(0, 1).unwrap();
    assert_eq!(payload_oi.page_locations().len(), 4);

    let run_recording_pages =
        |opts: ScanOptions| -> (Vec<String>, BTreeSet<u32>, Vec<SkipReason>, u64) {
            let mut scan = pf.scan(opts).unwrap();
            let mut converter =
                par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(scan.schema()))
                    .unwrap();
            let mut reqs = Vec::new();
            let mut data_pages = BTreeSet::new();
            let mut skips = Vec::new();
            let mut vals = Vec::new();
            loop {
                match scan.poll_batch().unwrap() {
                    ScanPoll::Ready(b) => {
                        let rb = converter.convert(b).unwrap();
                        let arr = rb.column(0).as_any().downcast_ref::<StringArray>().unwrap();
                        for i in 0..arr.len() {
                            vals.push(arr.value(i).to_owned());
                        }
                    }
                    ScanPoll::NeedIo => {
                        scan.drain_requests(&mut reqs);
                        for req in std::mem::take(&mut reqs) {
                            if req.column == Some(1)
                                && matches!(
                                    req.kind,
                                    RangeKind::DataPage
                                        | RangeKind::ColumnChunk
                                        | RangeKind::DictionaryPage
                                )
                            {
                                data_pages.insert(req.page.expect("sparse payload page ordinal"));
                            }
                            scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                        }
                    }
                    ScanPoll::RowGroupSkipped { reason, .. } => skips.push(reason),
                    ScanPoll::Finished => break,
                }
            }
            (vals, data_pages, skips, scan.metrics().pages_skipped)
        };

    struct RangeHook {
        keep: fn(i64) -> bool,
    }
    impl ColumnFilter for RangeHook {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<par1_ir::BitBuf> {
            let vals = column.as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append((self.keep)(v));
            }
            Ok(bb.finish_bit_buf())
        }
    }

    // 1. FilterFirst + ScanFilter::Column(row_number()) keeping only rows in page 2 (128..192):
    //    pages 0, 1, 3 MUST fetch zero payload pages.
    let (vals, pages, skips, pages_skipped) = run_recording_pages(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(RangeHook {
                    keep: |r| (140..150).contains(&r),
                }),
            }),
    );
    assert_eq!(vals.len(), 10);
    assert!(vals[0].starts_with("0140_"));
    assert!(vals[9].starts_with("0149_"));
    assert_eq!(pages, BTreeSet::from([2]));
    assert!(skips.is_empty());
    assert_eq!(pages_skipped, 3);

    // 2. FilterFirst + ScanFilter::Column(row_number()) dropping ALL rows fetches ZERO payload pages.
    let (vals, pages, skips, pages_skipped) = run_recording_pages(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(RangeHook { keep: |_| false }),
            }),
    );
    assert!(vals.is_empty());
    assert!(pages.is_empty());
    assert_eq!(skips, vec![SkipReason::FilteredOut]);
    assert_eq!(pages_skipped, 4);

    // 3. FilterFirst + pure-virtual ScanFilter::Batch keeping page 0 and page 3 only:
    //    middle pages 1 and 2 fetch ZERO payload pages.
    let (vals, pages, skips, pages_skipped) = run_recording_pages(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0)
            .with_filter(ScanFilter::Batch {
                columns: Columns::from([row_number()]),
                filter: Arc::new(|b: &IrBatch| {
                    let rns = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                    let mut bb = BitBuilder::new(rns.len());
                    for &r in rns {
                        bb.append((10..15).contains(&r) || (210..215).contains(&r));
                    }
                    Ok(bb.finish_bit_buf())
                }),
            }),
    );
    assert_eq!(vals.len(), 10);
    assert!(vals[0].starts_with("0010_"));
    assert!(vals[5].starts_with("0210_"));
    assert_eq!(pages, BTreeSet::from([0, 3]));
    assert!(skips.is_empty());
    assert_eq!(pages_skipped, 2);

    // 4. FilterFirst + ScanFilter::Dynamic(row_number()) tightening after batch 0 (page 0):
    //    pages 1, 2, 3 fetch ZERO payload pages.
    struct ToggleDyn {
        state: Mutex<(u64, Option<ValuePredicate>)>,
    }
    impl DynamicPredicateSource for ToggleDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            let guard = self.state.lock().unwrap();
            crate::filter::PredicateSnapshot::new(guard.0, guard.1.clone())
        }
    }
    let dyn_src = Arc::new(ToggleDyn {
        state: Mutex::new((1, None)),
    });
    let mut scan_dyn = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["payload"]))
                .with_batch_size(PAGE_ROWS)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_prefetch_bytes(0)
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&dyn_src) as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    let mut reqs = Vec::new();
    let mut dyn_pages = BTreeSet::new();
    let mut dyn_rows = 0usize;
    loop {
        match scan_dyn.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                dyn_rows += b.num_rows();
                if dyn_rows == PAGE_ROWS {
                    let mut guard = dyn_src.state.lock().unwrap();
                    guard.0 += 1;
                    guard.1 = Some(ValuePredicate::Range {
                        lower: None,
                        upper: Some((ScalarValue::Int64(PAGE_ROWS as i64), false)),
                    });
                }
            }
            ScanPoll::NeedIo => {
                scan_dyn.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    if req.column == Some(1)
                        && matches!(
                            req.kind,
                            RangeKind::DataPage
                                | RangeKind::ColumnChunk
                                | RangeKind::DictionaryPage
                        )
                    {
                        dyn_pages.insert(req.page.expect("sparse payload page ordinal"));
                    }
                    scan_dyn
                        .complete(req.id, slice_for(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(dyn_rows, PAGE_ROWS);
    assert_eq!(dyn_pages, BTreeSet::from([0]));

    // 5. Remote FetchPolicy::Adaptive with wide payload (> 1 MiB) + virtual-only
    //    residual filter selects FilterFirst and fetches only page 2.
    let (vals_adapt, pages_adapt, _, pages_skipped_adapt) = run_recording_pages(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::Adaptive)
            .with_io_hints(IoHints::REMOTE)
            .with_prefetch_bytes(0)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(RangeHook {
                    keep: |r| (130..135).contains(&r),
                }),
            }),
    );
    assert_eq!(vals_adapt.len(), 5);
    assert!(vals_adapt[0].starts_with("0130_"));
    assert_eq!(pages_adapt, BTreeSet::from([2]));
    assert_eq!(pages_skipped_adapt, 3);
}

#[test]
fn virtual_residual_filter_columns_none_zero_io_and_exact_metrics() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};
    use par1_format::errors::Result;
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::schema::IrType;
    use par1_ir::{IrBatch, IrColumn};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnFilter, ScanFilter, row_group_index, row_number};
    use crate::settings::{
        Columns, FooterMode, OpenOptions, PageIndexPolicy, PruningOptions, VirtualColumn,
    };

    // 2 row groups * 20 rows = 40 rows.
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new().with_max_row_group_rows(Some(20)),
    )
    .unwrap();
    for rg in 0..2_i64 {
        let base = rg * 20;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(base..base + 20))],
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

    struct EvenRowFilter;
    impl ColumnFilter for EvenRowFilter {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<par1_ir::BitBuf> {
            let vals = column.as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append(v % 2 == 0);
            }
            Ok(bb.finish_bit_buf())
        }
    }

    struct DropAllRowFilter;
    impl ColumnFilter for DropAllRowFilter {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<par1_ir::BitBuf> {
            let mut bb = BitBuilder::new(column.len());
            bb.append_n(column.len(), false);
            Ok(bb.finish_bit_buf())
        }
    }

    let drive_no_io = |pf: &ParquetFile, opts: ScanOptions| {
        let mut scan = pf.scan(opts).unwrap();
        let mut batches = Vec::new();
        let mut skips = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => batches.push(b),
                ScanPoll::NeedIo => panic!("Columns::None + virtual filter must not issue I/O"),
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::Finished => break,
            }
        }
        assert_eq!(pf.footer().decoded_chunk_count(), Some(0));
        let m = scan.metrics();
        assert_eq!(m.compressed_bytes_consumed, 0);
        assert_eq!(m.pages_decompressed, 0);
        (batches, skips, m)
    };

    // 1. Columns::None WITHOUT with_virtual_columns + ScanFilter::Column(row_number())
    //    keeping even rows (10 per RG = 20 total), OFFSET 3, LIMIT 7 -> stops in RG 0.
    let pf1 = open_lazy();
    let (batches, skips, m) = drive_no_io(
        &pf1,
        ScanOptions::new()
            .with_columns(Columns::None)
            .with_offset(3)
            .with_limit(7)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(EvenRowFilter),
            }),
    );
    let emitted: usize = batches.iter().map(IrBatch::num_rows).sum();
    assert_eq!(emitted, 7);
    assert!(batches.iter().all(|b| b.num_columns() == 0));
    assert_eq!(skips, vec![(1, SkipReason::LimitReached)]);
    assert_eq!(m.rows_emitted, 7);
    assert_eq!(m.rows_decoded, 20);
    assert_eq!(m.row_groups_read, 1);

    // 2. Columns::None WITHOUT with_virtual_columns + DECODE_ONLY VirtualPred:
    //    static VirtualPred still folds into the RG selection directly with 0 chunk decodes.
    let pf2 = open_lazy();
    let (batches, skips, m) = drive_no_io(
        &pf2,
        ScanOptions::new()
            .with_columns(Columns::None)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(row_number().between(5_i64, 24_i64)),
    );
    let emitted: usize = batches.iter().map(IrBatch::num_rows).sum();
    assert_eq!(emitted, 20);
    assert!(skips.is_empty());
    assert_eq!(m.rows_emitted, 20);
    assert_eq!(m.rows_decoded, 20);
    assert_eq!(pf2.footer().decoded_chunk_count(), Some(0));

    // 3. All dropped -> FilteredOut on both RGs; OFFSET >= survivors -> OffsetSkipped.
    let pf3 = open_lazy();
    let (batches, skips, m) = drive_no_io(
        &pf3,
        ScanOptions::new()
            .with_columns(Columns::None)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(DropAllRowFilter),
            }),
    );
    assert!(batches.is_empty());
    assert_eq!(
        skips,
        vec![(0, SkipReason::FilteredOut), (1, SkipReason::FilteredOut)]
    );
    assert_eq!(m.rows_emitted, 0);
    assert_eq!(m.rows_decoded, 40);

    let pf4 = open_lazy();
    let (batches, skips, m) = drive_no_io(
        &pf4,
        ScanOptions::new()
            .with_columns(Columns::None)
            .with_offset(50)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(EvenRowFilter),
            }),
    );
    assert!(batches.is_empty());
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::OffsetSkipped),
            (1, SkipReason::OffsetSkipped)
        ]
    );
    assert_eq!(m.rows_emitted, 0);
    assert_eq!(m.rows_decoded, 40);

    // 4. Columns::None WITH with_virtual_columns + virtual residual filter (with
    //    batch_size = 4, OFFSET 3, LIMIT 7) emits exact (rn, rg) with 0 physical I/O.
    let pf5 = open_lazy();
    let (batches, skips, m) = drive_no_io(
        &pf5,
        ScanOptions::new()
            .with_columns(Columns::None)
            .with_virtual_columns(vec![
                VirtualColumn::row_number("rn"),
                VirtualColumn::row_group_index("rg"),
            ])
            .with_batch_size(4)
            .with_offset(3)
            .with_limit(7)
            .with_filter(ScanFilter::Batch {
                columns: Columns::from([row_number(), row_group_index()]),
                filter: Arc::new(|b: &IrBatch| {
                    let rns = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                    let rgs = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                    let mut bb = BitBuilder::new(b.num_rows());
                    for (&rn, &rg) in rns.iter().zip(rgs) {
                        assert_eq!(rg, rn / 20);
                        bb.append(rn % 2 == 0);
                    }
                    Ok(bb.finish_bit_buf())
                }),
            }),
    );
    let mut got_pairs = Vec::new();
    for b in &batches {
        let rns = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let rgs = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
        got_pairs.extend(rns.iter().copied().zip(rgs.iter().copied()));
    }
    assert_eq!(
        got_pairs,
        vec![(6, 0), (8, 0), (10, 0), (12, 0), (14, 0), (16, 0), (18, 0)]
    );
    assert_eq!(skips, vec![(1, SkipReason::LimitReached)]);
    assert_eq!(m.rows_emitted, 7);
    assert_eq!(m.rows_decoded, 20);
}

#[test]
fn virtual_filter_window_negative_offset_near_i64_max_and_i64_min() {
    use par1_format::errors::{ParquetErrorKind, Result};
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::schema::{IrField, IrSchema, IrType};
    use par1_ir::{IrBatch, IrColumn};

    use crate::adaptive::AdaptiveFeedback;
    use crate::decode::{
        FilterBinding, FilterRuntime, OutputPlan, Resident, RowBudget, RowGroupDecoder,
        RowGroupDecoderConfig, VirtualColumnPlan,
    };
    use crate::file::footer::RowGroupChunkCache;
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::filter::compile::ScanFilterPlan;
    use crate::filter::predicate::CompileContext;
    use crate::filter::{
        ColumnFilter, DynamicPredicateSource, FilterOrder, ScanFilter, ValuePredicate, col,
    };
    use crate::selection::RowSelection;
    use crate::settings::{Columns, SchemaOptions, VirtualColumn, VirtualColumnKind};
    use crate::value::ChunkOptions;

    let c0 = PrimitiveType::builder("a", PhysicalType::INT32)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap()
        .into();
    let root = GroupType::builder("root")
        .with_fields(vec![c0])
        .build()
        .unwrap();
    let schema_descr = Arc::new(SchemaDescriptor::new(root));
    let props = FileProperties::new(2, 12, None, None, None);
    let rgs =
        vec![RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(12)];
    let footer = ParquetFooter::from_decoded(
        Arc::new(DecodedFooter::new(props, schema_descr, rgs.into())),
        100,
    );
    let pf = ParquetFile::from_footer(footer, SchemaOptions::default()).unwrap();

    let rn_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "rn",
        IrType::Int64,
        false,
    )]));

    let run_virtual_decoder = |file_row_offset: i64,
                               col_offset: i64,
                               filter: ScanFilter,
                               binding: FilterBinding|
     -> Result<Vec<i64>> {
        let vcols = vec![VirtualColumn::row_number_with_offset("rn", col_offset)];
        let ctl = CompileContext {
            parquet_schema: pf.parquet_schema(),
            mapping: pf.leaf_mapping().mapping(),
            virtual_columns: &vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        let filter_plan_arg = vec![filter];
        let plan = Arc::new(ScanFilterPlan::compile(
            &ctl,
            &filter_plan_arg,
            FilterOrder::Fixed,
        )?);
        let mut rg_chunks = RowGroupChunkCache::new();
        let rt = FilterRuntime::new(
            plan,
            vec![false],
            Arc::from([binding]),
            pf.footer_view(),
            0,
            file_row_offset,
            &mut rg_chunks,
            &AdaptiveFeedback::default(),
        )?;
        let mut decoder = RowGroupDecoder::new(RowGroupDecoderConfig {
            row_group: 0,
            selection: RowSelection::all(12),
            output_plan: OutputPlan::new(
                Arc::clone(&rn_schema),
                0,
                Some(VirtualColumnPlan::for_test(
                    vec![VirtualColumnKind::RowNumber { offset: col_offset }],
                    vec![file_row_offset],
                )),
            ),
            columns: Arc::from([]),
            batch_size: 5,
            batch_bytes: 1024,
            window_rows: 5,
            options: ChunkOptions::default(),
            filters: Some(rt),
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            interval_boundaries: Vec::new(),
            dictionary_pruning: false,
            dict_filter_budget: 0,
        });
        let mut budget = RowBudget::default();
        let mut got = Vec::new();
        while let Some(step) = decoder.step_resident(Resident::no_leaves(), &mut budget, None) {
            let batch = step?;
            got.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        Ok(got)
    };

    // 1. Negative offset (-20) near `file_row_offset == i64::MAX - 2` across
    //    3 windows (rg_start = 0, 5, 10). Windows 1 & 2 would overflow if
    //    `file_row_offset + rg_start` were computed before adding `offset`.
    let base = i64::MAX - 22;
    let all_shifted: Vec<i64> = (0..12_i64).map(|i| base + i).collect();

    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            col("rn").eq(base + 11).into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        vec![base + 11]
    );
    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            col("rn").ne(base + 7).into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        all_shifted
            .iter()
            .copied()
            .filter(|&v| v != base + 7)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            col("rn").between(base + 3, base + 10).into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        all_shifted[3..=10].to_vec()
    );
    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            col("rn").is_in([base, base + 6, base + 11]).into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        vec![base, base + 6, base + 11]
    );
    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            col("rn").not_in([base + 1, base + 5, base + 10]).into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        all_shifted
            .iter()
            .copied()
            .filter(|v| ![base + 1, base + 5, base + 10].contains(v))
            .collect::<Vec<_>>()
    );

    // VirtualDynamic, VirtualColumn, and pure-virtual Batch at the same boundary.
    struct FixedDynPred(ValuePredicate);
    impl DynamicPredicateSource for FixedDynPred {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            crate::filter::PredicateSnapshot::new(1, Some(self.0.clone()))
        }
    }
    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            ScanFilter::dynamic(
                col("rn"),
                Arc::new(FixedDynPred(ValuePredicate::Range {
                    lower: Some((crate::filter::ScalarValue::Int64(base + 6), true)),
                    upper: None,
                }))
            ),
            FilterBinding::Virtual,
        )
        .unwrap(),
        all_shifted[6..].to_vec()
    );

    struct KeepOddShift(i64);
    impl ColumnFilter for KeepOddShift {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<par1_ir::BitBuf> {
            let vals = column.as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append((v - self.0) % 2 == 1);
            }
            Ok(bb.finish_bit_buf())
        }
    }
    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            ScanFilter::Column {
                column: col("rn"),
                filter: Arc::new(KeepOddShift(base)),
            },
            FilterBinding::Virtual,
        )
        .unwrap(),
        all_shifted
            .iter()
            .copied()
            .enumerate()
            .filter(|&(i, _)| i % 2 == 1)
            .map(|(_, v)| v)
            .collect::<Vec<_>>()
    );

    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            ScanFilter::Batch {
                columns: Columns::names(["rn"]),
                filter: Arc::new(move |b: &IrBatch| {
                    let vals = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                    let mut bb = BitBuilder::new(vals.len());
                    for &v in vals {
                        bb.append(v >= base + 9);
                    }
                    Ok(bb.finish_bit_buf())
                }),
            },
            FilterBinding::Batch {
                schema: Arc::clone(&rn_schema),
                col_indices: Vec::new(),
            },
        )
        .unwrap(),
        all_shifted[9..].to_vec()
    );

    // 2. Genuine overflow on window 1 (`offset = -5` -> row 8 overflows `i64::MAX`)
    //    fails cleanly with `ParquetErrorKind::General`.
    let err = run_virtual_decoder(
        i64::MAX - 2,
        -5,
        col("rn").ge(i64::MAX - 10).into(),
        FilterBinding::Virtual,
    )
    .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::General(_)));

    // 3. `offset = i64::MIN` across 3 windows verifies `i128` subtraction handles
    //    extreme `target - base` spans without overflowing `i64`.
    let min_all: Vec<i64> = (0..12_i64).map(|i| i64::MIN + i).collect();
    assert_eq!(
        run_virtual_decoder(
            0,
            i64::MIN,
            col("rn").eq(i64::MIN).into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        vec![i64::MIN]
    );
    assert!(
        run_virtual_decoder(
            0,
            i64::MIN,
            col("rn").eq(i64::MAX).into(),
            FilterBinding::Virtual,
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        run_virtual_decoder(
            0,
            i64::MIN,
            col("rn").is_in([i64::MIN, i64::MIN + 7, i64::MAX]).into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        vec![i64::MIN, i64::MIN + 7]
    );
    assert_eq!(
        run_virtual_decoder(
            0,
            i64::MIN,
            col("rn")
                .not_in([i64::MIN + 1, i64::MIN + 11, i64::MAX])
                .into(),
            FilterBinding::Virtual,
        )
        .unwrap(),
        min_all
            .iter()
            .copied()
            .filter(|v| *v != i64::MIN + 1 && *v != i64::MIN + 11)
            .collect::<Vec<_>>()
    );
}

#[test]
fn virtual_dynamic_plus_page_index_and_empty_bitmap_skip_reasons() {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::pred::{ValuePredicate, col, row_number};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::settings::{Columns, GroupRows, OpenOptions, PageIndexPolicy, Rows};
    use crate::{DynamicPredicateSource, ScanFilter};

    const PAGE_ROWS: usize = 64;
    const TOTAL_ROWS: usize = PAGE_ROWS * 4;

    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(0..TOTAL_ROWS as i64))],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        schema,
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(PAGE_ROWS)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    assert_eq!(
        pf.page_index()
            .unwrap()
            .offset_index(0, 0)
            .unwrap()
            .page_locations()
            .len(),
        4
    );

    struct FixedDyn(Option<ValuePredicate>);
    impl DynamicPredicateSource for FixedDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            crate::filter::PredicateSnapshot::new(1, self.0.clone())
        }
    }

    let collect_skips = |opts: ScanOptions| -> Vec<(usize, SkipReason)> {
        let mut scan = pf.scan(opts).unwrap();
        let mut skips = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(_) => panic!("expected RG to be skipped"),
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        skips
    };

    // 1. Static physical PageIndex survives page 0 (0..64), while VirtualDynamic
    //    narrows to 128..256 -> joint elimination reports DynamicFilterPruned.
    let skips = collect_skips(
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("id").lt(64_i64))
            .with_filter(ScanFilter::dynamic(
                row_number(),
                Arc::new(FixedDyn(Some(row_number().ge(128_i64).predicate))),
            )),
    );
    assert_eq!(skips, vec![(0, SkipReason::DynamicFilterPruned)]);

    // 2. Control: static physical PageIndex alone eliminates all pages
    //    (e.g. `id in [64..128)` is non-empty at RG stats `0..256`, while
    //    `id == 64` combined with static `row_number() >= 192` is eliminated
    //    statically without needing VirtualDynamic) -> PageIndexPruned.
    let skips = collect_skips(
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_filter(col("id").lt(64_i64))
            .with_filter(row_number().ge(192_i64))
            .with_filter(ScanFilter::dynamic(
                row_number(),
                Arc::new(FixedDyn(Some(row_number().ge(128_i64).predicate))),
            )),
    );
    assert_eq!(skips, vec![(0, SkipReason::PageIndexPruned)]);

    // 3. Unverified all-zero bitmap + static virtual selection -> Empty (not StatsPruned).
    let unverified_zeros = par1_ir::BitBuf::try_new(
        par1_ir::RawBuf::from_vec(vec![0u8; TOTAL_ROWS.div_ceil(8)]),
        0,
        TOTAL_ROWS,
    )
    .unwrap();
    assert!(unverified_zeros.known_set_count().is_none());
    let skips = collect_skips(
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_rows(
                Rows::builder()
                    .row_group(0, GroupRows::mask(unverified_zeros.clone()))
                    .build(),
            )
            .with_filter(row_number().ge(128_i64)),
    );
    assert_eq!(skips, vec![(0, SkipReason::Empty)]);

    // 4. Unverified all-zero bitmap + dynamic virtual selection -> Empty (not DynamicFilterPruned).
    let skips = collect_skips(
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_rows(
                Rows::builder()
                    .row_group(0, GroupRows::mask(unverified_zeros))
                    .build(),
            )
            .with_filter(ScanFilter::dynamic(
                row_number(),
                Arc::new(FixedDyn(Some(row_number().ge(128_i64).predicate))),
            )),
    );
    assert_eq!(skips, vec![(0, SkipReason::Empty)]);
}

#[test]
fn filter_first_virtual_prepass_skips_physical_filter_io_and_respects_fixed_order() {
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::pred::{col, row_number};
    use par1_ir::{IrColumn, IrType};

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::settings::{Columns, FetchPolicy, OpenOptions, PageIndexPolicy, PruningOptions};
    use crate::{ColumnFilter, FilterOrder, RangeKind, Result, ScanFilter};

    const PAGE_ROWS: usize = 64;
    const TOTAL_ROWS: usize = PAGE_ROWS * 4;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..TOTAL_ROWS as i64)),
            Arc::new(StringArray::from_iter_values(
                (0..TOTAL_ROWS).map(|i| format!("{i:04}_payload_bytes")),
            )),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        schema,
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(PAGE_ROWS)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();

    let run_recording = |opts: ScanOptions| -> (usize, BTreeSet<u32>, BTreeSet<u32>) {
        let mut scan = pf.scan(opts).unwrap();
        let mut reqs = Vec::new();
        let mut k_pages = BTreeSet::new();
        let mut payload_pages = BTreeSet::new();
        let mut rows = 0usize;
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => rows += b.num_rows(),
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        if matches!(
                            req.kind,
                            RangeKind::DataPage
                                | RangeKind::ColumnChunk
                                | RangeKind::DictionaryPage
                        ) {
                            let page = req.page.expect("sparse page ordinal");
                            if req.column == Some(0) {
                                k_pages.insert(page);
                            } else if req.column == Some(1) {
                                payload_pages.insert(page);
                            }
                        }
                        scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::Finished => break,
            }
        }
        (rows, k_pages, payload_pages)
    };

    struct Hook {
        tag: &'static str,
        keep: fn(i64) -> bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    }
    impl ColumnFilter for Hook {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<par1_ir::BitBuf> {
            self.log.lock().unwrap().push(self.tag);
            let vals = column.as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append((self.keep)(v));
            }
            Ok(bb.finish_bit_buf())
        }
    }

    // 1. Adaptive + FilterFirst: physical filter registered FIRST, residual virtual
    //    ScanFilter::Column registered SECOND (keeping only page 2: rows 140..150).
    //    Zero-I/O virtual prepass runs first and avoids fetching physical `k` pages 0, 1, 3.
    let log = Arc::new(Mutex::new(Vec::new()));
    let (rows, k_pages, payload_pages) = run_recording(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_filter_order(FilterOrder::Adaptive)
            .with_prefetch_bytes(0)
            .with_filter(ScanFilter::Column {
                column: col("k"),
                filter: Arc::new(Hook {
                    tag: "phys",
                    keep: |v| v % 2 == 0,
                    log: Arc::clone(&log),
                }),
            })
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(Hook {
                    tag: "virt",
                    keep: |r| (140..150).contains(&r),
                    log: Arc::clone(&log),
                }),
            }),
    );
    assert_eq!(rows, 5);
    assert_eq!(k_pages, BTreeSet::from([2]));
    assert_eq!(payload_pages, BTreeSet::from([2]));
    assert_eq!(
        log.lock().unwrap().iter().filter(|&&t| t == "phys").count(),
        1,
        "physical filter callback runs only on the single surviving window"
    );

    // 2. Adaptive + FilterFirst + DECODE_ONLY: static VirtualPred folds into the
    //    row-group selection directly and skips physical `k` pages 0, 1, 3 completely.
    let (rows, k_pages, payload_pages) = run_recording(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_filter_order(FilterOrder::Adaptive)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_prefetch_bytes(0)
            .with_filter(col("k").ge(0_i64))
            .with_filter(row_number().between(140_i64, 149_i64)),
    );
    assert_eq!(rows, 10);
    assert_eq!(k_pages, BTreeSet::from([2]));
    assert_eq!(payload_pages, BTreeSet::from([2]));

    // 3. FilterOrder::Fixed: physical callback registered BEFORE virtual callback
    //    must execute in registration order (no reordering).
    let fixed_log = Arc::new(Mutex::new(Vec::new()));
    let (rows, k_pages, payload_pages) = run_recording(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_filter_order(FilterOrder::Fixed)
            .with_prefetch_bytes(0)
            .with_filter(ScanFilter::Column {
                column: col("k"),
                filter: Arc::new(Hook {
                    tag: "phys",
                    keep: |_| true,
                    log: Arc::clone(&fixed_log),
                }),
            })
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(Hook {
                    tag: "virt",
                    keep: |_| false,
                    log: Arc::clone(&fixed_log),
                }),
            }),
    );
    assert_eq!(rows, 0);
    assert_eq!(k_pages.len(), 4);
    assert!(payload_pages.is_empty());
    let trace = fixed_log.lock().unwrap();
    assert_eq!(trace.first().copied(), Some("phys"));
    assert_eq!(trace.get(1).copied(), Some("virt"));

    // 4. FilterOrder::Fixed: leading virtual callback registered BEFORE physical
    //    callback drops all rows in prepass with ZERO physical filter or payload I/O.
    let fixed_virt_first_log = Arc::new(Mutex::new(Vec::new()));
    let (rows, k_pages, payload_pages) = run_recording(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_filter_order(FilterOrder::Fixed)
            .with_prefetch_bytes(0)
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(Hook {
                    tag: "virt",
                    keep: |_| false,
                    log: Arc::clone(&fixed_virt_first_log),
                }),
            })
            .with_filter(ScanFilter::Column {
                column: col("k"),
                filter: Arc::new(Hook {
                    tag: "phys",
                    keep: |_| true,
                    log: Arc::clone(&fixed_virt_first_log),
                }),
            }),
    );
    assert_eq!(rows, 0);
    assert!(k_pages.is_empty());
    assert!(payload_pages.is_empty());
    assert!(
        fixed_virt_first_log
            .lock()
            .unwrap()
            .iter()
            .all(|&t| t == "virt")
    );
}

#[test]
fn decode_only_prunes_virtual_pred_and_virtual_dynamic_without_physical_stats() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::pred::{col, row_group_index, row_number};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{DynamicPredicateSource, ScalarValue, ScanFilter, ValuePredicate};
    use crate::settings::{
        Columns, FooterMode, GroupRows, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
    };

    struct MutableDyn {
        generation: AtomicU64,
        pred: Mutex<Option<ValuePredicate>>,
    }

    impl MutableDyn {
        fn new(pred: Option<ValuePredicate>) -> Arc<Self> {
            Arc::new(Self {
                generation: AtomicU64::new(0),
                pred: Mutex::new(pred),
            })
        }
    }

    impl DynamicPredicateSource for MutableDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            let pred = self.pred.lock().unwrap();
            crate::filter::PredicateSnapshot::new(
                self.generation.load(Ordering::Acquire),
                pred.clone(),
            )
        }

        fn generation(&self) -> u64 {
            self.generation.load(Ordering::Acquire)
        }
    }

    // 3 row groups of 10 rows each:
    // RG 0: id 0..10,  k 0..100
    // RG 1: id 10..20, k 100..200
    // RG 2: id 20..30, k 200..300
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(10))
            .with_statistics(StatisticsLevel::Chunk),
    )
    .unwrap();
    for rg in 0..3i64 {
        let ids: Vec<i64> = (0..10).map(|i| rg * 10 + i).collect();
        let ks: Vec<i64> = ids.iter().map(|&id| id * 10).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(ks)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(out);
    let open_lazy = || {
        ParquetFile::open(
            &file_bytes,
            OpenOptions::new()
                .with_footer_mode(FooterMode::Lazy)
                .with_page_index(PageIndexPolicy::Skip),
        )
        .unwrap()
    };
    let drive = |scan: &mut super::ParquetScan| -> (Vec<i64>, Vec<(usize, SkipReason)>) {
        let mut ids = Vec::new();
        let mut skips = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        let slice =
                            file_bytes.slice(req.range.start as usize..req.range.end as usize);
                        scan.complete(req.id, slice).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        (ids, skips)
    };

    // 1. DECODE_ONLY + static VirtualPred: excludes RG 0 and RG 2 with StatsPruned,
    //    narrowing planned_row_range() and decoding 0 chunks for excluded RGs.
    let pf_static = open_lazy();
    let mut scan_static = pf_static
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(row_number().between(12_i64, 17_i64)),
        )
        .unwrap();
    assert_eq!(scan_static.planned_row_range().unwrap(), Some(12..18));
    assert_eq!(pf_static.footer().decoded_chunk_count(), Some(0));
    let (ids, skips) = drive(&mut scan_static);
    assert_eq!(ids, vec![12, 13, 14, 15, 16, 17]);
    assert_eq!(
        skips,
        vec![(0, SkipReason::StatsPruned), (2, SkipReason::StatsPruned)]
    );
    // Only RG 1's `id` chunk decoded; excluded RG 0 and RG 2 decoded 0 chunks.
    assert_eq!(pf_static.footer().decoded_chunk_count(), Some(1));

    // 2. DECODE_ONLY + VirtualDynamic: excludes RG 0 and RG 1 with DynamicFilterPruned,
    //    narrowing planned_row_range() and decoding 0 chunks for excluded RGs.
    let pf_dyn = open_lazy();
    let dyn_rn = MutableDyn::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int64(22), true)),
        upper: Some((ScalarValue::Int64(26), true)),
    }));
    let mut scan_dyn = pf_dyn
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(ScanFilter::dynamic(
                    row_number(),
                    dyn_rn as Arc<dyn DynamicPredicateSource>,
                )),
        )
        .unwrap();
    assert_eq!(scan_dyn.planned_row_range().unwrap(), Some(22..27));
    assert_eq!(pf_dyn.footer().decoded_chunk_count(), Some(0));
    let (ids, skips) = drive(&mut scan_dyn);
    assert_eq!(ids, vec![22, 23, 24, 25, 26]);
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::DynamicFilterPruned),
            (1, SkipReason::DynamicFilterPruned),
        ]
    );
    assert_eq!(pf_dyn.footer().decoded_chunk_count(), Some(1));

    // 3. DECODE_ONLY + virtual + physical predicate: virtual prunes RG 0 with 0 chunk
    //    decodes, while physical stats do NOT prune RG 1 (it decodes and reports FilteredOut).
    let pf_mix = open_lazy();
    let mut scan_mix = pf_mix
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(row_group_index().is_in([1_i64, 2_i64]))
                .with_filter(col("k").ge(200_i64)),
        )
        .unwrap();
    // RG 0 excluded by virtual predicate, RG 1 kept (physical stats disabled).
    assert_eq!(scan_mix.planned_row_range().unwrap(), Some(10..30));
    assert_eq!(pf_mix.footer().decoded_chunk_count(), Some(0));
    let (ids, skips) = drive(&mut scan_mix);
    assert_eq!(ids, (20..30_i64).collect::<Vec<_>>());
    assert_eq!(
        skips,
        vec![(0, SkipReason::StatsPruned), (1, SkipReason::FilteredOut)]
    );

    // 4. DECODE_ONLY + unverified all-false bitmap selection intersected with static
    //    VirtualPred still reports SkipReason::Empty rather than StatsPruned.
    let pf_empty = open_lazy();
    let empty_bits =
        par1_ir::BitBuf::try_new(par1_ir::RawBuf::from_vec(vec![0u8; 2]), 0, 10).unwrap();
    assert!(empty_bits.known_set_count().is_none());
    let mut scan_empty = pf_empty
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_rows(
                    Rows::builder()
                        .row_group(0, GroupRows::mask(empty_bits))
                        .row_group(1, 0..3)
                        .build(),
                )
                .with_filter(row_number().between(5_i64, 19_i64)),
        )
        .unwrap();
    let (ids, skips) = drive(&mut scan_empty);
    assert_eq!(ids, vec![10, 11, 12]);
    assert_eq!(skips, vec![(0, SkipReason::Empty)]);
}

#[test]
fn decode_only_with_bloom_filters_skips_virtually_excluded_future_rgs() {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{BloomFilterOptions, ParquetWriter, WriteOptions};
    use par1_format::metadata::DecodedFooter;
    use par1_ir::pred::{col, row_group_index, row_number};

    use super::{ScanOptions, ScanPoll};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::filter::{DynamicPredicateSource, ScalarValue, ScanFilter, ValuePredicate};
    use crate::io::IoHints;
    use crate::settings::{
        Columns, FooterMode, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
    };

    struct StaticDyn(ValuePredicate);
    impl DynamicPredicateSource for StaticDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            crate::filter::PredicateSnapshot::new(1, Some(self.0.clone()))
        }
    }

    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(8))
            .with_bloom_filter(Some(BloomFilterOptions::new())),
    )
    .unwrap();
    for _ in 0..3 {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![
                0, 10, 20, 40, 60, 80, 90, 100,
            ]))],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(out);
    let open_lazy = || {
        ParquetFile::open(
            &file_bytes,
            OpenOptions::new()
                .with_footer_mode(FooterMode::Lazy)
                .with_page_index(PageIndexPolicy::Skip),
        )
        .unwrap()
    };

    let pruning = PruningOptions {
        bloom_filters: true,
        ..PruningOptions::DECODE_ONLY
    };
    assert!(!pruning.row_group_stats && pruning.bloom_filters);

    // 1a. Static VirtualPred excludes future RGs 1 & 2: zero bloom requests and
    //     zero lazy column-chunk decodes for future RGs.
    let pf_rg0 = open_lazy();
    let mut scan_rg0 = pf_rg0
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_pruning(pruning)
                .with_filter(col("k").eq(51_i64))
                .with_filter(row_group_index().eq(0_i64))
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();
    assert!(matches!(scan_rg0.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs_rg0 = Vec::new();
    scan_rg0.drain_requests(&mut reqs_rg0);
    let rgs_rg0: Vec<Option<u32>> = reqs_rg0.iter().map(|r| r.row_group).collect();
    assert_eq!(rgs_rg0, vec![Some(0)]);
    assert_eq!(pf_rg0.footer().decoded_chunk_count(), Some(1));

    // 1b. Static VirtualPred excludes future RG 1 while RG 2 survives: bloom
    //     lookahead batches RG 0 & RG 2 and issues zero bloom requests for RG 1.
    let pf_static = open_lazy();
    let mut scan_static = pf_static
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_pruning(pruning)
                .with_filter(col("k").eq(51_i64))
                .with_filter(row_group_index().is_in([0_i64, 2_i64]))
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();
    assert!(matches!(
        scan_static.poll_batch().unwrap(),
        ScanPoll::NeedIo
    ));
    let mut reqs = Vec::new();
    scan_static.drain_requests(&mut reqs);
    let rgs: Vec<Option<u32>> = reqs.iter().map(|r| r.row_group).collect();
    assert!(
        rgs.contains(&Some(0)) && rgs.contains(&Some(2)),
        "expected bloom lookahead on surviving RG 0 and RG 2, got {rgs:?}"
    );
    assert!(
        !rgs.contains(&Some(1)),
        "virtually excluded RG 1 must not request a bloom filter, got {rgs:?}"
    );
    // RG 0 decoded once (rg_chunks), excluded RG 1 decoded 0 times, surviving
    // lookahead RG 2 decoded in target discovery + BloomFilterLoader.
    assert_eq!(pf_static.footer().decoded_chunk_count(), Some(3));

    // 2. VirtualDynamic excludes future RG 1 & RG 2: only RG 0 requests a bloom filter.
    let pf_dyn = open_lazy();
    let dyn_rn = Arc::new(StaticDyn(ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Int64(8), false)),
    }));
    let mut scan_dyn = pf_dyn
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_pruning(pruning)
                .with_filter(col("k").eq(51_i64))
                .with_filter(ScanFilter::dynamic(row_number(), dyn_rn))
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();
    assert!(matches!(scan_dyn.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut dyn_reqs = Vec::new();
    scan_dyn.drain_requests(&mut dyn_reqs);
    let dyn_rgs: Vec<Option<u32>> = dyn_reqs.iter().map(|r| r.row_group).collect();
    assert_eq!(dyn_rgs, vec![Some(0)]);
    assert_eq!(pf_dyn.footer().decoded_chunk_count(), Some(1));

    // 3. Corrupt future RG under row_group_stats=false + bloom_filters=true stays
    //    non-fatal during speculative lookahead on RG 0.
    let base_decoded = open_lazy().footer().materialize().unwrap();
    let mut bad_rgs: Vec<_> = base_decoded.row_groups().to_vec();
    bad_rgs[1] = bad_rgs[1].clone().with_num_rows(-1);
    let bad_footer = ParquetFooter::from_decoded(
        Arc::new(DecodedFooter::new(
            base_decoded.properties().clone(),
            Arc::clone(base_decoded.schema_ptr()),
            bad_rgs.into(),
        )),
        file_bytes.len() as u64,
    );
    let bad_pf = ParquetFile::from_footer(bad_footer, Default::default()).unwrap();
    let mut bad_scan = bad_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_pruning(pruning)
                .with_rows(
                    Rows::builder()
                        .row_group(0, ..)
                        .row_group_unfiltered(2, ..)
                        .build(),
                )
                .with_filter(col("k").eq(40_i64))
                .with_filter(row_number().ge(0_i64))
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();
    assert!(bad_scan.set_row_group_filter_enabled(2, true));
    assert!(matches!(bad_scan.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut bad_reqs = Vec::new();
    bad_scan.drain_requests(&mut bad_reqs);
    let bad_req_rgs: Vec<Option<u32>> = bad_reqs.iter().map(|r| r.row_group).collect();
    assert_eq!(bad_req_rgs, vec![Some(0)]);
}

#[test]
fn decode_only_opaque_virtual_callbacks_preserve_order() {
    use std::sync::{Arc, Mutex};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};
    use par1_format::errors::Result;
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::pred::{col, row_group_index, row_number};
    use par1_ir::schema::IrType;
    use par1_ir::{BitBuf, IrBatch, IrColumn};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{BatchFilter, ColumnFilter, FilterOrder, ScanFilter};
    use crate::settings::{Columns, OpenOptions, PruningOptions, VirtualColumn};

    struct LogColHook {
        tag: &'static str,
        keep: fn(i64) -> bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl ColumnFilter for LogColHook {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<BitBuf> {
            self.log.lock().unwrap().push(self.tag);
            let vals = column.as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append((self.keep)(v));
            }
            Ok(bb.finish_bit_buf())
        }
    }

    struct LogBatchHook {
        tag: &'static str,
        keep_col_idx: usize,
        keep: fn(i64) -> bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl BatchFilter for LogBatchHook {
        fn filter(&self, batch: &IrBatch) -> Result<BitBuf> {
            self.log.lock().unwrap().push(self.tag);
            let vals = batch
                .column(self.keep_col_idx)
                .unwrap()
                .as_scalar_slice::<i64>()
                .unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append((self.keep)(v));
            }
            Ok(bb.finish_bit_buf())
        }
    }

    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(8)),
    )
    .unwrap();
    for rg in 0..2i64 {
        let ks: Vec<i64> = (0..8).map(|i| rg * 8 + i).collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ks))])
            .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(out);
    let pf = ParquetFile::open(&file_bytes, OpenOptions::default()).unwrap();

    let drive = |opts: ScanOptions| -> (Vec<i64>, Vec<(usize, SkipReason)>) {
        let mut scan = pf.scan(opts).unwrap();
        let mut out_vals = Vec::new();
        let mut skips = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    out_vals
                        .extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        let slice =
                            file_bytes.slice(req.range.start as usize..req.range.end as usize);
                        scan.complete(req.id, slice).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        (out_vals, skips)
    };

    // 1. DECODE_ONLY + FilterOrder::Fixed: physical Column -> virtual Column -> virtual Batch
    //    executes strictly in registration order on surviving RG 1, while static VirtualPred
    //    still prunes RG 0 with StatsPruned before any callback runs.
    let fixed_log = Arc::new(Mutex::new(Vec::new()));
    let (vals, skips) = drive(
        ScanOptions::new()
            .with_columns(Columns::names(["k"]))
            .with_virtual_column(VirtualColumn::row_number("rn"))
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter_order(FilterOrder::Fixed)
            .with_filter(row_group_index().eq(1_i64))
            .with_filter(ScanFilter::Column {
                column: col("k"),
                filter: Arc::new(LogColHook {
                    tag: "phys",
                    keep: |v| v % 2 == 0,
                    log: Arc::clone(&fixed_log),
                }),
            })
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(LogColHook {
                    tag: "virt_col",
                    keep: |r| r >= 10,
                    log: Arc::clone(&fixed_log),
                }),
            })
            .with_filter(ScanFilter::Batch {
                columns: Columns::names(["rn"]),
                filter: Arc::new(LogBatchHook {
                    tag: "virt_batch",
                    keep_col_idx: 0,
                    keep: |r| r <= 14,
                    log: Arc::clone(&fixed_log),
                }),
            }),
    );
    assert_eq!(vals, vec![10, 12, 14]);
    assert_eq!(skips, vec![(0, SkipReason::StatsPruned)]);
    assert_eq!(
        *fixed_log.lock().unwrap(),
        vec!["phys", "virt_col", "virt_batch"]
    );

    // 2. DECODE_ONLY + FilterOrder::Adaptive: opaque virtual Column registered after
    //    physical Column still ranks ahead (Tier 1 vs Tier 6) and drops all rows before
    //    the physical callback runs.
    let adaptive_log = Arc::new(Mutex::new(Vec::new()));
    let (vals, skips) = drive(
        ScanOptions::new()
            .with_columns(Columns::names(["k"]))
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter_order(FilterOrder::Adaptive)
            .with_filter(ScanFilter::Column {
                column: col("k"),
                filter: Arc::new(LogColHook {
                    tag: "phys",
                    keep: |_| true,
                    log: Arc::clone(&adaptive_log),
                }),
            })
            .with_filter(ScanFilter::Column {
                column: row_number(),
                filter: Arc::new(LogColHook {
                    tag: "virt_col",
                    keep: |_| false,
                    log: Arc::clone(&adaptive_log),
                }),
            }),
    );
    assert!(vals.is_empty());
    assert_eq!(
        skips,
        vec![(0, SkipReason::FilteredOut), (1, SkipReason::FilteredOut)]
    );
    assert_eq!(*adaptive_log.lock().unwrap(), vec!["virt_col", "virt_col"]);
}
