//! Native virtual-column materialization, pooling, metrics, and offset tests.

use super::*;

#[test]
fn virtual_columns_native_validation_and_coordinate_bounds() {
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::schema::{IrField, IrSchema, IrType};

    use super::ScanOptions;
    use crate::decode::{
        OutputPlan, Resident, RowBudget, RowGroupDecoder, RowGroupDecoderConfig, VirtualColumnPlan,
    };
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::selection::RowSelection;
    use crate::settings::{Columns, Rows, SchemaOptions, VirtualColumn, VirtualColumnKind};
    use crate::value::ChunkOptions;

    let make_file = |rg_row_counts: &[i64]| {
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
            .fold(0i64, |acc, &n| acc.saturating_add(n));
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

    // 1. Mismatched IrType on RowNumber and RowGroupIndex -> InvalidInput,
    //    and public VirtualColumn accessors report field & offset accurately.
    let rn_default = VirtualColumn::row_number("rn");
    assert_eq!(rn_default.field().name(), "rn");
    assert_eq!(*rn_default.field().data_type(), IrType::Int64);
    assert_eq!(rn_default.row_number_offset(), Some(0));
    let rn_shifted = VirtualColumn::row_number_with_offset("row_id", 42);
    assert_eq!(rn_shifted.field().name(), "row_id");
    assert_eq!(*rn_shifted.field().data_type(), IrType::Int64);
    assert_eq!(rn_shifted.row_number_offset(), Some(42));
    let rg_default = VirtualColumn::row_group_index("rg");
    assert_eq!(rg_default.field().name(), "rg");
    assert_eq!(*rg_default.field().data_type(), IrType::Int64);
    assert_eq!(rg_default.row_number_offset(), None);

    let small = make_file(&[10, 20]);
    for invalid in [
        VirtualColumn::RowNumber {
            field: IrField::new("rn", IrType::Int32, false),
            offset: 0,
        },
        VirtualColumn::RowNumber {
            field: IrField::new("rn", IrType::UInt64, false),
            offset: 100,
        },
        VirtualColumn::RowNumber {
            field: IrField::new("rn", IrType::Utf8, true),
            offset: -1,
        },
        VirtualColumn::RowGroupIndex {
            field: IrField::new("rg", IrType::Int32, false),
        },
        VirtualColumn::RowGroupIndex {
            field: IrField::new("rg", IrType::UInt64, false),
        },
        VirtualColumn::RowGroupIndex {
            field: IrField::new("rg", IrType::UInt32, false),
        },
        VirtualColumn::RowGroupIndex {
            field: IrField::new("rg", IrType::Utf8, true),
        },
    ] {
        let err = small
            .scan(ScanOptions::new().with_virtual_columns(vec![invalid]))
            .unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
    }

    // 2. Cumulative file row offsets overflowing i64::MAX fail when RowNumber
    //    is requested on the overflowing RG, while RowGroupIndex-only or a plan
    //    restricted to non-overflowing RGs succeeds.
    let overflow_file = make_file(&[i64::MAX - 5, 10]);
    let err = overflow_file
        .scan(ScanOptions::new().with_virtual_columns(vec![VirtualColumn::row_number("rn")]))
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "expected General error on i64 overflow, got {err:?}"
    );
    assert!(
        overflow_file
            .scan(
                ScanOptions::new()
                    .with_rows(Rows::row_group(0))
                    .with_virtual_columns(vec![VirtualColumn::row_number("rn")]),
            )
            .is_ok()
    );
    assert!(
        overflow_file
            .scan(
                ScanOptions::new().with_virtual_columns(vec![VirtualColumn::row_group_index("rg")]),
            )
            .is_ok()
    );

    // 3. Exact i64::MAX boundary: RG 0 has i64::MAX rows, RG 1 has 1 row ->
    //    row 0 of RG 1 is i64::MAX (valid); adding a 2nd row overflows.
    let exact_max = make_file(&[i64::MAX, 1]);
    assert!(
        exact_max
            .scan(ScanOptions::new().with_virtual_columns(vec![VirtualColumn::row_number("rn")]))
            .is_ok()
    );
    let past_max = make_file(&[i64::MAX, 2]);
    assert!(
        past_max
            .scan(ScanOptions::new().with_virtual_columns(vec![VirtualColumn::row_number("rn")]))
            .is_err()
    );
    let past_offset = make_file(&[i64::MAX, 1, 1]);
    assert!(
        past_offset
            .scan(ScanOptions::new().with_virtual_columns(vec![VirtualColumn::row_number("rn")]))
            .is_err()
    );

    // 3b. Starting offset boundaries (positive near i64::MAX, negative down to
    //     i64::MIN, trailing/unplanned RGs, multiple RowNumber columns, and
    //     VirtualColumnPlan::row_group_row_bounds / kinds helpers).
    //     `small` has [10, 20] = 30 rows total.
    assert!(
        small
            .scan(ScanOptions::new().with_virtual_columns(vec![
                VirtualColumn::row_number_with_offset("rn", i64::MAX - 29,)
            ]),)
            .is_ok()
    );
    let err =
        small
            .scan(ScanOptions::new().with_virtual_columns(vec![
                VirtualColumn::row_number_with_offset("rn", i64::MAX - 28),
            ]))
            .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "expected General error on offset overflow, got {err:?}"
    );
    // Restricting the plan to RG 0 (10 rows) allows offset up to i64::MAX - 9.
    assert!(
        small
            .scan(
                ScanOptions::new()
                    .with_rows(Rows::row_group(0))
                    .with_virtual_columns(vec![VirtualColumn::row_number_with_offset(
                        "rn",
                        i64::MAX - 9,
                    )]),
            )
            .is_ok()
    );
    // Trailing 0-row RG after RG 0 ends at i64::MAX does not spuriously fail.
    let trailing_empty = make_file(&[10, 0]);
    assert!(
        trailing_empty
            .scan(ScanOptions::new().with_virtual_columns(vec![
                VirtualColumn::row_number_with_offset("rn", i64::MAX - 9,)
            ]),)
            .is_ok()
    );
    // Unplanned middle RG + planned trailing 0-row RG does not spuriously fail.
    let skipped_mid_trailing_empty = make_file(&[10, 100, 0]);
    assert!(
        skipped_mid_trailing_empty
            .scan(
                ScanOptions::new()
                    .with_rows(Rows::row_groups([0, 2]))
                    .with_virtual_columns(vec![VirtualColumn::row_number_with_offset(
                        "rn",
                        i64::MAX - 9,
                    )]),
            )
            .is_ok()
    );
    // All-empty RGs accept i64::MAX offset without failing.
    assert!(
        make_file(&[0, 0])
            .scan(
                ScanOptions::new().with_virtual_columns(vec![
                    VirtualColumn::row_number_with_offset("rn", i64::MAX,)
                ]),
            )
            .is_ok()
    );
    // Negative offsets work down to i64::MIN and can keep shifted rows in range.
    assert!(
        small
            .scan(
                ScanOptions::new().with_virtual_columns(vec![
                    VirtualColumn::row_number_with_offset("rn", i64::MIN,)
                ]),
            )
            .is_ok()
    );
    assert!(
        overflow_file
            .scan(
                ScanOptions::new()
                    .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("rn", -5)]),
            )
            .is_ok()
    );
    assert!(
        overflow_file
            .scan(
                ScanOptions::new()
                    .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("rn", -3)]),
            )
            .is_err()
    );
    // Multiple RowNumber columns with distinct offsets validate against the max offset.
    assert!(
        small
            .scan(ScanOptions::new().with_virtual_columns(vec![
                VirtualColumn::row_number("rn0"),
                VirtualColumn::row_number_with_offset("rn_neg", -100),
                VirtualColumn::row_number_with_offset("rn_hi", i64::MAX - 29),
            ]))
            .is_ok()
    );
    assert!(
        small
            .scan(ScanOptions::new().with_virtual_columns(vec![
                VirtualColumn::row_number("rn0"),
                VirtualColumn::row_number_with_offset("rn_neg", -100),
                VirtualColumn::row_number_with_offset("rn_hi", i64::MAX - 28),
            ]))
            .is_err()
    );

    // Direct checks on VirtualColumnPlan::kinds() and row_group_row_bounds().
    let plan = VirtualColumnPlan::build(
        &[
            VirtualColumn::row_number_with_offset("rn_a", 100),
            VirtualColumn::row_group_index("rg"),
            VirtualColumn::row_number_with_offset("rn_b", -5),
        ],
        small.footer_view(),
        [(0, Some(9)), (1, Some(19))],
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        plan.kinds(),
        &[
            VirtualColumnKind::RowNumber { offset: 100 },
            VirtualColumnKind::RowGroupIndex,
            VirtualColumnKind::RowNumber { offset: -5 },
        ]
    );
    assert_eq!(plan.row_bytes(), 24);
    assert_eq!(plan.row_group_row_bounds(0, 10, 100), Some((100, 109)));
    assert_eq!(plan.row_group_row_bounds(1, 20, 100), Some((110, 129)));
    assert_eq!(plan.row_group_row_bounds(0, 10, -5), Some((-5, 4)));
    assert_eq!(plan.row_group_row_bounds(1, 20, -5), Some((5, 24)));
    assert_eq!(
        plan.row_group_row_bounds(0, 1, i64::MAX),
        Some((i64::MAX, i64::MAX))
    );
    assert_eq!(plan.row_group_row_bounds(0, 2, i64::MAX), None);
    assert_eq!(plan.row_group_row_bounds(1, 1, i64::MAX - 9), None);
    assert_eq!(plan.row_group_row_bounds(0, 0, 100), None);
    assert_eq!(plan.row_group_row_bounds(0, -1, 100), None);
    assert_eq!(plan.row_group_row_bounds(2, 10, 0), None);
    let rg_only_plan = VirtualColumnPlan::build(
        &[VirtualColumn::row_group_index("rg")],
        small.footer_view(),
        [(0, Some(9)), (1, Some(19))],
    )
    .unwrap()
    .unwrap();
    assert_eq!(rg_only_plan.kinds(), &[VirtualColumnKind::RowGroupIndex]);
    assert_eq!(rg_only_plan.row_bytes(), 8);
    assert_eq!(rg_only_plan.row_group_row_bounds(0, 10, 0), None);

    // 4. Corrupt negative row-group num_rows fails when RowNumber is requested.
    let negative_rg = make_file(&[-1]);
    let err = negative_rg
        .scan(ScanOptions::new().with_virtual_columns(vec![VirtualColumn::row_number("rn")]))
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "expected General error on negative num_rows, got {err:?}"
    );

    // 5. Empty plan (`Rows::none()`, empty `Rows::range`, and 0-RG file) still
    //    succeeds and exposes the extended schema with virtual columns.
    for scan in [
        small
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_rows(Rows::none())
                    .with_virtual_columns(vec![
                        VirtualColumn::row_number("rn"),
                        VirtualColumn::row_group_index("rg"),
                    ]),
            )
            .unwrap(),
        small
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_rows(Rows::range(100..200))
                    .with_virtual_columns(vec![
                        VirtualColumn::row_number("rn"),
                        VirtualColumn::row_group_index("rg"),
                    ]),
            )
            .unwrap(),
        make_file(&[])
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_virtual_columns(vec![
                        VirtualColumn::row_number("rn"),
                        VirtualColumn::row_group_index("rg"),
                    ]),
            )
            .unwrap(),
    ] {
        assert_eq!(scan.schema().fields().len(), 2);
        assert_eq!(scan.schema().fields()[0].name(), "rn");
        assert_eq!(scan.schema().fields()[1].name(), "rg");
    }

    // 6. Direct RowGroupDecoder materialization right up to i64::MAX (both All
    //    and Mask selections, with positive and negative offsets), empty windows
    //    at overflowing offsets, and RowGroupIndex Int64 > i32::MAX / > i64::MAX.
    let rn_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "rn",
        IrType::Int64,
        false,
    )]));
    for (file_offset, col_offset, expected_all, expected_mask) in [
        (
            i64::MAX - 2,
            0i64,
            vec![i64::MAX - 2, i64::MAX - 1, i64::MAX],
            vec![i64::MAX - 2, i64::MAX],
        ),
        (
            10i64,
            i64::MAX - 12,
            vec![i64::MAX - 2, i64::MAX - 1, i64::MAX],
            vec![i64::MAX - 2, i64::MAX],
        ),
        (
            0i64,
            i64::MIN,
            vec![i64::MIN, i64::MIN + 1, i64::MIN + 2],
            vec![i64::MIN, i64::MIN + 2],
        ),
        (
            i64::MAX - 1,
            -5i64,
            vec![i64::MAX - 6, i64::MAX - 5, i64::MAX - 4],
            vec![i64::MAX - 6, i64::MAX - 4],
        ),
    ] {
        for sel in [
            RowSelection::all(3),
            RowSelection::from_ranges(3, [0..1, 2..3]),
        ] {
            let want = if sel.selects_all() {
                expected_all.clone()
            } else {
                expected_mask.clone()
            };
            let mut decoder = RowGroupDecoder::new(RowGroupDecoderConfig {
                row_group: 0,
                selection: sel,
                output_plan: OutputPlan::new(
                    Arc::clone(&rn_schema),
                    0,
                    Some(VirtualColumnPlan::for_test(
                        vec![VirtualColumnKind::RowNumber { offset: col_offset }],
                        vec![file_offset],
                    )),
                ),
                columns: Arc::from([]),
                batch_size: 8,
                batch_bytes: 1024,
                window_rows: 8,
                options: ChunkOptions::default(),
                filters: None,
                leaf_page_indexes: Vec::new(),
                payload_page_indexes: Vec::new(),
                interval_boundaries: Vec::new(),
                dictionary_pruning: false,
                dict_filter_budget: 0,
            });
            let mut budget = RowBudget::default();
            let batch = decoder
                .step_resident(Resident::no_leaves(), &mut budget, None)
                .unwrap()
                .unwrap();
            let got = batch
                .column(0)
                .unwrap()
                .as_scalar_slice::<i64>()
                .unwrap()
                .to_vec();
            assert_eq!(got, want);
        }
    }

    // Per-window checked_view_row_base adds offset before win_start, so a
    // negative offset near file_row_offset == i64::MAX - 2 succeeds across
    // multiple windows (rg_start = 0, 5, 10) where file_row_offset + rg_start
    // alone would overflow i64::MAX.
    let mut neg_multi = RowGroupDecoder::new(RowGroupDecoderConfig {
        row_group: 0,
        selection: RowSelection::all(12),
        output_plan: OutputPlan::new(
            Arc::clone(&rn_schema),
            0,
            Some(VirtualColumnPlan::for_test(
                vec![VirtualColumnKind::RowNumber { offset: -20 }],
                vec![i64::MAX - 2],
            )),
        ),
        columns: Arc::from([]),
        batch_size: 5,
        batch_bytes: 1024,
        window_rows: 5,
        options: ChunkOptions::default(),
        filters: None,
        leaf_page_indexes: Vec::new(),
        payload_page_indexes: Vec::new(),
        interval_boundaries: Vec::new(),
        dictionary_pruning: false,
        dict_filter_budget: 0,
    });
    let mut budget = RowBudget::default();
    let mut neg_multi_got = Vec::new();
    while let Some(batch) = neg_multi.step_resident(Resident::no_leaves(), &mut budget, None) {
        let batch = batch.unwrap();
        neg_multi_got.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    let neg_multi_want: Vec<i64> = (0..12i64).map(|i| (i64::MAX - 22) + i).collect();
    assert_eq!(neg_multi_got, neg_multi_want);

    // Per-window checked_view_row_base rejects overflow when take > 0, and
    // skips overflow checks on empty windows (take == 0).
    let mut bad_rn = RowGroupDecoder::new(RowGroupDecoderConfig {
        row_group: 0,
        selection: RowSelection::all(3),
        output_plan: OutputPlan::new(
            Arc::clone(&rn_schema),
            0,
            Some(VirtualColumnPlan::for_test(
                vec![VirtualColumnKind::RowNumber {
                    offset: i64::MAX - 1,
                }],
                vec![0],
            )),
        ),
        columns: Arc::from([]),
        batch_size: 8,
        batch_bytes: 1024,
        window_rows: 8,
        options: ChunkOptions::default(),
        filters: None,
        leaf_page_indexes: Vec::new(),
        payload_page_indexes: Vec::new(),
        interval_boundaries: Vec::new(),
        dictionary_pruning: false,
        dict_filter_budget: 0,
    });
    let mut budget = RowBudget::default();
    let err = bad_rn
        .step_resident(Resident::no_leaves(), &mut budget, None)
        .unwrap()
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "{err:?}"
    );
    let empty_window_plan = VirtualColumnPlan::for_test(
        vec![VirtualColumnKind::RowNumber {
            offset: i64::MAX - 9,
        }],
        vec![10],
    );
    let mut empty_out = Vec::new();
    empty_window_plan
        .materialize_into(
            0,
            0,
            &crate::selection::WindowSelection::All(0),
            0,
            None,
            &mut empty_out,
        )
        .unwrap();
    assert_eq!(empty_out.len(), 1);
    assert_eq!(empty_out[0].len(), 0);

    #[cfg(target_pointer_width = "64")]
    {
        let rg_schema = Arc::new(IrSchema::new(vec![IrField::new(
            "rg",
            IrType::Int64,
            false,
        )]));
        // Row group index > i32::MAX succeeds now that RowGroupIndex is Int64.
        let past_i32 = (i32::MAX as usize) + 1;
        let mut wide_rg = RowGroupDecoder::new(RowGroupDecoderConfig {
            row_group: past_i32,
            selection: RowSelection::all(2),
            output_plan: OutputPlan::new(
                Arc::clone(&rg_schema),
                0,
                Some(VirtualColumnPlan::for_test(
                    vec![VirtualColumnKind::RowGroupIndex],
                    Vec::new(),
                )),
            ),
            columns: Arc::from([]),
            batch_size: 8,
            batch_bytes: 1024,
            window_rows: 8,
            options: ChunkOptions::default(),
            filters: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            interval_boundaries: Vec::new(),
            dictionary_pruning: false,
            dict_filter_budget: 0,
        });
        let mut budget = RowBudget::default();
        let batch = wide_rg
            .step_resident(Resident::no_leaves(), &mut budget, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
            &[past_i32 as i64; 2]
        );

        // Row group index > i64::MAX fails cleanly for RowGroupIndex.
        let mut bad_rg = RowGroupDecoder::new(RowGroupDecoderConfig {
            row_group: (i64::MAX as usize) + 1,
            selection: RowSelection::all(2),
            output_plan: OutputPlan::new(
                rg_schema,
                0,
                Some(VirtualColumnPlan::for_test(
                    vec![VirtualColumnKind::RowGroupIndex],
                    Vec::new(),
                )),
            ),
            columns: Arc::from([]),
            batch_size: 8,
            batch_bytes: 1024,
            window_rows: 8,
            options: ChunkOptions::default(),
            filters: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            interval_boundaries: Vec::new(),
            dictionary_pruning: false,
            dict_filter_budget: 0,
        });
        let mut budget = RowBudget::default();
        let err = bad_rg
            .step_resident(Resident::no_leaves(), &mut budget, None)
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::General(_)),
            "{err:?}"
        );
    }

    // 7. Columns::None without virtual columns still has an empty schema.
    let scan = small
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_batch_size(3),
        )
        .unwrap();
    assert!(scan.schema().is_empty());
}

#[test]
fn virtual_columns_next_batch_into_pooling_and_native_async_reader() {
    use std::future::ready;
    use std::ops::Range;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use arrow_array::Int64Array;
    use par1_ir::IrBatch;

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, ScalarValue, ScanFilter, ValuePredicate};
    use crate::io::{AsyncReadAt, IoFuture, ReadAt};
    use crate::settings::{Columns, OpenOptions, VirtualColumn};

    struct ReadyAsync(Bytes);

    impl AsyncReadAt for ReadyAsync {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(ready(Ok(self.0.len() as u64)))
        }

        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            Box::pin(ready(self.0.read_at(range)))
        }

        fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
            let size = self.0.len() as u64;
            let start = size.saturating_sub(len);
            Some(Box::pin(ready(
                self.0.read_at(start..size).map(|tail| (size, tail)),
            )))
        }
    }

    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut all_ids = Vec::new();
    let mut all_rns = Vec::new();
    let mut all_rgs = Vec::new();
    let mut rn = 0i64;
    for (rg_idx, &count) in [24usize, 24, 16].iter().enumerate() {
        let ids: Vec<i64> = (0..count).map(|i| (rn + i as i64) * 2).collect();
        for (i, &id) in ids.iter().enumerate() {
            all_ids.push(id);
            all_rns.push(rn + i as i64);
            all_rgs.push(rg_idx as i64);
        }
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))])
                .unwrap();
        rn += count as i64;
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file = Bytes::from(out);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // 1. Sync ParquetReader::next_batch_into reuses virtual column backing
    //    buffers across consecutive equal-sized batches and row groups.
    let opts = ScanOptions::new()
        .with_virtual_columns(vcols())
        .with_batch_size(8);
    let mut reader = pf.scan(opts.clone()).unwrap().into_reader(file.clone());
    let mut slot: Option<IrBatch> = None;
    let mut got = Vec::new();
    let mut rn_ptrs = Vec::new();
    let mut rg_ptrs = Vec::new();
    while reader.next_batch_into(&mut slot).unwrap() {
        let batch = slot.as_ref().unwrap();
        let ids = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let rns = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
        let rgs = batch.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
        rn_ptrs.push(rns.as_ptr() as usize);
        rg_ptrs.push(rgs.as_ptr() as usize);
        for ((&id, &r), &g) in ids.iter().zip(rns).zip(rgs) {
            got.push((id, r, g));
        }
    }
    assert!(slot.is_none());
    let want: Vec<_> = all_ids
        .iter()
        .copied()
        .zip(all_rns.iter().copied())
        .zip(all_rgs.iter().copied())
        .map(|((id, r), g)| (id, r, g))
        .collect();
    assert_eq!(got, want);
    assert_eq!(rn_ptrs.len(), 8);
    assert!(
        rn_ptrs.windows(2).all(|w| w[0] == w[1]),
        "expected BufPool to reuse RowNumber buffer across batches: {rn_ptrs:?}"
    );
    assert!(
        rg_ptrs.windows(2).all(|w| w[0] == w[1]),
        "expected BufPool to reuse RowGroupIndex buffer across batches: {rg_ptrs:?}"
    );

    // 2. Pull-driven ParquetScan::poll_batch_into reuses buffers across batches.
    let mut scan = pf.scan(opts).unwrap();
    let mut scan_slot: Option<IrBatch> = None;
    let mut scan_got = Vec::new();
    let mut scan_rn_ptrs = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch_into(&mut scan_slot).unwrap() {
            ScanPoll::Ready(()) => {
                let batch = scan_slot.as_ref().unwrap();
                let ids = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                let rns = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                let rgs = batch.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
                scan_rn_ptrs.push(rns.as_ptr() as usize);
                for ((&id, &r), &g) in ids.iter().zip(rns).zip(rgs) {
                    scan_got.push((id, r, g));
                }
            }
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert!(scan_slot.is_none());
    assert_eq!(scan_got, want);
    assert_eq!(scan_rn_ptrs.len(), 8);
    assert!(
        scan_rn_ptrs.windows(2).all(|w| w[0] == w[1]),
        "expected poll_batch_into to reuse RowNumber buffer: {scan_rn_ptrs:?}"
    );

    // 3. Native AsyncParquetReader::next_batch_into with Columns::None +
    //    filter + virtual columns + offset + limit.
    let async_opts = ScanOptions::new()
        .with_columns(Columns::None)
        .with_virtual_columns(vcols())
        .with_filter(ScanFilter::expr(crate::filter::ColumnPredicate::new(
            ColumnSelector::Name("id".into()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int64(20), true)),
                upper: Some((ScalarValue::Int64(100), false)),
            },
        )))
        .with_batch_size(6)
        .with_offset(3)
        .with_limit(20);
    let mut async_reader = pf
        .scan(async_opts)
        .unwrap()
        .into_async_reader(ReadyAsync(file));
    let mut cx = Context::from_waker(Waker::noop());
    let mut async_slot: Option<IrBatch> = None;
    let mut async_got = Vec::new();
    loop {
        let Poll::Ready(has_next) =
            pin!(async_reader.next_batch_into(&mut async_slot)).poll(&mut cx)
        else {
            panic!("ready async source must complete immediately");
        };
        if !has_next.unwrap() {
            break;
        }
        let batch = async_slot.as_ref().unwrap();
        assert_eq!(batch.num_columns(), 2);
        let rns = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let rgs = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
        for (&r, &g) in rns.iter().zip(rgs) {
            async_got.push((r, g));
        }
    }
    assert!(async_slot.is_none());
    let async_want: Vec<(i64, i64)> = want
        .iter()
        .filter(|&&(id, _, _)| (20..100).contains(&id))
        .skip(3)
        .take(20)
        .map(|&(_, r, g)| (r, g))
        .collect();
    assert_eq!(async_got, async_want);
}

#[test]
fn virtual_columns_mask_word_patterns_zero_all_ones_and_sparse() {
    use par1_ir::schema::{IrField, IrSchema, IrType};

    use crate::decode::{
        OutputPlan, Resident, RowBudget, RowGroupDecoder, RowGroupDecoderConfig, VirtualColumnPlan,
    };
    use crate::selection::RowSelection;
    use crate::settings::VirtualColumnKind;
    use crate::value::ChunkOptions;

    // 260 rows spanning >4 u64 words:
    // - word 0 (0..64): sparse bits at 3, 17, 63
    // - word 1 (64..128): all zeros (skipped word)
    // - word 2 (128..192): all ones (u64::MAX fast path)
    // - word 3 (192..256): sparse bits at 192, 200..205, 255
    // - word 4 (256..260): tail bits at 257, 259
    let ranges = [
        3..4,
        17..18,
        63..64,
        128..192,
        192..193,
        200..205,
        255..256,
        257..258,
        259..260,
    ];
    let sel = RowSelection::from_ranges(260, ranges.clone());
    let file_row_offset = 10_000i64;
    let rg_idx = 7usize;
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("rn", IrType::Int64, false),
        IrField::new("rg", IrType::Int64, false),
    ]));
    let expected_all: Vec<i64> = ranges
        .into_iter()
        .flatten()
        .map(|i| file_row_offset + i as i64)
        .collect();

    for (batch_size, offset, limit) in [(300, 0, None), (300, 2, Some(70)), (40, 0, None)] {
        let sliced = if offset == 0 && limit.is_none() {
            sel.clone()
        } else {
            let avail = sel.selected_rows();
            let take = limit.map_or(avail - offset, |l| l.min(avail - offset));
            sel.slice_selected(offset, take)
        };
        let mut offsets = vec![0i64; rg_idx + 1];
        offsets[rg_idx] = file_row_offset;
        let mut decoder = RowGroupDecoder::new(RowGroupDecoderConfig {
            row_group: rg_idx,
            selection: sliced,
            output_plan: OutputPlan::new(
                Arc::clone(&schema),
                0,
                Some(VirtualColumnPlan::for_test(
                    vec![
                        VirtualColumnKind::RowNumber { offset: 0 },
                        VirtualColumnKind::RowGroupIndex,
                    ],
                    offsets,
                )),
            ),
            columns: Arc::from([]),
            batch_size,
            batch_bytes: 64 * 1024,
            window_rows: batch_size,
            options: ChunkOptions::default(),
            filters: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            interval_boundaries: Vec::new(),
            dictionary_pruning: false,
            dict_filter_budget: 0,
        });
        let mut budget = RowBudget::default();
        let mut got_rn = Vec::new();
        let mut got_rg = Vec::new();
        while let Some(batch) = decoder.step_resident(Resident::no_leaves(), &mut budget, None) {
            let batch = batch.unwrap();
            got_rn.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            got_rg.extend_from_slice(batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        let want_rn: Vec<i64> = expected_all
            .iter()
            .copied()
            .skip(offset)
            .take(limit.unwrap_or(usize::MAX))
            .collect();
        assert_eq!(
            got_rn, want_rn,
            "batch={batch_size} off={offset} lim={limit:?}"
        );
        assert_eq!(got_rg, vec![rg_idx as i64; want_rn.len()]);
    }
}

#[test]
fn virtual_columns_memory_estimation_and_tighten_limit() {
    use arrow_array::Int64Array;

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::settings::{Columns, OpenOptions, VirtualColumn};

    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from((0..8i64).collect::<Vec<_>>()))],
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),      // 8 bytes/row
            VirtualColumn::row_group_index("rg"), // 8 bytes/row
        ]
    };

    // 1. Virtual-only read with batch_size = 4 -> 4 * (8 + 8) = 64 bytes.
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_batch_size(4),
        )
        .unwrap();
    let first = match scan.poll_batch().unwrap() {
        ScanPoll::Ready(b) => b,
        other => panic!("expected first batch, got {other:?}"),
    };
    assert_eq!(first.num_rows(), 4);
    assert_eq!(scan.memory_usage().decode_state_bytes, 64);

    // 2. Virtual-only no_leaves path respects batch_bytes:
    //    16 bytes/row with batch_size = 100, batch_bytes = 32 -> at most 2 rows/batch, 0 I/O.
    let mut byte_capped = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_batch_size(100)
                .with_batch_bytes(32),
        )
        .unwrap();
    let mut capped_lens = Vec::new();
    let mut capped_rns = Vec::new();
    loop {
        match byte_capped.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                capped_lens.push(b.num_rows());
                capped_rns
                    .extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::NeedIo => panic!("unexpected I/O on virtual-only read"),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(capped_lens, vec![2, 2, 2, 2]);
    assert_eq!(capped_rns, (0..8i64).collect::<Vec<_>>());
    assert_eq!(byte_capped.metrics().compressed_bytes_consumed, 0);

    // 3. Physical + virtual estimates exceed physical-only by exactly 64 bytes
    //    after delivering the chunk and emitting the first of two batches.
    let measure_after_first_batch = |opts: ScanOptions| {
        let mut s = pf.scan(opts).unwrap();
        let mut reqs = Vec::new();
        loop {
            match s.poll_batch().unwrap() {
                ScanPoll::Ready(_) => return s.memory_usage().decode_state_bytes,
                ScanPoll::NeedIo => {
                    s.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        s.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                other => panic!("unexpected poll_batch: {other:?}"),
            }
        }
    };
    let phys_only = measure_after_first_batch(ScanOptions::new().with_batch_size(4));
    let phys_plus_virt = measure_after_first_batch(
        ScanOptions::new()
            .with_virtual_columns(vcols())
            .with_batch_size(4),
    );
    assert_eq!(phys_plus_virt, phys_only + 64);

    // 4. tighten_limit() before static chunk delivery shrinks virtual estimate
    //    via RowGroupDecoder::replace_unstarted_selection.
    let mut scan_tight = pf
        .scan(
            ScanOptions::new()
                .with_virtual_columns(vcols())
                .with_batch_size(4),
        )
        .unwrap();
    assert!(matches!(scan_tight.poll_batch().unwrap(), ScanPoll::NeedIo));
    let before_tighten_est = match &scan_tight.active {
        super::row_group::ScanPhase::Reading(active) => {
            active.decoder.estimated_decode_state_bytes()
        }
        other => panic!("expected Reading phase, got {other:?}"),
    };
    assert_eq!(before_tighten_est, 64);
    scan_tight.tighten_limit(2);
    let after_tighten_est = match &scan_tight.active {
        super::row_group::ScanPhase::Reading(active) => {
            active.decoder.estimated_decode_state_bytes()
        }
        other => panic!("expected Reading phase, got {other:?}"),
    };
    assert_eq!(
        after_tighten_est, 32,
        "tighten_limit(2) before chunk delivery must shrink virtual estimate from 64 to 32 bytes"
    );
    let mut reqs = Vec::new();
    scan_tight.drain_requests(&mut reqs);
    for req in std::mem::take(&mut reqs) {
        scan_tight
            .complete(req.id, slice_for(&file, &req.range))
            .unwrap();
    }
    let batch = match scan_tight.poll_batch().unwrap() {
        ScanPoll::Ready(b) => b,
        other => panic!("expected 2-row tightened batch, got {other:?}"),
    };
    assert_eq!(batch.num_rows(), 2);
    let phys_only_2 = {
        let mut s = pf
            .scan(ScanOptions::new().with_batch_size(4).with_limit(2))
            .unwrap();
        loop {
            match s.poll_batch().unwrap() {
                ScanPoll::Ready(_) => {
                    break match &s.active {
                        super::row_group::ScanPhase::Reading(active) => {
                            active.decoder.estimated_decode_state_bytes()
                        }
                        other => panic!("expected Reading phase, got {other:?}"),
                    };
                }
                ScanPoll::NeedIo => {
                    s.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        s.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                other => panic!("unexpected poll_batch: {other:?}"),
            }
        }
    };
    let tight_after_delivery = match &scan_tight.active {
        super::row_group::ScanPhase::Reading(active) => {
            active.decoder.estimated_decode_state_bytes()
        }
        other => panic!("expected Reading phase, got {other:?}"),
    };
    assert_eq!(tight_after_delivery, phys_only_2 + 32);
    assert!(matches!(
        scan_tight.poll_batch().unwrap(),
        ScanPoll::Finished
    ));
}

#[test]
fn virtual_columns_rows_decoded_metrics_with_zero_column_filters() {
    use arrow_array::Int64Array;
    use par1_ir::bitmap::BitBuilder;

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, DynamicPredicateSource, ScanFilter};
    use crate::settings::{Columns, OpenOptions, Rows, VirtualColumn};

    struct EmptyDynamicFilter;
    impl DynamicPredicateSource for EmptyDynamicFilter {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            crate::filter::PredicateSnapshot::new(1, None)
        }
    }

    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from((0..12i64).collect::<Vec<_>>()))],
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // 1. ScanFilter::Batch(Columns::None) passing all 12 rows with OFFSET 4:
    //    rows_emitted == 8, rows_decoded == 12 (before filters/offset).
    let mut r = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(ScanFilter::Batch {
                    columns: Columns::None,
                    filter: Arc::new(|b: &par1_ir::IrBatch| {
                        let mut bb = BitBuilder::new(b.num_rows());
                        bb.append_n(b.num_rows(), true);
                        Ok(bb.finish_bit_buf())
                    }),
                })
                .with_offset(4),
        )
        .unwrap()
        .into_reader(file.clone());
    let emitted: usize = (&mut r).map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(emitted, 8);
    assert_eq!(r.metrics().rows_emitted, 8);
    assert_eq!(r.metrics().rows_decoded, 12);

    // 2. ScanFilter::Batch(Columns::None) passing half (6 of 12) with OFFSET 4 and
    //    LIMIT 1: rows_emitted == 1, rows_decoded == 12, adaptive survival ratio == 0.5.
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(ScanFilter::Batch {
                    columns: Columns::None,
                    filter: Arc::new(|b: &par1_ir::IrBatch| {
                        let mut bb = BitBuilder::new(b.num_rows());
                        for i in 0..b.num_rows() {
                            bb.append(i % 2 == 0);
                        }
                        Ok(bb.finish_bit_buf())
                    }),
                })
                .with_offset(4)
                .with_limit(1),
        )
        .unwrap();
    let mut rows = 0usize;
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => rows += b.num_rows(),
            ScanPoll::NeedIo => panic!("unexpected I/O on zero-column batch filter"),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(rows, 1);
    assert_eq!(scan.metrics().rows_emitted, 1);
    assert_eq!(scan.metrics().rows_decoded, 12);
    assert_eq!(scan.adaptive.survival_ratio(), Some(0.5));

    // 3. ScanFilter::Batch(Columns::None) dropping all rows still accounts 12
    //    pre-filter rows decoded.
    let mut r_drop = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(ScanFilter::Batch {
                    columns: Columns::None,
                    filter: Arc::new(|b: &par1_ir::IrBatch| {
                        let mut bb = BitBuilder::new(b.num_rows());
                        bb.append_n(b.num_rows(), false);
                        Ok(bb.finish_bit_buf())
                    }),
                }),
        )
        .unwrap()
        .into_reader(file.clone());
    assert!(r_drop.next().is_none());
    assert_eq!(r_drop.metrics().rows_emitted, 0);
    assert_eq!(r_drop.metrics().rows_decoded, 12);

    // 4. Empty DynamicPredicateSource snapshot (physical column slot exists, zero
    //    physical decode happens) with OFFSET 4: rows_emitted == 8,
    //    rows_decoded == 12.
    let mut r_dyn = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(ScanFilter::dynamic(
                    ColumnSelector::Name("id".into()),
                    Arc::new(EmptyDynamicFilter),
                ))
                .with_offset(4),
        )
        .unwrap()
        .into_reader(file.clone());
    let dyn_rows: usize = (&mut r_dyn).map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(dyn_rows, 8);
    assert_eq!(r_dyn.metrics().rows_emitted, 8);
    assert_eq!(r_dyn.metrics().rows_decoded, 12);

    // 5. Unfiltered static virtual-only read with row selection gap [0..4, 8..12]:
    //    counts the 8 selected/synthesized rows (matching Columns::None fast path).
    let mut r_static = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_rows(Rows::builder().row_group(0, [0..4, 8..12]).build()),
        )
        .unwrap()
        .into_reader(file);
    let static_rows: usize = (&mut r_static).map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(static_rows, 8);
    assert_eq!(r_static.metrics().rows_emitted, 8);
    assert_eq!(r_static.metrics().rows_decoded, 8);
}

#[test]
fn virtual_columns_row_number_offsets_multiple_and_lazy_footer() {
    use std::collections::BTreeMap;

    use arrow_array::Int64Array;
    use par1_ir::IrBatch;
    use par1_ir::schema::{IrField, IrType};

    use super::ScanOptions;
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, ScalarValue, ScanFilter, ValuePredicate};
    use crate::settings::{Columns, FooterMode, OpenOptions, PageIndexPolicy, Rows, VirtualColumn};

    let rg_sizes = [10usize, 14, 12];
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut all_rows = Vec::new();
    let mut global_rn = 0i64;
    for (rg_idx, &count) in rg_sizes.iter().enumerate() {
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            let id = global_rn * 3;
            ids.push(id);
            all_rows.push((id, global_rn, rg_idx as i64));
            global_rn += 1;
        }
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))])
                .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file = Bytes::from(out);

    let lazy_pf = ParquetFile::open(
        &file,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    let first_row_id = 1_000_000_000_000i64;
    let neg_offset = -100i64;
    let custom_meta = BTreeMap::from([("PARQUET:field_id".to_string(), "2147483540".to_string())]);
    let vcols = || {
        vec![
            VirtualColumn::row_number("pos"),
            VirtualColumn::row_number_with_offset("row_id", first_row_id),
            VirtualColumn::RowNumber {
                field: IrField::new("shifted", IrType::Int64, true)
                    .with_metadata(custom_meta.clone()),
                offset: neg_offset,
            },
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // 1. Multiple RowNumber columns with distinct offsets + Int64 RowGroupIndex
    //    under FooterMode::Lazy + Columns::None decode 0 chunks, preserve custom
    //    field metadata/nullability, and reuse BufPool buffers across batches.
    let scan = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_batch_size(6),
        )
        .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
    let fields = scan.schema().fields();
    assert_eq!(fields.len(), 4);
    assert_eq!(fields[0].name(), "pos");
    assert_eq!(*fields[0].data_type(), IrType::Int64);
    assert_eq!(fields[1].name(), "row_id");
    assert_eq!(*fields[1].data_type(), IrType::Int64);
    assert_eq!(fields[2].name(), "shifted");
    assert!(fields[2].is_nullable());
    assert_eq!(fields[2].metadata(), &custom_meta);
    assert_eq!(fields[3].name(), "rg");
    assert_eq!(*fields[3].data_type(), IrType::Int64);

    let mut reader = scan.into_reader(file.clone());
    let mut slot: Option<IrBatch> = None;
    let mut got = Vec::new();
    let mut pos_ptrs = Vec::new();
    let mut rid_ptrs = Vec::new();
    let mut sh_ptrs = Vec::new();
    let mut rg_ptrs = Vec::new();
    while reader.next_batch_into(&mut slot).unwrap() {
        let batch = slot.as_ref().unwrap();
        let pos = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let rid = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
        let sh = batch.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
        let rg = batch.column(3).unwrap().as_scalar_slice::<i64>().unwrap();
        if batch.num_rows() == 6 {
            pos_ptrs.push(pos.as_ptr() as usize);
            rid_ptrs.push(rid.as_ptr() as usize);
            sh_ptrs.push(sh.as_ptr() as usize);
            rg_ptrs.push(rg.as_ptr() as usize);
        }
        for i in 0..batch.num_rows() {
            got.push((pos[i], rid[i], sh[i], rg[i]));
        }
    }
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
    let want: Vec<(i64, i64, i64, i64)> = all_rows
        .iter()
        .map(|&(_, rn, rg)| (rn, rn + first_row_id, rn + neg_offset, rg))
        .collect();
    assert_eq!(got, want);
    assert!(pos_ptrs.len() >= 4);
    assert!(pos_ptrs.windows(2).all(|w| w[0] == w[1]), "{pos_ptrs:?}");
    assert!(rid_ptrs.windows(2).all(|w| w[0] == w[1]), "{rid_ptrs:?}");
    assert!(sh_ptrs.windows(2).all(|w| w[0] == w[1]), "{sh_ptrs:?}");
    assert!(rg_ptrs.windows(2).all(|w| w[0] == w[1]), "{rg_ptrs:?}");

    // 2. Rows coordinates stay 0-based file-local while offsets shift only the
    //    materialized RowNumber values (including reordered row groups).
    let read_rows = |rows: Rows| -> Vec<(i64, i64, i64, i64)> {
        let mut res = Vec::new();
        for batch in lazy_pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_virtual_columns(vcols())
                    .with_rows(rows)
                    .with_batch_size(5),
            )
            .unwrap()
            .into_reader(file.clone())
        {
            let batch = batch.unwrap();
            let pos = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
            let rid = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
            let sh = batch.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
            let rg = batch.column(3).unwrap().as_scalar_slice::<i64>().unwrap();
            for i in 0..batch.num_rows() {
                res.push((pos[i], rid[i], sh[i], rg[i]));
            }
        }
        res
    };
    assert_eq!(read_rows(Rows::range(8..26)), want[8..26].to_vec());
    assert_eq!(
        read_rows(Rows::indices([0, 9, 10, 24, 35])),
        [0usize, 9, 10, 24, 35]
            .into_iter()
            .map(|i| want[i])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        read_rows(Rows::row_groups([2, 0])),
        want[24..36]
            .iter()
            .chain(&want[0..10])
            .copied()
            .collect::<Vec<_>>()
    );
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 3. Batch-bytes cap accounts for all 4 virtual Int64 columns (32 bytes/row).
    let capped_lens: Vec<usize> = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_rows(Rows::row_group(0))
                .with_batch_size(100)
                .with_batch_bytes(64),
        )
        .unwrap()
        .into_reader(file.clone())
        .map(|b| b.unwrap().num_rows())
        .collect();
    assert_eq!(capped_lens, vec![2, 2, 2, 2, 2]);
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 4. Physical column + filter + offset + limit with shifted RowNumber offsets.
    let mut filtered_got = Vec::new();
    for batch in lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_filter(ScanFilter::expr(crate::filter::ColumnPredicate::new(
                    ColumnSelector::Name("id".into()),
                    ValuePredicate::Range {
                        lower: Some((ScalarValue::Int64(15), true)),
                        upper: Some((ScalarValue::Int64(90), false)),
                    },
                )))
                .with_offset(2)
                .with_limit(10)
                .with_batch_size(4),
        )
        .unwrap()
        .into_reader(file)
    {
        let batch = batch.unwrap();
        let ids = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let pos = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
        let rid = batch.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
        let sh = batch.column(3).unwrap().as_scalar_slice::<i64>().unwrap();
        let rg = batch.column(4).unwrap().as_scalar_slice::<i64>().unwrap();
        for i in 0..batch.num_rows() {
            filtered_got.push((ids[i], pos[i], rid[i], sh[i], rg[i]));
        }
    }
    let filtered_want: Vec<(i64, i64, i64, i64, i64)> = all_rows
        .iter()
        .filter(|&&(id, _, _)| (15..90).contains(&id))
        .skip(2)
        .take(10)
        .map(|&(id, rn, rg)| (id, rn, rn + first_row_id, rn + neg_offset, rg))
        .collect();
    assert_eq!(filtered_got, filtered_want);
}

#[test]
fn virtual_columns_lazy_footer_zero_chunk_decode_rows_and_plan_mutations() {
    use arrow_array::Int64Array;
    use par1_ir::BitBuf;
    use par1_ir::buffer::RawBuf;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, ScalarValue, ScanFilter, ValuePredicate};
    use crate::settings::{Columns, FooterMode, OpenOptions, PageIndexPolicy, Rows, VirtualColumn};

    let rg_sizes = [10usize, 14, 12];
    let total_rows: usize = rg_sizes.iter().sum();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut all_rows = Vec::new();
    let mut global_rn = 0i64;
    for (rg_idx, &count) in rg_sizes.iter().enumerate() {
        let mut ids = Vec::with_capacity(count);
        let mut vals = Vec::with_capacity(count);
        for local in 0..count {
            let id = global_rn * 10;
            let val = (local % 2) as i64;
            ids.push(id);
            vals.push(val);
            all_rows.push((id, val, global_rn, rg_idx as i64));
            global_rn += 1;
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(vals)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file = Bytes::from(out);

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // 1. FooterMode::Lazy + Columns::None + virtual columns decodes zero column
    //    chunks both during file.scan(...) and after draining all batches.
    let lazy_pf = ParquetFile::open(
        &file,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    let scan = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_batch_size(7),
        )
        .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
    let mut got = Vec::new();
    for batch in scan.into_reader(file.clone()) {
        let batch = batch.unwrap();
        let rns = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let rgs = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
        for (&rn, &rg) in rns.iter().zip(rgs) {
            got.push((rn, rg));
        }
    }
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
    let want_all: Vec<(i64, i64)> = all_rows.iter().map(|&(_, _, rn, rg)| (rn, rg)).collect();
    assert_eq!(got, want_all);

    // 2. File-coordinate Rows constructors (range, ranges, indices, sliced mask
    //    with non-zero bit offset, none) emit exact RowNumber coordinates with
    //    zero lazy chunk decodes.
    let read_rn_rg = |rows: Rows| -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        for batch in lazy_pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_virtual_columns(vcols())
                    .with_rows(rows)
                    .with_batch_size(5),
            )
            .unwrap()
            .into_reader(file.clone())
        {
            let batch = batch.unwrap();
            let rns = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
            let rgs = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
            for (&rn, &rg) in rns.iter().zip(rgs) {
                out.push((rn, rg));
            }
        }
        out
    };

    assert!(read_rn_rg(Rows::none()).is_empty());
    assert_eq!(read_rn_rg(Rows::range(8..26)), want_all[8..26].to_vec());
    assert_eq!(
        read_rn_rg(Rows::ranges([2..6, 20..28, 30..36])),
        want_all[2..6]
            .iter()
            .chain(&want_all[20..28])
            .chain(&want_all[30..36])
            .copied()
            .collect::<Vec<_>>()
    );
    let raw_indices = vec![35u64, 10, 0, 24, 10, 9, 23, 35, 11];
    let mut sorted_indices = raw_indices.clone();
    sorted_indices.sort_unstable();
    sorted_indices.dedup();
    assert_eq!(
        read_rn_rg(Rows::indices(raw_indices)),
        sorted_indices
            .iter()
            .map(|&i| want_all[i as usize])
            .collect::<Vec<_>>()
    );

    // Sliced BitBuf with non-zero bit offset (offset = 5).
    let bit_offset = 5usize;
    let total_bits = bit_offset + total_rows;
    let mut raw_bytes = vec![0u8; total_bits.div_ceil(8)];
    let mut expected_mask = Vec::new();
    for (idx, &pair) in want_all.iter().enumerate() {
        if idx % 3 == 0 || idx == total_rows - 1 {
            let abs = bit_offset + idx;
            raw_bytes[abs / 8] |= 1u8 << (abs % 8);
            expected_mask.push(pair);
        }
    }
    let sliced_mask = BitBuf::try_new(RawBuf::from_vec(raw_bytes), bit_offset, total_rows).unwrap();
    assert_eq!(read_rn_rg(Rows::mask(sliced_mask)), expected_mask);
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 3. Mid-scan plan mutations (`skip_row_group` and `set_row_group_filter_enabled`)
    //    preserve file-global RowNumber and RowGroupIndex on subsequent row groups.
    let mut scan = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_filter(ScanFilter::expr(crate::filter::ColumnPredicate::new(
                    ColumnSelector::Name("val".into()),
                    ValuePredicate::Eq(ScalarValue::Int64(1)),
                )))
                .with_batch_size(50),
        )
        .unwrap();
    assert!(scan.skip_row_group(1));
    assert!(scan.set_row_group_filter_enabled(2, false));

    let mut reqs = Vec::new();
    let mut got_mut = Vec::new();
    let mut skips = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                let ids = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
                let rns = b.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
                let rgs = b.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
                for ((&id, &rn), &rg) in ids.iter().zip(rns).zip(rgs) {
                    got_mut.push((id, rn, rg));
                }
            }
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => {
                skips.push((row_group, reason));
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(skips, vec![(1, SkipReason::CallerSkipped)]);
    // RG 0 filtered (`val == 1`), RG 1 skipped, RG 2 unfiltered (all rows starting at rn 24).
    let want_mut: Vec<(i64, i64, i64)> = all_rows
        .iter()
        .filter(|&&(_, val, _, rg)| (rg == 0 && val == 1) || rg == 2)
        .map(|&(id, _, rn, rg)| (id, rn, rg))
        .collect();
    assert_eq!(got_mut, want_mut);
}
