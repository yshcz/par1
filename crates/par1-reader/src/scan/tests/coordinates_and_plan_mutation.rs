//! Virtual row-coordinate validation, overflow, bloom lookahead, and plan mutation tests.

use super::*;

#[test]
fn row_number_overflow_checks_respect_selected_rows_skips_and_unfiltered_entries() {
    use arrow_array::Int64Array;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::pred::{col, row_number};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::settings::{Columns, GroupRows, OpenOptions, PruningOptions, Rows, VirtualColumn};

    let make_synthetic = |rg_rows: &[i64]| -> ParquetFile {
        let c0 = PrimitiveType::builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let root = GroupType::builder("root")
            .with_fields(vec![c0])
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let props = FileProperties::new(
            2,
            rg_rows.iter().copied().fold(0i64, i64::saturating_add),
            None,
            None,
            None,
        );
        let rgs: Vec<RowGroupMetadata> = rg_rows
            .iter()
            .map(|&n| {
                RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n)
            })
            .collect();
        let footer = ParquetFooter::from_decoded(
            Arc::new(DecodedFooter::new(props, schema, rgs.into())),
            100,
        );
        ParquetFile::from_footer(footer, Default::default()).unwrap()
    };

    // Real 2-RG [100, 100] file to verify both upfront planning and materialized output.
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut buf = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut buf, Arc::clone(&schema), None).unwrap();
    for rg in 0..2i64 {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(
                (0..100).map(|i| rg * 100 + i),
            ))],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let bytes = Bytes::from(buf);
    let pf = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    let offset = i64::MAX - 10;

    // 1. `Rows::range(0..5)` on a 100-row RG with `offset = i64::MAX - 10` succeeds
    //    and outputs `i64::MAX - 10..=i64::MAX - 6` (projection & virtual filter).
    let read_rns = |opts: ScanOptions| -> Vec<i64> {
        let mut out = Vec::new();
        for batch in pf.scan(opts).unwrap().into_reader(bytes.clone()) {
            let batch = batch.unwrap();
            out.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        out
    };
    assert_eq!(
        read_rns(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::range(0..5))
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        ),
        (0..5i64).map(|i| offset + i).collect::<Vec<_>>()
    );
    for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
        assert_eq!(
            read_rns(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_rows(Rows::range(0..5))
                    .with_pruning(pruning)
                    .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset))
                    .with_filter(col("rn").ge(offset + 2)),
            ),
            vec![offset + 2, offset + 3, offset + 4]
        );
    }

    // 2. `Rows::builder().row_group(0, 0..5).row_group(1, GroupRows::none())`
    //    succeeds without spurious overflow on skipped RG 1.
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(
                    Rows::builder()
                        .row_group(0, 0..5)
                        .row_group(1, GroupRows::none())
                        .build(),
                )
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        )
        .unwrap();
    let mut got = Vec::new();
    let mut skips = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                got.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => panic!("pure-virtual scan should not require I/O"),
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(got, (0..5i64).map(|i| offset + i).collect::<Vec<_>>());
    assert_eq!(skips, vec![(1, SkipReason::Empty)]);

    // 3. `Rows::range(0..12)` on the same RG overflows `i64::MAX` (`offset + 11`)
    //    and fails upfront in `scan()`.
    let err = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::range(0..12))
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        )
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "expected General overflow error, got {err:?}"
    );

    // 4. Sparse bitmap mask checks the last selected bit, not full RG length.
    let mut bb_ok = BitBuilder::new(100);
    for i in 0..100 {
        bb_ok.append(i == 1 || i == 10);
    }
    assert_eq!(
        read_rns(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(
                    Rows::builder()
                        .row_group(0, GroupRows::mask(bb_ok.finish_bit_buf()))
                        .build(),
                )
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        ),
        vec![offset + 1, i64::MAX]
    );
    let mut bb_overflow = BitBuilder::new(100);
    for i in 0..100 {
        bb_overflow.append(i == 1 || i == 11);
    }
    let err = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(
                    Rows::builder()
                        .row_group(0, GroupRows::mask(bb_overflow.finish_bit_buf()))
                        .build(),
                )
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        )
        .unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::General(_)));

    // 5. Synthetic near-i64::MAX file: `row_group_unfiltered` and `GroupRows::none()`
    //    on a later overflowing RG do not trigger a virtual filter overflow error,
    //    while selecting rows past `i64::MAX` on a filtered RG still fails upfront.
    let huge = make_synthetic(&[i64::MAX - 5, 100]);
    assert!(
        huge.scan(
            ScanOptions::new()
                .with_rows(
                    Rows::builder()
                        .row_group(0, 0..5)
                        .row_group_unfiltered(1, 0..50)
                        .build(),
                )
                .with_filter(row_number().ge(0i64)),
        )
        .is_ok()
    );
    assert!(
        huge.scan(
            ScanOptions::new()
                .with_rows(
                    Rows::builder()
                        .row_group(0, 0..5)
                        .row_group(1, GroupRows::none())
                        .build(),
                )
                .with_filter(row_number().ge(0i64)),
        )
        .is_ok()
    );
    // Filtered RG 1 rows 0..6 reach `i64::MAX - 5 + 5 == i64::MAX` -> valid!
    assert!(
        huge.scan(
            ScanOptions::new()
                .with_rows(
                    Rows::builder()
                        .row_group(0, 0..5)
                        .row_group(1, 0..6)
                        .build(),
                )
                .with_filter(row_number().ge(0i64)),
        )
        .is_ok()
    );
    // Filtered RG 1 rows 0..7 reach `i64::MAX + 1` -> upfront overflow error!
    let err = huge
        .scan(
            ScanOptions::new()
                .with_rows(
                    Rows::builder()
                        .row_group(0, 0..5)
                        .row_group(1, 0..7)
                        .build(),
                )
                .with_filter(row_number().ge(0i64)),
        )
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "expected General overflow error on filtered RG 1, got {err:?}"
    );
}

#[test]
fn runtime_enable_filter_on_unfiltered_rg_with_trailing_corrupt_rg() {
    use std::sync::Arc;

    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::pred::row_number;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::settings::{Columns, Rows};

    let c0 = PrimitiveType::builder("id", PhysicalType::INT64)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap()
        .into();
    let root = GroupType::builder("root")
        .with_fields(vec![c0])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));
    let rgs: Vec<RowGroupMetadata> = [10i64, 10, -1]
        .into_iter()
        .map(|n| RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n))
        .collect();
    let footer = ParquetFooter::from_decoded(
        Arc::new(DecodedFooter::new(
            FileProperties::new(2, 20, None, None, None),
            schema,
            rgs.into(),
        )),
        100,
    );
    let pf = ParquetFile::from_footer(footer, Default::default()).unwrap();
    assert!(pf.footer().row_index_offsets().is_err());

    // Plan RG 0 filtered + RG 1 initially unfiltered (RG 2 is corrupt and unplanned).
    // No output virtual columns are registered so `validated_filter_row_coordinates`
    // resolves RG 1 through `RowGroup::row_index_offset()` to get `10` (not `0`).
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(
                    Rows::builder()
                        .row_group(0, ..)
                        .row_group_unfiltered(1, ..)
                        .build(),
                )
                .with_filter(row_number().ge(15_i64)),
        )
        .unwrap();
    scan.set_row_group_filter_enabled(1, true);

    let mut skips = Vec::new();
    let mut rows = 0usize;
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => rows += b.num_rows(),
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => panic!("pure-virtual zero-column scan requires no I/O"),
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(skips, vec![(0, SkipReason::StatsPruned)]);
    assert_eq!(rows, 5);
}

fn synthetic_int64_file(row_counts: &[i64]) -> crate::file::ParquetFile {
    use std::sync::Arc;

    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};

    use crate::file::{ParquetFile, ParquetFooter};

    let c0 = PrimitiveType::builder("id", PhysicalType::INT64)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap()
        .into();
    let root = GroupType::builder("root")
        .with_fields(vec![c0])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));
    let rgs: Vec<RowGroupMetadata> = row_counts
        .iter()
        .map(|&n| RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n))
        .collect();
    let total_rows: i64 = row_counts
        .iter()
        .copied()
        .filter(|&n| n > 0)
        .fold(0i64, i64::saturating_add);
    let footer = ParquetFooter::from_decoded(
        Arc::new(DecodedFooter::new(
            FileProperties::new(2, total_rows, None, None, None),
            schema,
            rgs.into(),
        )),
        100,
    );
    ParquetFile::from_footer(footer, Default::default()).unwrap()
}

#[test]
fn runtime_enable_filter_on_unfiltered_rg_rejects_corrupt_preceding_rg() {
    use par1_format::errors::ParquetErrorKind;
    use par1_ir::pred::row_number;

    use super::{ScanOptions, ScanPoll};
    use crate::settings::{Columns, Rows, VirtualColumn};

    // RG 1 has a negative row count; RG 0 is valid and RG 2 starts unfiltered.
    let pf = synthetic_int64_file(&[10, -1, 10]);

    for add_rg_index_col in [false, true] {
        let mut opts = ScanOptions::new()
            .with_columns(Columns::None)
            .with_rows(
                Rows::builder()
                    .row_group(0, ..)
                    .row_group_unfiltered(2, ..)
                    .build(),
            )
            .with_filter(row_number().ge(5_i64));
        if add_rg_index_col {
            // RowGroupIndex-only output plans store no row offsets and must not
            // silently substitute 0 when resolving a RowNumber filter offset.
            opts = opts.with_virtual_column(VirtualColumn::row_group_index("rg"));
        }

        let mut scan_range = pf.scan(opts.clone()).unwrap();
        assert!(scan_range.set_row_group_filter_enabled(2, true));
        let err = scan_range.planned_row_range().unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::General(_)),
            "{err:?}"
        );

        let mut scan_poll = pf.scan(opts).unwrap();
        assert!(scan_poll.set_row_group_filter_enabled(2, true));
        let mut rg0_rows = 0usize;
        let poll_err = loop {
            match scan_poll.poll_batch() {
                Ok(ScanPoll::Ready(b)) => rg0_rows += b.num_rows(),
                Ok(ScanPoll::RowGroupSkipped { .. }) => {}
                Ok(ScanPoll::NeedIo) => panic!("pure-virtual scan requires no I/O"),
                Ok(ScanPoll::Finished) => {
                    panic!("expected General error on RG 2 with corrupt preceding RG 1")
                }
                Err(err) => break err,
            }
        };
        assert_eq!(rg0_rows, 5);
        assert!(
            matches!(poll_err.kind(), ParquetErrorKind::General(_)),
            "{poll_err:?}"
        );
    }

    // Preceding RG 0 corrupt with only RG 1 planned initially unfiltered.
    let pf_first_corrupt = synthetic_int64_file(&[-1, 10]);
    let opts = ScanOptions::new()
        .with_columns(Columns::None)
        .with_rows(Rows::builder().row_group_unfiltered(1, ..).build())
        .with_filter(row_number().ge(0_i64));

    let mut scan_range = pf_first_corrupt.scan(opts.clone()).unwrap();
    assert!(scan_range.set_row_group_filter_enabled(1, true));
    assert!(matches!(
        scan_range.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    let mut scan_poll = pf_first_corrupt.scan(opts).unwrap();
    assert!(scan_poll.set_row_group_filter_enabled(1, true));
    assert!(matches!(
        scan_poll.poll_batch().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));
}

#[test]
fn runtime_enable_filter_on_unfiltered_rg_rejects_row_number_overflow() {
    use par1_format::errors::ParquetErrorKind;
    use par1_ir::pred::{col, row_number};

    use super::{ScanOptions, ScanPoll};
    use crate::settings::{Columns, PruningOptions, Rows, VirtualColumn};

    // Case 1: RG 1 starts at `i64::MAX - 5` with 10 rows -> last row overflows `i64`.
    // Must fail on both `planned_row_range()` and `poll_batch()`, even for a static
    // `VirtualPred` under `PruningOptions::ALL` (which previously marked it matched
    // in `i128` and bypassed window coordinate validation) as well as `DECODE_ONLY`.
    let pf = synthetic_int64_file(&[i64::MAX - 5, 10]);
    for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
        let opts = ScanOptions::new()
            .with_columns(Columns::None)
            .with_pruning(pruning)
            .with_rows(
                Rows::builder()
                    .row_group(0, 0..5)
                    .row_group_unfiltered(1, ..)
                    .build(),
            )
            .with_filter(row_number().ge(0_i64));

        let mut scan_range = pf.scan(opts.clone()).unwrap();
        assert_eq!(
            scan_range.planned_row_range().unwrap(),
            Some(0..(i64::MAX as u64 + 5))
        );
        assert!(scan_range.set_row_group_filter_enabled(1, true));
        let err = scan_range.planned_row_range().unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::General(_)),
            "{err:?}"
        );

        let mut scan_poll = pf.scan(opts).unwrap();
        assert!(scan_poll.set_row_group_filter_enabled(1, true));
        let mut rg0_rows = 0usize;
        let poll_err = loop {
            match scan_poll.poll_batch() {
                Ok(ScanPoll::Ready(b)) => rg0_rows += b.num_rows(),
                Ok(ScanPoll::RowGroupSkipped { .. }) => {}
                Ok(ScanPoll::NeedIo) => panic!("pure-virtual scan requires no I/O"),
                Ok(ScanPoll::Finished) => panic!("expected overflow error on RG 1"),
                Err(err) => break err,
            }
        };
        assert_eq!(rg0_rows, 5);
        assert!(
            matches!(poll_err.kind(), ParquetErrorKind::General(_)),
            "{poll_err:?}"
        );
    }

    // Case 2: Cumulative starting row offset of RG 2 (`i64::MAX + 10`) fits in `u64`
    // but exceeds `i64::MAX`; enabling filters on RG 2 must fail both `planned_row_range()`
    // and `poll_batch()` instead of silently falling back to offset 0.
    let pf_start_overflow = synthetic_int64_file(&[i64::MAX, 10, 10]);
    let opts_start = ScanOptions::new()
        .with_columns(Columns::None)
        .with_rows(
            Rows::builder()
                .row_group(0, 0..4)
                .row_group_unfiltered(2, ..)
                .build(),
        )
        .with_filter(row_number().ge(0_i64));

    let mut scan_start_range = pf_start_overflow.scan(opts_start.clone()).unwrap();
    assert_eq!(
        scan_start_range.planned_row_range().unwrap(),
        Some(0..(i64::MAX as u64 + 20))
    );
    assert!(scan_start_range.set_row_group_filter_enabled(2, true));
    assert!(matches!(
        scan_start_range.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    let mut scan_start_poll = pf_start_overflow.scan(opts_start).unwrap();
    assert!(scan_start_poll.set_row_group_filter_enabled(2, true));
    let mut rg0_rows = 0usize;
    let err = loop {
        match scan_start_poll.poll_batch() {
            Ok(ScanPoll::Ready(b)) => rg0_rows += b.num_rows(),
            Ok(ScanPoll::RowGroupSkipped { .. }) => {}
            Ok(ScanPoll::NeedIo) => panic!("pure-virtual scan requires no I/O"),
            Ok(ScanPoll::Finished) => panic!("expected starting-offset overflow error on RG 2"),
            Err(err) => break err,
        }
    };
    assert_eq!(rg0_rows, 4);
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "{err:?}"
    );

    // Case 3: Output virtual column uses a negative offset that fits in `i64`, while
    // an additional filter uses offset 0 (`row_number()`), which overflows once RG 1
    // has filters enabled.
    let opts_mixed = ScanOptions::new()
        .with_columns(Columns::None)
        .with_virtual_column(VirtualColumn::row_number_with_offset("rn", -100))
        .with_rows(Rows::builder().row_group_unfiltered(1, ..).build())
        .with_filter(col("rn").ge(i64::MAX - 102))
        .with_filter(row_number().ge(0_i64));

    let mut scan_mixed_range = pf.scan(opts_mixed.clone()).unwrap();
    assert!(scan_mixed_range.set_row_group_filter_enabled(1, true));
    assert!(matches!(
        scan_mixed_range.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    let mut scan_mixed_poll = pf.scan(opts_mixed).unwrap();
    assert!(scan_mixed_poll.set_row_group_filter_enabled(1, true));
    assert!(matches!(
        scan_mixed_poll.poll_batch().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));
}

#[test]
fn runtime_enable_filter_on_unfiltered_rg_negative_offset_near_i64_max_succeeds() {
    use par1_ir::pred::col;

    use super::{ScanOptions, ScanPoll};
    use crate::settings::{Columns, PruningOptions, Rows, VirtualColumn};

    // RG 1 starts at `i64::MAX - 5` with 10 rows; with `offset = -100`, shifted row
    // numbers span `i64::MAX - 105 ..= i64::MAX - 96`, fitting cleanly in `i64`.
    let pf = synthetic_int64_file(&[i64::MAX - 5, 10]);
    let expected: Vec<i64> = (0..5i64).map(|i| (i64::MAX - 100) + i).collect();

    for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_pruning(pruning)
                    .with_virtual_column(VirtualColumn::row_number_with_offset("rn", -100))
                    .with_rows(Rows::builder().row_group_unfiltered(1, ..).build())
                    .with_filter(col("rn").ge(i64::MAX - 100)),
            )
            .unwrap();
        assert!(scan.set_row_group_filter_enabled(1, true));
        assert_eq!(
            scan.planned_row_range().unwrap(),
            Some((i64::MAX as u64)..(i64::MAX as u64 + 5))
        );

        let mut got = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    got.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => panic!("pure-virtual scan requires no I/O"),
                ScanPoll::Finished => break,
            }
        }
        assert_eq!(got, expected);
    }
}

#[test]
fn runtime_enable_filter_on_unfiltered_rg_matches_filtered_from_start() {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};
    use par1_ir::pred::{col, row_number};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::settings::{Columns, OpenOptions, Rows, VirtualColumn};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new().with_max_row_group_rows(Some(10)),
    )
    .unwrap();
    for rg in 0..3i64 {
        let ids: Vec<i64> = (0..10).map(|i| rg * 10 + i).collect();
        let vals: Vec<i64> = ids.iter().map(|&id| id * 10).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(vals)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(out);
    let pf = ParquetFile::open(&file_bytes, OpenOptions::default()).unwrap();

    let drive = |mut scan: super::ParquetScan| -> (Vec<Vec<i64>>, Vec<(usize, SkipReason)>) {
        let mut cols: Vec<Vec<i64>> = vec![Vec::new(); scan.schema().fields().len()];
        let mut skips = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    for (idx, dst) in cols.iter_mut().enumerate() {
                        dst.extend_from_slice(
                            b.column(idx).unwrap().as_scalar_slice::<i64>().unwrap(),
                        );
                    }
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::NeedIo => {
                    let mut reqs = Vec::new();
                    scan.drain_requests(&mut reqs);
                    for req in reqs {
                        let slice =
                            file_bytes.slice(req.range.start as usize..req.range.end as usize);
                        scan.complete(req.id, slice).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        (cols, skips)
    };

    // Compare both with and without materialized virtual output columns.
    for with_vcol in [false, true] {
        let base_opts = |rows: Rows| {
            let mut opts = ScanOptions::new()
                .with_columns(Columns::names(["id", "val"]))
                .with_rows(rows)
                .with_filter(row_number().ge(12_i64))
                .with_filter(row_number().le(25_i64))
                .with_filter(col("id").ge(15_i64));
            if with_vcol {
                opts = opts
                    .with_virtual_column(VirtualColumn::row_number_with_offset("rn", 100))
                    .with_filter(col("rn").le(125_i64));
            }
            opts
        };

        let filtered = pf.scan(base_opts(Rows::all())).unwrap();
        let mut deferred = pf
            .scan(base_opts(
                Rows::builder()
                    .row_group(0, ..)
                    .row_group_unfiltered(1, ..)
                    .row_group_unfiltered(2, ..)
                    .build(),
            ))
            .unwrap();
        assert!(deferred.set_row_group_filter_enabled(1, true));
        assert!(deferred.set_row_group_filter_enabled(2, true));

        assert_eq!(
            deferred.planned_row_range().unwrap(),
            filtered.planned_row_range().unwrap()
        );
        let (want_cols, want_skips) = drive(filtered);
        let (got_cols, got_skips) = drive(deferred);
        assert_eq!(got_skips, want_skips);
        assert_eq!(got_cols, want_cols);
        assert_eq!(got_cols[0], (15..=25).collect::<Vec<i64>>());
    }
}

#[test]
fn bloom_lookahead_ignores_corrupt_or_overflow_future_rg() {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{BloomFilterOptions, ParquetWriter, WriteOptions};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::DecodedFooter;
    use par1_ir::pred::{col, row_number};

    use super::{ScanOptions, ScanPoll};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::io::IoHints;
    use crate::settings::{Columns, OpenOptions, PageIndexPolicy, Rows};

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
    let base_pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    let base_decoded = base_pf.footer().materialize().unwrap();

    // Variant 1: RG 1 has negative row count (-1), making RG 2's offset unresolvable.
    // Variant 2: RG 1 has `i64::MAX - 8` rows, so RG 2 starts at `i64::MAX` and its 8
    // rows overflow `i64`.
    for bad_rg1_rows in [-1i64, i64::MAX - 8] {
        let mut rgs: Vec<_> = base_decoded.row_groups().to_vec();
        rgs[1] = rgs[1].clone().with_num_rows(bad_rg1_rows);
        let footer = ParquetFooter::from_decoded(
            Arc::new(DecodedFooter::new(
                base_decoded.properties().clone(),
                Arc::clone(base_decoded.schema_ptr()),
                rgs.into(),
            )),
            file_bytes.len() as u64,
        );
        let pf = ParquetFile::from_footer(footer, Default::default()).unwrap();

        let make_scan = || {
            let mut scan = pf
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["k"]))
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
            assert!(scan.set_row_group_filter_enabled(2, true));
            scan
        };

        // 1. Early-stopped scan (skipping/limiting before RG 2): speculative bloom
        //    lookahead on RG 0 must ignore bad future RG 2 without failing RG 0 or
        //    emitting any bloom request for RG 2.
        let mut scan = make_scan();
        assert!(matches!(scan.poll_batch().unwrap(), ScanPoll::NeedIo));
        let mut reqs = Vec::new();
        scan.drain_requests(&mut reqs);
        let bloom_rgs: Vec<Option<u32>> = reqs.iter().map(|r| r.row_group).collect();
        assert_eq!(bloom_rgs, vec![Some(0)]);

        for req in reqs {
            let slice = file_bytes.slice(req.range.start as usize..req.range.end as usize);
            scan.complete(req.id, slice).unwrap();
        }
        let mut vals = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    vals.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                    // Stop once RG 0's matching row is emitted.
                    scan.tighten_limit(0);
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => {
                    let mut more = Vec::new();
                    scan.drain_requests(&mut more);
                    for req in more {
                        let slice =
                            file_bytes.slice(req.range.start as usize..req.range.end as usize);
                        scan.complete(req.id, slice).unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        assert_eq!(vals, vec![40]);

        // 2. If execution actually continues into bad RG 2, poll_batch() surfaces the
        //    coordinate error once RG 2 is reached.
        let mut full_scan = make_scan();
        let mut full_vals = Vec::new();
        let err = loop {
            match full_scan.poll_batch() {
                Ok(ScanPoll::Ready(b)) => {
                    full_vals
                        .extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                Ok(ScanPoll::RowGroupSkipped { .. }) => {}
                Ok(ScanPoll::NeedIo) => {
                    let mut full_reqs = Vec::new();
                    full_scan.drain_requests(&mut full_reqs);
                    for req in full_reqs {
                        let slice =
                            file_bytes.slice(req.range.start as usize..req.range.end as usize);
                        full_scan.complete(req.id, slice).unwrap();
                    }
                }
                Ok(ScanPoll::Finished) => panic!("expected error when reaching bad RG 2"),
                Err(err) => break err,
            }
        };
        assert_eq!(full_vals, vec![40]);
        assert!(
            matches!(err.kind(), ParquetErrorKind::General(_)),
            "{err:?}"
        );
    }
}

#[test]
fn composition_plan_mutation_equivalence_native_drivers() {
    use std::future::Future;
    use std::io;
    use std::ops::Range;
    use std::pin::{Pin, pin};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::task::{Context, Poll, Waker};

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::convert::batch_to_arrow;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::Result;
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::pred::{col, row_group_index, row_number};
    use par1_ir::schema::IrType;
    use par1_ir::{BitBuf, IrBatch, IrColumn};

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{
        BatchFilter, ColumnFilter, DynamicPredicateSource, ScalarValue, ScanFilter, ValuePredicate,
    };
    use crate::io::{AsyncReadAt, IoFuture, IoHints, ReadAt};
    use crate::settings::{
        Columns, FetchPolicy, FooterMode, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
        VirtualColumn,
    };

    struct ReadyYield<T>(usize, Option<T>);
    impl<T> Unpin for ReadyYield<T> {}
    impl<T> Future for ReadyYield<T> {
        type Output = T;
        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if self.0 > 0 {
                self.0 -= 1;
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(self.1.take().unwrap())
            }
        }
    }

    #[derive(Clone)]
    struct YieldingBytes {
        bytes: Bytes,
        hints: IoHints,
    }
    impl ReadAt for YieldingBytes {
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
    impl AsyncReadAt for YieldingBytes {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(ReadyYield(1, Some(Ok(self.bytes.len() as u64))))
        }
        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            Box::pin(ReadyYield(1, Some(self.bytes.read_at(range))))
        }
        fn hints(&self) -> IoHints {
            self.hints
        }
    }

    fn block_on<F: Future>(fut: F) -> F::Output {
        let mut fut = pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        for _ in 0..100_000 {
            if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
                return v;
            }
        }
        panic!("async future did not complete")
    }

    struct StaticDyn(ValuePredicate, AtomicU64);
    impl DynamicPredicateSource for StaticDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            crate::filter::PredicateSnapshot::new(
                self.1.load(Ordering::Acquire),
                Some(self.0.clone()),
            )
        }
    }

    struct ModColHook(i64);
    impl ColumnFilter for ModColHook {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<BitBuf> {
            let vals = column.as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(vals.len());
            for &v in vals {
                bb.append(v.rem_euclid(self.0) != 0);
            }
            Ok(bb.finish_bit_buf())
        }
    }

    struct SumBatchHook;
    impl BatchFilter for SumBatchHook {
        fn filter(&self, batch: &IrBatch) -> Result<BitBuf> {
            let ids = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
            let rns = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
            let mut bb = BitBuilder::new(batch.num_rows());
            for (&id, &rn) in ids.iter().zip(rns) {
                bb.append((id + rn) % 4 != 0);
            }
            Ok(bb.finish_bit_buf())
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("grp", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let rg_sizes = [12usize, 16, 10, 14];
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_data_page_rows(5)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    let mut global = 0i64;
    for (rg_idx, &count) in rg_sizes.iter().enumerate() {
        let mut ids = Vec::with_capacity(count);
        let mut grps = Vec::with_capacity(count);
        let mut tags = Vec::with_capacity(count);
        for local in 0..count {
            ids.push(global * 10 + (local as i64 % 3));
            grps.push((rg_idx as i64) * 100 + local as i64);
            tags.push(match (global + rg_idx as i64) % 4 {
                0 => Some("a"),
                1 => Some("b"),
                2 => Some("c"),
                _ => None,
            });
            global += 1;
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(grps)),
                Arc::new(StringArray::from(tags)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(out);
    let src = YieldingBytes {
        bytes: file_bytes.clone(),
        hints: IoHints::REMOTE,
    };

    let drive_pull = |scan: &mut super::ParquetScan| -> Vec<RecordBatch> {
        let mut out = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => out.push(batch_to_arrow(b).unwrap()),
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        scan.complete(req.id, slice_for(&file_bytes, &req.range))
                            .unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        out
    };
    let flatten_rows = |batches: &[RecordBatch]| -> Vec<Vec<i64>> {
        if batches.is_empty() {
            return Vec::new();
        }
        let ncols = batches[0].num_columns();
        let mut cols = vec![Vec::new(); ncols];
        for b in batches {
            for (c, dst) in cols.iter_mut().enumerate() {
                if let Some(arr) = b.column(c).as_any().downcast_ref::<Int64Array>() {
                    dst.extend_from_slice(arr.values());
                }
            }
        }
        cols
    };

    let dyn_rn = Arc::new(StaticDyn(
        ValuePredicate::Range {
            lower: Some((ScalarValue::Int64(6), true)),
            upper: Some((ScalarValue::Int64(45), true)),
        },
        AtomicU64::new(1),
    ));

    let plan_rgs = [2usize, 0, 2, 1, 3];
    let toggle_rgs = [2usize, 3];

    for footer_mode in [FooterMode::Eager, FooterMode::Lazy] {
        let pf = ParquetFile::open(
            &file_bytes,
            OpenOptions::new()
                .with_footer_mode(footer_mode)
                .with_page_index(PageIndexPolicy::Required),
        )
        .unwrap();

        for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
            for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
                for with_vcols in [false, true] {
                    let make_rows = |toggle_filtered: bool| {
                        let mut b = Rows::builder();
                        for &rg in &plan_rgs {
                            if toggle_filtered || !toggle_rgs.contains(&rg) {
                                b.push_row_group(rg, ..);
                            } else {
                                b.push_row_group_unfiltered(rg, ..);
                            }
                        }
                        b.build()
                    };
                    let make_opts = |rows: Rows| {
                        let mut opts = ScanOptions::new()
                            .with_columns(Columns::names(["id", "grp"]))
                            .with_rows(rows)
                            .with_pruning(pruning)
                            .with_fetch_policy(policy)
                            .with_io_hints(IoHints::REMOTE)
                            .with_batch_size(4)
                            .with_filter(col("grp").ge(4i64))
                            .with_filter(row_number().between(2i64, 48i64))
                            .with_filter(row_group_index().is_in([0i64, 1, 2]))
                            .with_filter(ScanFilter::dynamic(
                                row_number(),
                                Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
                            ))
                            .with_filter(ScanFilter::Column {
                                column: row_number(),
                                filter: Arc::new(ModColHook(3)),
                            })
                            .with_filter(ScanFilter::Batch {
                                columns: Columns::selectors([col("id"), row_number()]),
                                filter: Arc::new(SumBatchHook),
                            });
                        if with_vcols {
                            opts = opts
                                .with_virtual_columns(vec![
                                    VirtualColumn::row_number_with_offset("rn_off", 500),
                                    VirtualColumn::row_group_index("rg"),
                                ])
                                .with_filter(col("rn_off").le(544i64));
                        }
                        opts
                    };

                    // Reference filtered-from-start and unfiltered-from-start.
                    let mut filt_scan = pf.scan(make_opts(make_rows(true))).unwrap();
                    let filt_range = filt_scan.planned_row_range().unwrap();
                    let filt_schema = Arc::clone(filt_scan.schema());
                    let filt_rows = flatten_rows(&drive_pull(&mut filt_scan));

                    let mut unfilt_scan = pf.scan(make_opts(make_rows(false))).unwrap();
                    let unfilt_range = unfilt_scan.planned_row_range().unwrap();
                    let unfilt_rows = flatten_rows(&drive_pull(&mut unfilt_scan));

                    // Direction 1: unfiltered -> enable(true) across Pull, Blocking, Async.
                    let mut en_pull = pf.scan(make_opts(make_rows(false))).unwrap();
                    assert_eq!(en_pull.planned_row_range().unwrap(), unfilt_range);
                    for &rg in &toggle_rgs {
                        assert!(en_pull.set_row_group_filter_enabled(rg, true));
                    }
                    assert_eq!(en_pull.schema(), &filt_schema);
                    assert_eq!(en_pull.planned_row_range().unwrap(), filt_range);
                    assert_eq!(flatten_rows(&drive_pull(&mut en_pull)), filt_rows);

                    let mut en_block = pf.scan(make_opts(make_rows(false))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(en_block.set_row_group_filter_enabled(rg, true));
                    }
                    let got_block: Vec<RecordBatch> = en_block
                        .into_reader(src.clone())
                        .map(|b| batch_to_arrow(b.unwrap()).unwrap())
                        .collect();
                    assert_eq!(flatten_rows(&got_block), filt_rows);

                    let mut en_async = pf.scan(make_opts(make_rows(false))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(en_async.set_row_group_filter_enabled(rg, true));
                    }
                    let mut reader = en_async.into_async_reader(src.clone());
                    let mut got_async = Vec::new();
                    while let Some(b) = block_on(reader.next_batch()).unwrap() {
                        got_async.push(batch_to_arrow(b).unwrap());
                    }
                    assert_eq!(flatten_rows(&got_async), filt_rows);

                    // Direction 2: filtered -> disable(false) across Pull, Blocking, Async.
                    let mut dis_pull = pf.scan(make_opts(make_rows(true))).unwrap();
                    assert_eq!(dis_pull.planned_row_range().unwrap(), filt_range);
                    for &rg in &toggle_rgs {
                        assert!(dis_pull.set_row_group_filter_enabled(rg, false));
                    }
                    assert_eq!(dis_pull.planned_row_range().unwrap(), unfilt_range);
                    assert_eq!(flatten_rows(&drive_pull(&mut dis_pull)), unfilt_rows);

                    let mut dis_block = pf.scan(make_opts(make_rows(true))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(dis_block.set_row_group_filter_enabled(rg, false));
                    }
                    let got_block: Vec<RecordBatch> = dis_block
                        .into_reader(src.clone())
                        .map(|b| batch_to_arrow(b.unwrap()).unwrap())
                        .collect();
                    assert_eq!(flatten_rows(&got_block), unfilt_rows);

                    let mut dis_async = pf.scan(make_opts(make_rows(true))).unwrap();
                    for &rg in &toggle_rgs {
                        assert!(dis_async.set_row_group_filter_enabled(rg, false));
                    }
                    let mut reader = dis_async.into_async_reader(src.clone());
                    let mut got_async = Vec::new();
                    while let Some(b) = block_on(reader.next_batch()).unwrap() {
                        got_async.push(batch_to_arrow(b).unwrap());
                    }
                    assert_eq!(flatten_rows(&got_async), unfilt_rows);
                }
            }
        }
    }

    // Mid-scan boundary mutation on duplicate plan `[2, 0, 2, 3]`: first RG 2
    // runs filtered, then before RG 0 starts we disable RG 2 (affecting only
    // its second occurrence) and enable RG 3.
    let pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let mid_opts = |rows: Rows| {
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_virtual_columns(vec![
                VirtualColumn::row_number("rn"),
                VirtualColumn::row_group_index("rg"),
            ])
            .with_rows(rows)
            .with_filter(col("grp").ge(203i64))
            .with_batch_size(3)
            .with_offset(1)
            .with_limit(18)
    };
    let mut expected_scan = pf
        .scan(mid_opts(
            Rows::builder()
                .row_group(2, ..)
                .row_group(0, ..)
                .row_group_unfiltered(2, ..)
                .row_group(3, ..)
                .build(),
        ))
        .unwrap();
    let expected = flatten_rows(&drive_pull(&mut expected_scan));

    let mut live = pf
        .scan(mid_opts(
            Rows::builder()
                .row_group(2, ..)
                .row_group(0, ..)
                .row_group(2, ..)
                .row_group_unfiltered(3, ..)
                .build(),
        ))
        .unwrap();
    let mut mutated = false;
    let mut got = Vec::new();
    let mut reqs = Vec::new();
    loop {
        if !mutated && live.is_at_row_group_boundary() && live.peek_row_group_index() == Some(0) {
            assert!(live.set_row_group_filter_enabled(2, false));
            assert!(live.set_row_group_filter_enabled(3, true));
            mutated = true;
        }
        match live.poll_batch().unwrap() {
            ScanPoll::Ready(b) => got.push(batch_to_arrow(b).unwrap()),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                live.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    live.complete(req.id, slice_for(&file_bytes, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert!(mutated);
    assert_eq!(flatten_rows(&got), expected);
}

#[test]
fn composition_plan_mutation_corrupt_and_overflow_emit_zero_wrong_rows() {
    use std::future::Future;
    use std::ops::Range;
    use std::pin::pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Waker};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::{ParquetErrorKind, Result};
    use par1_format::metadata::DecodedFooter;
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::pred::{col, row_number};
    use par1_ir::schema::IrType;
    use par1_ir::{BitBuf, IrColumn};

    use super::{ScanOptions, ScanPoll};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::filter::{
        ColumnFilter, DynamicPredicateSource, ScalarValue, ScanFilter, ValuePredicate,
    };
    use crate::io::{AsyncReadAt, IoFuture, ReadAt};
    use crate::settings::{
        Columns, OpenOptions, PageIndexPolicy, PruningOptions, Rows, VirtualColumn,
    };

    struct ReadyAsync(Bytes);
    impl AsyncReadAt for ReadyAsync {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(std::future::ready(Ok(self.0.len() as u64)))
        }
        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            Box::pin(std::future::ready(self.0.read_at(range)))
        }
    }

    fn poll_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("ready async source returned Pending"),
        }
    }

    struct PassAllRnDyn;
    impl DynamicPredicateSource for PassAllRnDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            crate::filter::PredicateSnapshot::new(
                1,
                Some(ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(0), true)),
                    upper: None,
                }),
            )
        }
    }

    struct PassAllRnHook;
    impl ColumnFilter for PassAllRnHook {
        fn filter(&self, column: &IrColumn, _ty: &IrType) -> Result<BitBuf> {
            let mut bb = BitBuilder::new(column.len());
            bb.append_n(column.len(), true);
            Ok(bb.finish_bit_buf())
        }
    }

    // Build a genuine 3-RG file with distinct id ranges per RG:
    // RG 0: 0..8, RG 1: 100..108, RG 2: 200..208.
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(8))
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..3i64 {
        let ids: Vec<i64> = (0..8).map(|i| rg * 100 + i).collect();
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))])
                .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(out);
    let base_pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    let base_decoded = base_pf.footer().materialize().unwrap();

    // Variant A: RG 1 corrupt (`num_rows = -1`)
    // Variant B: RG 1 = `i64::MAX - 10` -> RG 2 spans `[i64::MAX - 2, i64::MAX + 5]` (i64 overflow)
    // Variant C: RG 1 = `i64::MAX` -> RG 2 start offset `i64::MAX + 8` exceeds `i64::MAX`
    let bad_variants: &[(&str, i64)] = &[
        ("corrupt_negative_rg1", -1),
        ("overflow_span_rg2", i64::MAX - 10),
        ("overflow_start_rg2", i64::MAX),
    ];

    for &(variant_name, bad_rg1_rows) in bad_variants {
        let mut rgs: Vec<_> = base_decoded.row_groups().to_vec();
        rgs[1] = rgs[1].clone().with_num_rows(bad_rg1_rows);
        let footer = ParquetFooter::from_decoded(
            Arc::new(DecodedFooter::new(
                base_decoded.properties().clone(),
                Arc::clone(base_decoded.schema_ptr()),
                rgs.into(),
            )),
            file_bytes.len() as u64,
        );
        let pf = ParquetFile::from_footer(footer, Default::default()).unwrap();

        let filter_variants: Vec<(&str, ScanFilter)> = vec![
            ("static_virtual_pred", row_number().ge(0_i64).into()),
            (
                "dynamic_virtual",
                ScanFilter::dynamic(row_number(), Arc::new(PassAllRnDyn)),
            ),
            (
                "opaque_virtual_col",
                ScanFilter::Column {
                    column: row_number(),
                    filter: Arc::new(PassAllRnHook),
                },
            ),
        ];

        for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
            for physical_proj in [false, true] {
                for (filter_name, filter) in &filter_variants {
                    let ctx = format!(
                        "variant={variant_name} pruning={pruning:?} phys={physical_proj} filter={filter_name}"
                    );
                    let make_opts = |rows: Rows| {
                        let mut opts = ScanOptions::new()
                            .with_pruning(pruning)
                            .with_rows(rows)
                            .with_filter(filter.clone())
                            .with_batch_size(4);
                        if physical_proj {
                            opts = opts.with_columns(Columns::names(["id"]));
                        } else {
                            opts = opts
                                .with_columns(Columns::None)
                                .with_virtual_column(VirtualColumn::row_group_index("rg"));
                        }
                        opts
                    };

                    // Subcase 1: Only RG 2 planned initially unfiltered -> enable filters ->
                    // must fail `planned_row_range()` AND emit ZERO rows before failing across
                    // Pull, Blocking, and Async drivers.
                    let only_rg2 = Rows::builder().row_group_unfiltered(2, ..).build();

                    let mut pull = pf.scan(make_opts(only_rg2.clone())).unwrap();
                    assert!(pull.set_row_group_filter_enabled(2, true));
                    assert!(
                        matches!(
                            pull.planned_row_range().unwrap_err().kind(),
                            ParquetErrorKind::General(_)
                        ),
                        "{ctx}: planned_row_range must fail"
                    );
                    let mut pull_rows = 0usize;
                    let mut reqs = Vec::new();
                    let pull_err = loop {
                        match pull.poll_batch() {
                            Ok(ScanPoll::Ready(b)) => pull_rows += b.num_rows(),
                            Ok(ScanPoll::RowGroupSkipped { .. }) => {}
                            Ok(ScanPoll::NeedIo) => {
                                pull.drain_requests(&mut reqs);
                                for req in std::mem::take(&mut reqs) {
                                    pull.complete(req.id, slice_for(&file_bytes, &req.range))
                                        .unwrap();
                                }
                            }
                            Ok(ScanPoll::Finished) => panic!("{ctx}: pull must not finish Ok"),
                            Err(err) => break err,
                        }
                    };
                    assert_eq!(pull_rows, 0, "{ctx}: pull emitted wrong rows from bad RG 2");
                    assert!(
                        matches!(pull_err.kind(), ParquetErrorKind::General(_)),
                        "{ctx}: {pull_err:?}"
                    );

                    // Blocking driver
                    let mut block_scan = pf.scan(make_opts(only_rg2.clone())).unwrap();
                    assert!(block_scan.set_row_group_filter_enabled(2, true));
                    let mut block_rows = 0usize;
                    let mut block_err = None;
                    for item in block_scan.into_reader(file_bytes.clone()) {
                        match item {
                            Ok(b) => block_rows += b.num_rows(),
                            Err(err) => {
                                block_err = Some(err);
                                break;
                            }
                        }
                    }
                    assert_eq!(block_rows, 0, "{ctx}: blocking emitted wrong rows");
                    assert!(
                        matches!(
                            block_err.as_ref().map(|e| e.kind()),
                            Some(ParquetErrorKind::General(_))
                        ),
                        "{ctx}: {block_err:?}"
                    );

                    // Async driver
                    let mut async_scan = pf.scan(make_opts(only_rg2)).unwrap();
                    assert!(async_scan.set_row_group_filter_enabled(2, true));
                    let mut async_reader =
                        async_scan.into_async_reader(ReadyAsync(file_bytes.clone()));
                    let mut async_rows = 0usize;
                    let async_err = loop {
                        match poll_ready(async_reader.next_batch()) {
                            Ok(Some(b)) => async_rows += b.num_rows(),
                            Ok(None) => panic!("{ctx}: async must not finish Ok"),
                            Err(err) => break err,
                        }
                    };
                    assert_eq!(async_rows, 0, "{ctx}: async emitted wrong rows");
                    assert!(
                        matches!(async_err.kind(), ParquetErrorKind::General(_)),
                        "{ctx}: {async_err:?}"
                    );

                    // Subcase 2: Valid RG 0 filtered + RG 2 initially unfiltered; enable
                    // filters on RG 2 at the RG boundary AFTER RG 0 finishes. Only RG 0's
                    // 8 valid rows may be emitted, and ZERO rows from RG 2 before error.
                    let rg0_and_rg2 = Rows::builder()
                        .row_group(0, ..)
                        .row_group_unfiltered(2, ..)
                        .build();
                    let mut boundary_scan = pf.scan(make_opts(rg0_and_rg2)).unwrap();
                    let mut emitted_vals = Vec::new();
                    let mut enabled_rg2 = false;
                    let boundary_err = loop {
                        if !enabled_rg2
                            && boundary_scan.is_at_row_group_boundary()
                            && boundary_scan.peek_row_group_index() == Some(2)
                        {
                            assert!(boundary_scan.set_row_group_filter_enabled(2, true));
                            assert!(matches!(
                                boundary_scan.planned_row_range().unwrap_err().kind(),
                                ParquetErrorKind::General(_)
                            ));
                            enabled_rg2 = true;
                        }
                        match boundary_scan.poll_batch() {
                            Ok(ScanPoll::Ready(b)) => {
                                emitted_vals.extend_from_slice(
                                    b.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
                                );
                            }
                            Ok(ScanPoll::RowGroupSkipped { .. }) => {}
                            Ok(ScanPoll::NeedIo) => {
                                boundary_scan.drain_requests(&mut reqs);
                                for req in std::mem::take(&mut reqs) {
                                    boundary_scan
                                        .complete(req.id, slice_for(&file_bytes, &req.range))
                                        .unwrap();
                                }
                            }
                            Ok(ScanPoll::Finished) => {
                                panic!("{ctx}: boundary scan must fail on RG 2")
                            }
                            Err(err) => break err,
                        }
                    };
                    assert!(enabled_rg2, "{ctx}: boundary mutation did not run");
                    let expected_rg0: Vec<i64> = if physical_proj {
                        (0..8).collect()
                    } else {
                        vec![0; 8]
                    };
                    assert_eq!(
                        emitted_vals, expected_rg0,
                        "{ctx}: must emit only RG 0 rows and zero rows from RG 2"
                    );
                    assert!(
                        matches!(boundary_err.kind(), ParquetErrorKind::General(_)),
                        "{ctx}: {boundary_err:?}"
                    );
                }
            }
        }
    }

    // Variant D: Negative-offset output virtual column fits in `i64` on RG 1,
    // while enabling filters activates an offset-0 `row_number()` filter that
    // overflows `i64` on RG 1 -> Blocking & Async emit only RG 0's 4 rows and
    // zero rows from RG 1 before failing.
    let pf_mixed = synthetic_int64_file(&[i64::MAX - 5, 10]);
    let mixed_opts = ScanOptions::new()
        .with_columns(Columns::None)
        .with_virtual_column(VirtualColumn::row_number_with_offset("rn_neg", -100))
        .with_rows(
            Rows::builder()
                .row_group(0, 0..4)
                .row_group_unfiltered(1, ..)
                .build(),
        )
        .with_filter(col("rn_neg").ge(i64::MIN))
        .with_filter(row_number().ge(0_i64));

    let dummy = Bytes::from_static(&[0u8; 100]);
    let mut blk = pf_mixed.scan(mixed_opts.clone()).unwrap();
    assert!(blk.set_row_group_filter_enabled(1, true));
    assert!(matches!(
        blk.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));
    let mut blk_vals = Vec::new();
    let mut blk_err = None;
    for item in blk.into_reader(dummy.clone()) {
        match item {
            Ok(b) => {
                blk_vals.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap())
            }
            Err(e) => {
                blk_err = Some(e);
                break;
            }
        }
    }
    assert_eq!(blk_vals, vec![-100, -99, -98, -97]);
    assert!(matches!(
        blk_err.as_ref().map(|e| e.kind()),
        Some(ParquetErrorKind::General(_))
    ));

    let mut asy = pf_mixed.scan(mixed_opts).unwrap();
    assert!(asy.set_row_group_filter_enabled(1, true));
    let mut asy_reader = asy.into_async_reader(ReadyAsync(dummy));
    let mut asy_vals = Vec::new();
    let asy_err = loop {
        match poll_ready(asy_reader.next_batch()) {
            Ok(Some(b)) => {
                asy_vals.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap())
            }
            Ok(None) => panic!("async scan must fail on overflowing RG 1"),
            Err(e) => break e,
        }
    };
    assert_eq!(asy_vals, vec![-100, -99, -98, -97]);
    assert!(matches!(asy_err.kind(), ParquetErrorKind::General(_)));
}

#[test]
fn composition_native_virtual_non_interference_and_coordinate_equivalence() {
    use std::collections::{BTreeSet, HashMap};
    use std::future::Future;
    use std::ops::{Bound, Range};
    use std::pin::pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Waker};

    use arrow_array::{Int32Array, Int64Array, RecordBatch, StringArray, StructArray};
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType, Field, Fields, Schema};
    use bytes::Bytes;
    use par1_arrow::convert::batch_to_arrow;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::pred::{col, row_number};
    use par1_ir::schema::IrSchema;
    use par1_ir::{BitBuf, IrBatch};

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::io::{AsyncReadAt, IoFuture, ReadAt};
    use crate::settings::{
        Columns, FooterMode, GroupRows, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
        SchemaOptions, VirtualColumn,
    };

    struct ReadyAsync(Bytes);
    impl AsyncReadAt for ReadyAsync {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(std::future::ready(Ok(self.0.len() as u64)))
        }
        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            Box::pin(std::future::ready(self.0.read_at(range)))
        }
    }

    fn poll_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("ready async source returned Pending"),
        }
    }

    fn sliced_bit_buf(bits: &[bool], bit_offset: usize) -> BitBuf {
        let mut bb = BitBuilder::new(bit_offset + bits.len() + 13);
        for i in 0..bit_offset {
            bb.append(i % 2 == 0);
        }
        for &b in bits {
            bb.append(b);
        }
        for i in 0..13 {
            bb.append(i % 2 == 1);
        }
        bb.finish_bit_buf().slice(bit_offset, bits.len()).unwrap()
    }

    // Build a 3-RG file with PARQUET:field_id metadata, nullable primitives,
    // strings (decoded as Utf8View under `force_view_types(true)`), and a
    // nullable nested Struct.
    let nested_fields = Fields::from(vec![
        Field::new("w", DataType::Int32, false)
            .with_metadata(HashMap::from([("PARQUET:field_id".into(), "11".into())])),
        Field::new("lbl", DataType::Utf8, true)
            .with_metadata(HashMap::from([("PARQUET:field_id".into(), "12".into())])),
    ]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false)
            .with_metadata(HashMap::from([("PARQUET:field_id".into(), "1".into())])),
        Field::new("name", DataType::Utf8, true)
            .with_metadata(HashMap::from([("PARQUET:field_id".into(), "2".into())])),
        Field::new("info", DataType::Struct(nested_fields.clone()), true)
            .with_metadata(HashMap::from([("PARQUET:field_id".into(), "10".into())])),
    ]));

    let rg_sizes = [11usize, 13, 9];
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_data_page_rows(5)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    let mut g = 0usize;
    for (rg_idx, &n) in rg_sizes.iter().enumerate() {
        let mut ids = Vec::with_capacity(n);
        let mut names = Vec::with_capacity(n);
        let mut ws = Vec::with_capacity(n);
        let mut lbls = Vec::with_capacity(n);
        let mut valid = Vec::with_capacity(n);
        for local in 0..n {
            ids.push((g as i64) * 5 + rg_idx as i64);
            names.push((!g.is_multiple_of(3)).then(|| format!("row-{rg_idx}-{local:02}-payload")));
            if g.is_multiple_of(4) {
                valid.push(false);
                ws.push(0);
                lbls.push(None);
            } else {
                valid.push(true);
                ws.push((g as i32) * 2 - 5);
                lbls.push((local % 2 == 0).then(|| format!("lbl-{g}")));
            }
            g += 1;
        }
        let info = StructArray::try_new(
            nested_fields.clone(),
            vec![
                Arc::new(Int32Array::from(ws)),
                Arc::new(StringArray::from(lbls)),
            ],
            Some(NullBuffer::from(valid)),
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(names)),
                Arc::new(info),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(out);
    let total_rows: u64 = rg_sizes.iter().sum::<usize>() as u64;

    let pf = ParquetFile::open(
        &file_bytes,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Required)
            .with_schema(SchemaOptions::new().with_force_view_types(true)),
    )
    .unwrap();

    let drive_pull_ir = |scan: &mut super::ParquetScan| -> Vec<IrBatch> {
        let mut out = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => out.push(b),
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        scan.complete(req.id, slice_for(&file_bytes, &req.range))
                            .unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        out
    };
    let concat_ir_as_arrow = |batches: Vec<IrBatch>| -> Vec<RecordBatch> {
        batches
            .into_iter()
            .map(|b| batch_to_arrow(b).unwrap())
            .collect()
    };

    // 1. Virtual projection non-interference on Native `IrSchema` & `IrBatch`
    //    across Pull, Blocking, and Async drivers.
    let base_opts = ScanOptions::new()
        .with_columns(Columns::All)
        .with_rows(Rows::exclude_indices([0, 5, 11, 22, 32]))
        .with_filter(col("id").ge(5i64))
        .with_batch_size(5)
        .with_offset(1)
        .with_limit(20);
    let mut base_scan = pf.scan(base_opts.clone()).unwrap();
    let base_ir_schema = Arc::clone(base_scan.schema());
    let phys_count = base_ir_schema.len();
    assert_eq!(base_ir_schema.field(0).unwrap().field_id(), Some(1));
    assert_eq!(base_ir_schema.field(2).unwrap().field_id(), Some(10));
    let base_batches = concat_ir_as_arrow(drive_pull_ir(&mut base_scan));

    let vcol_opts = base_opts.with_virtual_columns(vec![
        VirtualColumn::row_number("rn"),
        VirtualColumn::row_number_with_offset("rn_pos", 10_000),
        VirtualColumn::row_number_with_offset("rn_neg", -50),
        VirtualColumn::row_group_index("rg"),
    ]);

    let strip_ir = |b: IrBatch| -> RecordBatch {
        let s = Arc::new(IrSchema::new_with_metadata(
            b.schema().fields()[..phys_count].to_vec(),
            b.schema().metadata().clone(),
        ));
        let stripped =
            IrBatch::try_new(s, b.columns()[..phys_count].to_vec(), b.num_rows()).unwrap();
        batch_to_arrow(stripped).unwrap()
    };

    let mut vc_pull = pf.scan(vcol_opts.clone()).unwrap();
    let stripped_schema = IrSchema::new_with_metadata(
        vc_pull.schema().fields()[..phys_count].to_vec(),
        vc_pull.schema().metadata().clone(),
    );
    assert_eq!(stripped_schema, *base_ir_schema);
    let vc_pull_batches: Vec<RecordBatch> = drive_pull_ir(&mut vc_pull)
        .into_iter()
        .map(strip_ir)
        .collect();
    assert_eq!(vc_pull_batches, base_batches);

    let vc_block_batches: Vec<RecordBatch> = pf
        .scan(vcol_opts.clone())
        .unwrap()
        .into_reader(file_bytes.clone())
        .map(|b| strip_ir(b.unwrap()))
        .collect();
    assert_eq!(vc_block_batches, base_batches);

    let mut vc_async_reader = pf
        .scan(vcol_opts)
        .unwrap()
        .into_async_reader(ReadyAsync(file_bytes.clone()));
    let mut vc_async_batches = Vec::new();
    while let Some(b) = poll_ready(vc_async_reader.next_batch()).unwrap() {
        vc_async_batches.push(strip_ir(b));
    }
    assert_eq!(vc_async_batches, base_batches);

    // 2. Native coordinate selection equivalences (including sliced `BitBuf`
    //    masks with non-zero bit offsets and `planned_row_range()`).
    let check_equiv = |label: &str,
                       lhs_rows: Rows,
                       lhs_filter: Option<crate::ScanFilter>,
                       rhs_rows: Rows,
                       rhs_filter: Option<crate::ScanFilter>| {
        for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
            let make = |rows: Rows, extra: Option<crate::ScanFilter>| {
                let mut opts = ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_virtual_columns(vec![
                        VirtualColumn::row_number("rn"),
                        VirtualColumn::row_group_index("rg"),
                    ])
                    .with_rows(rows)
                    .with_pruning(pruning)
                    .with_batch_size(4)
                    .with_offset(1)
                    .with_limit(12);
                if let Some(f) = extra {
                    opts = opts.with_filter(f);
                }
                opts
            };
            let mut l = pf.scan(make(lhs_rows.clone(), lhs_filter.clone())).unwrap();
            let mut r = pf.scan(make(rhs_rows.clone(), rhs_filter.clone())).unwrap();
            assert_eq!(
                l.planned_row_range().unwrap(),
                r.planned_row_range().unwrap(),
                "{label} pruning={pruning:?}: planned_row_range mismatch"
            );
            let lb = concat_ir_as_arrow(drive_pull_ir(&mut l));
            let rb = concat_ir_as_arrow(drive_pull_ir(&mut r));
            assert_eq!(lb, rb, "{label} pruning={pruning:?}: output mismatch");
        }
    };

    // Range vs row_number().in_range
    for (name, ub, ib) in [
        (
            "bounded",
            (Bound::Included(8u64), Bound::Excluded(26u64)),
            (Bound::Included(8i64), Bound::Excluded(26i64)),
        ),
        (
            "open_start",
            (Bound::Unbounded, Bound::Excluded(11u64)),
            (Bound::Unbounded, Bound::Excluded(11i64)),
        ),
        (
            "open_end",
            (Bound::Included(24u64), Bound::Unbounded),
            (Bound::Included(24i64), Bound::Unbounded),
        ),
        (
            "closed",
            (Bound::Included(11u64), Bound::Included(23u64)),
            (Bound::Included(11i64), Bound::Included(23i64)),
        ),
        (
            "empty",
            (Bound::Included(15u64), Bound::Excluded(15u64)),
            (Bound::Included(15i64), Bound::Excluded(15i64)),
        ),
        (
            "clamped",
            (Bound::Included(28u64), Bound::Excluded(total_rows + 30)),
            (
                Bound::Included(28i64),
                Bound::Excluded((total_rows + 30) as i64),
            ),
        ),
    ] {
        check_equiv(
            name,
            Rows::range(ub),
            None,
            Rows::all(),
            Some(row_number().in_range(ib).into()),
        );
    }

    // Exclude indices vs complement indices
    let deleted = vec![0u64, 10, 11, 15, 23, 24, 32, 11];
    let del_set: BTreeSet<u64> = deleted.iter().copied().collect();
    let complement: Vec<u64> = (0..total_rows).filter(|x| !del_set.contains(x)).collect();
    check_equiv(
        "exclude_indices",
        Rows::exclude_indices(deleted),
        None,
        Rows::indices(complement),
        None,
    );

    // Exclude range vs ranges
    check_equiv(
        "exclude_range",
        Rows::exclude_range(9..25),
        None,
        Rows::ranges([0..9, 25..total_rows]),
        None,
    );

    // GroupRows exclude_indices & sliced BitBuf exclude_mask vs complement
    let rg1_del: Vec<bool> = (0..13).map(|i| i % 3 == 0).collect();
    let rg1_keep: Vec<bool> = rg1_del.iter().map(|&b| !b).collect();
    check_equiv(
        "group_rows_exclude_and_bitbuf_mask",
        Rows::builder()
            .row_group(0, GroupRows::exclude_indices([0, 3, 10]))
            .row_group(1, GroupRows::exclude_mask(sliced_bit_buf(&rg1_del, 7)))
            .row_group(2, GroupRows::exclude_range(2..7))
            .build(),
        None,
        Rows::builder()
            .row_group(0, GroupRows::indices([1, 2, 4, 5, 6, 7, 8, 9]))
            .row_group(1, GroupRows::mask(sliced_bit_buf(&rg1_keep, 11)))
            .row_group(2, GroupRows::ranges([0..2, 7..9]))
            .build(),
        None,
    );
}
