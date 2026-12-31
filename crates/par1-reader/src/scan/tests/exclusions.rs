//! Exclusion-mode row selection tests (`Rows::exclude_*` and `GroupRows::exclude_*`).

use super::*;

// ============================================================================
// Exclusion-mode row selection tests (`Rows::exclude_*` / `GroupRows::exclude_*`)
// ============================================================================

#[test]
fn exclude_rows_semantics_lazy_footer_and_error_cases() {
    use arrow_array::Int32Array;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::FileMetadata;
    use par1_ir::BitBuf;
    use par1_ir::bitmap::BitBuilder;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::selection::SelectionRepr;
    use crate::settings::{Columns, FooterMode, GroupRows, OpenOptions, Rows, SchemaOptions};

    let rg_sizes = [100usize, 150, 80];
    let total_rows: usize = rg_sizes.iter().sum();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("extra", DataType::Int32, false),
    ]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut base = 0i32;
    for &count in &rg_sizes {
        let ids: Int32Array = (base..base + count as i32).collect();
        let extra: Int32Array = (base..base + count as i32).map(|v| v * 10).collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(extra)])
            .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
        base += count as i32;
    }
    writer.close().unwrap();
    let file_bytes = Bytes::from(out);

    let read_ids = |pf: &ParquetFile, rows: Rows| -> (Vec<i32>, Vec<(usize, SkipReason)>) {
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_rows(rows)
                    .with_batch_size(37),
            )
            .unwrap();
        let mut ids = Vec::new();
        let mut skips = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
                }
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        scan.complete(req.id, slice_for(&file_bytes, &req.range))
                            .unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::Finished => break,
            }
        }
        (ids, skips)
    };

    let sliced_bit_buf = |bits: &[bool], bit_offset: usize, outer_bit: bool| -> BitBuf {
        let total = bit_offset + bits.len() + 65;
        let mut b = BitBuilder::new(total);
        b.append_n(bit_offset, outer_bit);
        b.append_slice(bits);
        b.append_n(65, outer_bit);
        b.finish_bit_buf().slice(bit_offset, bits.len()).unwrap()
    };

    let all_ids: Vec<i32> = (0..total_rows as i32).collect();
    let meta = ParquetFile::open(&file_bytes, OpenOptions::default()).unwrap();

    // 1. Empty exclusions equal All and decode zero lazy column chunks during scan().
    let lazy = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let inverted_u64 = std::ops::Range { start: 80, end: 20 };
    for rows in [
        Rows::exclude_indices([]),
        Rows::exclude_ranges([]),
        Rows::exclude_ranges([inverted_u64.clone(), 15..15, 500..600]),
        Rows::exclude_mask(sliced_bit_buf(&vec![false; total_rows], 7, true)),
        Rows::exclude_mask(sliced_bit_buf(&vec![false; total_rows], 7, true).verify()),
    ] {
        let scan = lazy
            .scan(ScanOptions::new().with_rows(rows.clone()))
            .unwrap();
        assert_eq!(lazy.footer().decoded_chunk_count(), Some(0));
        assert_eq!(scan.plan.entries.len(), 3);
        assert!(
            scan.plan
                .entries
                .iter()
                .all(|e| matches!(e.selection.repr(), SelectionRepr::All(_)))
        );
        let (got, skips) = read_ids(&meta, rows);
        assert_eq!(got, all_ids);
        assert!(skips.is_empty());
    }

    // 2. All rows excluded: 0 planned RGs, 0 batches, 0 skips, 0 chunks decoded in Lazy mode.
    for rows in [
        Rows::exclude_indices(0..total_rows as u64),
        Rows::exclude_ranges(std::iter::once(0..total_rows as u64)),
        Rows::exclude_ranges([0..120, 100..260, 260..u64::MAX]),
        Rows::exclude_mask(sliced_bit_buf(&vec![true; total_rows], 5, false)),
        Rows::exclude_mask(sliced_bit_buf(&vec![true; total_rows], 5, false).verify()),
    ] {
        let lazy_all = ParquetFile::open(
            &file_bytes,
            OpenOptions::new().with_footer_mode(FooterMode::Lazy),
        )
        .unwrap();
        let (got, skips) = read_ids(&lazy_all, rows);
        assert!(got.is_empty());
        assert!(skips.is_empty());
        assert_eq!(lazy_all.footer().decoded_chunk_count(), Some(0));
    }

    // Explicit builder entries that exclude every row report SkipReason::Empty and decode 0 chunks.
    let lazy_explicit = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let (got_exp, skips_exp) = read_ids(
        &lazy_explicit,
        Rows::builder()
            .row_group(0, GroupRows::exclude_indices(0..100))
            .row_group(1, GroupRows::exclude_ranges(std::iter::once(0..usize::MAX)))
            .row_group(
                2,
                GroupRows::exclude_mask(sliced_bit_buf(&[true; 80], 3, false)),
            )
            .build(),
    );
    assert!(got_exp.is_empty());
    assert_eq!(
        skips_exp,
        vec![
            (0, SkipReason::Empty),
            (1, SkipReason::Empty),
            (2, SkipReason::Empty),
        ]
    );
    assert_eq!(lazy_explicit.footer().decoded_chunk_count(), Some(0));

    // 3. Single RG (RG 1: rows 100..250) completely excluded while RG 0 and RG 2 stay untouched.
    let rg1_mask_bits: Vec<bool> = (0..total_rows).map(|i| (100..250).contains(&i)).collect();
    let want_rg0_rg2: Vec<i32> = (0..100).chain(250..330).collect();
    for rows in [
        Rows::exclude_ranges(std::iter::once(100..250)),
        Rows::exclude_indices((100..250u64).rev()),
        Rows::exclude_mask(sliced_bit_buf(&rg1_mask_bits, 63, true)),
    ] {
        let lazy_mid = ParquetFile::open(
            &file_bytes,
            OpenOptions::new().with_footer_mode(FooterMode::Lazy),
        )
        .unwrap();
        let scan = lazy_mid
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_rows(rows.clone()),
            )
            .unwrap();
        assert_eq!(lazy_mid.footer().decoded_chunk_count(), Some(0));
        assert_eq!(scan.plan.entries.len(), 2);
        assert_eq!(scan.plan.entries[0].row_group, 0);
        assert!(matches!(
            scan.plan.entries[0].selection.repr(),
            SelectionRepr::All(100)
        ));
        assert_eq!(scan.plan.entries[1].row_group, 2);
        assert!(matches!(
            scan.plan.entries[1].selection.repr(),
            SelectionRepr::All(80)
        ));
        let (got, skips) = read_ids(&lazy_mid, rows);
        assert_eq!(got, want_rg0_rg2);
        assert!(skips.is_empty());
        // Only RG 0's and RG 2's `id` chunks (2 chunks) were decoded; RG 1 decoded 0 chunks.
        assert_eq!(lazy_mid.footer().decoded_chunk_count(), Some(2));
    }

    // 4. Unsorted / duplicate indices and boundary indices 0, total_rows - 1, and RG boundaries.
    let dup_excluded = vec![329u64, 0, 99, 100, 249, 250, 99, 0, 329, 17, 17];
    let want_after_dup: Vec<i32> = (0..total_rows as i32)
        .filter(|v| !dup_excluded.contains(&(*v as u64)))
        .collect();
    assert_eq!(
        read_ids(&meta, Rows::exclude_indices(dup_excluded)).0,
        want_after_dup
    );
    assert_eq!(
        read_ids(&meta, Rows::exclude_indices([0])).0,
        (1..total_rows as i32).collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(&meta, Rows::exclude_indices([(total_rows - 1) as u64])).0,
        (0..(total_rows - 1) as i32).collect::<Vec<_>>()
    );

    // 5. Overlapping, adjacent, contained, out-of-range, and inverted excluded ranges.
    let (got_ranges, skips_ranges) = read_ids(
        &meta,
        Rows::exclude_ranges([
            245..260,
            inverted_u64,
            10..20,
            15..25,
            25..30,
            12..14,
            500..600,
            325..400,
        ]),
    );
    let want_ranges: Vec<i32> = (0..10).chain(30..245).chain(260..325).collect();
    assert_eq!(got_ranges, want_ranges);
    assert!(skips_ranges.is_empty());

    // 6. Sliced BitBuf with non-zero bit offsets and dirty outer bits (file-wide & group-local).
    let exclude_bits: Vec<bool> = (0..total_rows)
        .map(|i| i == 0 || i == total_rows - 1 || (100..250).contains(&i) || i % 13 == 0)
        .collect();
    let want_mask: Vec<i32> = exclude_bits
        .iter()
        .enumerate()
        .filter_map(|(i, &ex)| (!ex).then_some(i as i32))
        .collect();
    for offset in [1usize, 7, 63, 65] {
        for outer in [false, true] {
            let (got, skips) = read_ids(
                &meta,
                Rows::exclude_mask(sliced_bit_buf(&exclude_bits, offset, outer)),
            );
            assert_eq!(got, want_mask, "offset={offset} outer={outer}");
            assert!(skips.is_empty());

            let (got_g, skips_g) = read_ids(
                &meta,
                Rows::builder()
                    .row_group(
                        0,
                        GroupRows::exclude_mask(sliced_bit_buf(
                            &exclude_bits[..100],
                            offset,
                            outer,
                        )),
                    )
                    .row_group(
                        1,
                        GroupRows::exclude_mask(sliced_bit_buf(
                            &exclude_bits[100..250],
                            offset,
                            outer,
                        )),
                    )
                    .row_group(
                        2,
                        GroupRows::exclude_mask(sliced_bit_buf(
                            &exclude_bits[250..330],
                            offset,
                            outer,
                        )),
                    )
                    .build(),
            );
            assert_eq!(got_g, want_mask, "group offset={offset} outer={outer}");
            assert_eq!(skips_g, vec![(1, SkipReason::Empty)]);
        }
    }

    // 7. File with a 0-row RG spliced between RG 0 (100) and RG 2 (150).
    let mut footer = meta.footer().materialize().unwrap().as_ref().clone();
    let mut zero_rg = footer.row_groups()[0].clone();
    zero_rg.set_num_rows(0);
    for c in 0..zero_rg.num_columns() {
        zero_rg.column_mut(c).set_num_values(0);
    }
    let mut rgs = footer.row_groups().to_vec();
    rgs.insert(1, zero_rg);
    footer.set_row_groups(rgs.into());
    let with_zero_rg = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(footer)),
        file_bytes.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    assert_eq!(
        read_ids(&with_zero_rg, Rows::exclude_ranges([0..98, 103..330])).0,
        vec![98, 99, 100, 101, 102]
    );
    assert_eq!(
        read_ids(&with_zero_rg, Rows::exclude_indices([99, 100, 329])).0,
        (0..330)
            .filter(|v| ![99, 100, 329].contains(v))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(
            &with_zero_rg,
            Rows::exclude_mask(sliced_bit_buf(&exclude_bits, 7, true))
        )
        .0,
        want_mask
    );
    let (zero_rg_got, zero_rg_skips) = read_ids(
        &with_zero_rg,
        Rows::builder()
            .row_group(1, GroupRows::exclude_indices([]))
            .row_group(1, GroupRows::exclude_ranges(std::iter::once(0..5)))
            .row_group(1, GroupRows::exclude_mask(sliced_bit_buf(&[], 3, true)))
            .build(),
    );
    assert!(zero_rg_got.is_empty());
    assert_eq!(
        zero_rg_skips,
        vec![
            (1, SkipReason::Empty),
            (1, SkipReason::Empty),
            (1, SkipReason::Empty),
        ]
    );

    // 8. Empty file (0 row groups, 0 rows).
    let mut empty_out = Vec::new();
    let empty_writer =
        parquet::arrow::ArrowWriter::try_new(&mut empty_out, Arc::clone(&schema), None).unwrap();
    empty_writer.close().unwrap();
    let empty_bytes = Bytes::from(empty_out);
    let empty_pf = ParquetFile::open(
        &empty_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    for rows in [
        Rows::exclude_indices([]),
        Rows::exclude_ranges([]),
        Rows::exclude_ranges(std::iter::once(0..10)),
        Rows::exclude_mask(sliced_bit_buf(&[], 5, true)),
    ] {
        let mut reader = empty_pf
            .scan(ScanOptions::new().with_rows(rows))
            .unwrap()
            .into_reader(empty_bytes.clone());
        assert!(reader.next().is_none());
    }
    assert_eq!(empty_pf.footer().decoded_chunk_count(), Some(0));

    // 9. OOB / mismatched-length error cases all return `ParquetErrorKind::InvalidInput`.
    let assert_invalid = |pf: &ParquetFile, rows: Rows, label: &str| {
        let err = pf
            .scan(ScanOptions::new().with_rows(rows))
            .expect_err(label);
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    };
    assert_invalid(
        &empty_pf,
        Rows::exclude_indices([0]),
        "empty file exclude index 0",
    );
    assert_invalid(
        &empty_pf,
        Rows::exclude_mask(sliced_bit_buf(&[false], 0, false)),
        "empty file exclude mask non-empty",
    );
    assert_invalid(
        &meta,
        Rows::exclude_indices([total_rows as u64]),
        "file exclude index == file_rows",
    );
    assert_invalid(
        &meta,
        Rows::exclude_indices([u64::MAX]),
        "file exclude index u64::MAX",
    );
    assert_invalid(
        &meta,
        Rows::builder()
            .row_group(0, GroupRows::exclude_indices([100]))
            .build(),
        "group exclude index == rg_rows",
    );
    assert_invalid(
        &meta,
        Rows::builder()
            .row_group(0, GroupRows::exclude_indices([usize::MAX]))
            .build(),
        "group exclude index usize::MAX",
    );
    assert_invalid(
        &with_zero_rg,
        Rows::builder()
            .row_group(1, GroupRows::exclude_indices([0]))
            .build(),
        "0-row group exclude index 0",
    );
    assert_invalid(
        &meta,
        Rows::exclude_mask(sliced_bit_buf(&vec![false; total_rows - 1], 0, false)),
        "file exclude mask too short",
    );
    assert_invalid(
        &meta,
        Rows::exclude_mask(sliced_bit_buf(&vec![false; total_rows + 1], 0, false)),
        "file exclude mask too long",
    );
    assert_invalid(
        &meta,
        Rows::builder()
            .row_group(
                0,
                GroupRows::exclude_mask(sliced_bit_buf(&[false; 99], 0, false)),
            )
            .build(),
        "group exclude mask too short",
    );
    assert_invalid(
        &meta,
        Rows::builder()
            .row_group(
                0,
                GroupRows::exclude_mask(sliced_bit_buf(&[false; 101], 0, false)),
            )
            .build(),
        "group exclude mask too long",
    );
}

#[test]
fn exclude_rows_interact_with_virtual_columns_filter_offset_limit_and_unfiltered_builder() {
    use arrow_array::Int64Array;
    use par1_ir::BitBuf;
    use par1_ir::bitmap::BitBuilder;

    use super::ScanOptions;
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, ScalarValue, ScanFilter, ValuePredicate};
    use crate::settings::{Columns, FooterMode, GroupRows, OpenOptions, Rows, VirtualColumn};

    let rg_sizes = [20usize, 25, 15];
    let total_rows: usize = rg_sizes.iter().sum();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("parity", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut all_rows = Vec::with_capacity(total_rows);
    let mut global_rn = 0i64;
    for (rg_idx, &count) in rg_sizes.iter().enumerate() {
        let mut ids = Vec::with_capacity(count);
        let mut parities = Vec::with_capacity(count);
        for _ in 0..count {
            let id = global_rn * 10;
            let parity = global_rn % 2;
            ids.push(id);
            parities.push(parity);
            all_rows.push((id, parity, global_rn, rg_idx as i64));
            global_rn += 1;
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(parities)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file = Bytes::from(out);
    let pf =
        ParquetFile::open(&file, OpenOptions::new().with_footer_mode(FooterMode::Lazy)).unwrap();

    // Accept either Int32 or Int64 for RowGroupIndex so sibling changes remain compatible.
    let rg_col_as_i64 = |col: &par1_ir::IrColumn| -> Vec<i64> {
        if let Some(s) = col.as_scalar_slice::<i64>() {
            s.to_vec()
        } else if let Some(s) = col.as_scalar_slice::<i32>() {
            s.iter().map(|&v| i64::from(v)).collect()
        } else {
            panic!("expected Int32 or Int64 RowGroupIndex column");
        }
    };

    let read_triples = |opts: ScanOptions| -> Vec<(i64, i64, i64)> {
        let mut out = Vec::new();
        for batch in pf.scan(opts).unwrap().into_reader(file.clone()) {
            let batch = batch.unwrap();
            let ids = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
            let rns = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
            let rgs = rg_col_as_i64(batch.column(2).unwrap());
            for ((&id, &rn), rg) in ids.iter().zip(rns).zip(rgs) {
                out.push((id, rn, rg));
            }
        }
        out
    };

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };
    let even_filter = ScanFilter::expr(crate::filter::ColumnPredicate::new(
        ColumnSelector::Name("parity".into()),
        ValuePredicate::Eq(ScalarValue::Int64(0)),
    ));

    // 1. Virtual-only Columns::None with file-wide exclusion decodes 0 column chunks.
    let mut mask_builder = BitBuilder::new(total_rows + 10);
    mask_builder.append_n(3, true);
    for i in 0..total_rows {
        mask_builder.append((20..45).contains(&i) || i % 7 == 0);
    }
    mask_builder.append_n(7, true);
    let file_ex_mask: BitBuf = mask_builder.finish_bit_buf().slice(3, total_rows).unwrap();
    let mut virt_only_got = Vec::new();
    for batch in pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_rows(Rows::exclude_mask(file_ex_mask.clone()))
                .with_batch_size(7),
        )
        .unwrap()
        .into_reader(file.clone())
    {
        let batch = batch.unwrap();
        let rns = batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
        let rgs = rg_col_as_i64(batch.column(1).unwrap());
        for (&rn, rg) in rns.iter().zip(rgs) {
            virt_only_got.push((rn, rg));
        }
    }
    assert_eq!(pf.footer().decoded_chunk_count(), Some(0));
    let virt_only_want: Vec<(i64, i64)> = all_rows
        .iter()
        .enumerate()
        .filter(|&(i, _)| !(20..45).contains(&i) && i % 7 != 0)
        .map(|(_, &(_, _, rn, rg))| (rn, rg))
        .collect();
    assert_eq!(virt_only_got, virt_only_want);

    // 2. File-wide exclude_indices / exclude_ranges / exclude_mask + Filter + OFFSET + LIMIT.
    let excluded_set: Vec<u64> = [0, 4, 10, 18, 19]
        .into_iter()
        .chain(20..45)
        .chain([46, 52, 59])
        .collect();
    let mut set_mask_b = BitBuilder::new(total_rows + 13);
    set_mask_b.append_n(5, true);
    for i in 0..total_rows {
        set_mask_b.append(excluded_set.contains(&(i as u64)));
    }
    set_mask_b.append_n(8, true);
    let set_mask = set_mask_b.finish_bit_buf().slice(5, total_rows).unwrap();

    let want_filtered: Vec<(i64, i64, i64)> = all_rows
        .iter()
        .enumerate()
        .filter(|&(i, &(_, parity, _, _))| !excluded_set.contains(&(i as u64)) && parity == 0)
        .skip(3)
        .take(7)
        .map(|(_, &(id, _, rn, rg))| (id, rn, rg))
        .collect();
    assert_eq!(want_filtered.len(), 7);

    for rows in [
        Rows::exclude_indices(excluded_set.iter().copied().rev()),
        Rows::exclude_ranges([0..1, 4..5, 10..11, 18..45, 46..47, 52..53, 59..60]),
        Rows::exclude_mask(set_mask),
    ] {
        let got = read_triples(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_rows(rows)
                .with_filter(even_filter.clone())
                .with_offset(3)
                .with_limit(7)
                .with_batch_size(4),
        );
        assert_eq!(got, want_filtered);
    }

    // 3. Rows::builder() mixing GroupRows::exclude_* with row_group_unfiltered,
    //    filter, offset, and limit.
    let mut rg2_mask_b = BitBuilder::new(30);
    rg2_mask_b.append_n(7, true);
    for i in 0..15usize {
        rg2_mask_b.append(i < 3 || i == 14);
    }
    rg2_mask_b.append_n(8, true);
    let rg2_mask = rg2_mask_b.finish_bit_buf().slice(7, 15).unwrap();

    let mixed_rows = Rows::builder()
        .row_group(0, GroupRows::exclude_indices([18, 0, 2, 18]))
        .row_group_unfiltered(2, GroupRows::exclude_mask(rg2_mask))
        .row_group(1, GroupRows::exclude_ranges([5..20, 0..2]))
        .build();
    let got_mixed = read_triples(
        ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_virtual_columns(vcols())
            .with_rows(mixed_rows)
            .with_filter(even_filter)
            .with_offset(2)
            .with_limit(15)
            .with_batch_size(5),
    );
    let want_mixed: Vec<(i64, i64, i64)> = (0..20usize)
        .filter(|i| ![0, 2, 18].contains(i) && all_rows[*i].1 == 0)
        .chain((45..60usize).filter(|i| !(45..48).contains(i) && *i != 59))
        .chain(
            (20..45usize)
                .filter(|i| !(20..22).contains(i) && !(25..40).contains(i) && all_rows[*i].1 == 0),
        )
        .skip(2)
        .take(15)
        .map(|i| {
            let (id, _, rn, rg) = all_rows[i];
            (id, rn, rg)
        })
        .collect();
    assert_eq!(got_mixed, want_mixed);
}

#[test]
fn exclude_indices_keeps_sparse_runs_and_streams_dense_to_bitmap_and_skips_pages() {
    use arrow_array::Int32Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::bitmap::BitBuilder;

    use super::builder::selection_from_excluded_sorted_local_indices_with_cap;
    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::selection::SelectionRepr;
    use crate::settings::{Columns, OpenOptions, PageIndexPolicy, Rows};

    // 1. Sparse exclusions in a 3M-row RG stay in compact `SelectionRepr::Ranges`
    //    without allocating a 3M-bit bitmap.
    let rg_rows = 3_000_000usize;
    let sparse_excluded: Vec<usize> = (1..=50).map(|i| i * 50_000).collect();
    let (sparse_sel, sparse_cap) = selection_from_excluded_sorted_local_indices_with_cap(
        rg_rows,
        sparse_excluded.iter().copied(),
    );
    assert_eq!(sparse_sel.total_rows(), rg_rows);
    assert_eq!(sparse_sel.selected_rows(), rg_rows - sparse_excluded.len());
    assert!(matches!(sparse_sel.repr(), SelectionRepr::Ranges { .. }));
    assert!(sparse_cap <= 64, "sparse cap {sparse_cap} should be O(K)");
    for &idx in &sparse_excluded {
        assert!(!sparse_sel.any_selected_in(idx..idx + 1));
        assert!(sparse_sel.any_selected_in(idx - 1..idx));
        assert!(sparse_sel.any_selected_in(idx + 1..idx + 2));
    }

    // 2. Dense alternating exclusions in a 3M-row RG spill to `SelectionRepr::Bitmap`
    //    with temporary range Vec capacity bounded by `(rg_rows / 128).next_power_of_two()`.
    let (dense_sel, dense_cap) =
        selection_from_excluded_sorted_local_indices_with_cap(rg_rows, (0..rg_rows).step_by(2));
    assert_eq!(dense_sel.total_rows(), rg_rows);
    assert_eq!(dense_sel.selected_rows(), rg_rows / 2);
    assert!(matches!(dense_sel.repr(), SelectionRepr::Bitmap(_)));
    let max_expected_cap = (rg_rows / 128).next_power_of_two();
    assert!(
        dense_cap <= max_expected_cap,
        "temp range Vec capacity {dense_cap} exceeded threshold bound {max_expected_cap}"
    );
    let spill_row = (rg_rows / 128) * 2;
    for row in [
        0,
        1,
        spill_row - 2,
        spill_row - 1,
        spill_row,
        spill_row + 1,
        1_500_000,
        1_500_001,
        rg_rows - 2,
        rg_rows - 1,
    ] {
        assert_eq!(
            dense_sel.any_selected_in(row..row + 1),
            row % 2 == 1,
            "mismatch at row {row}"
        );
    }

    // 3. Exact spill threshold boundary (rg_rows = 256 / 257 => max_ranges = 2).
    for total in [256usize, 257] {
        // 1 excluded index splits into 2 surviving runs (`<= max_ranges` -> Ranges).
        let (two_runs, _) =
            selection_from_excluded_sorted_local_indices_with_cap(total, [10].into_iter());
        assert!(matches!(two_runs.repr(), SelectionRepr::Ranges { .. }));
        assert_eq!(two_runs.selected_rows(), total - 1);

        // 2 non-adjacent interior excluded indices split into 3 surviving runs (`> max_ranges` -> Bitmap).
        let (three_runs, _) =
            selection_from_excluded_sorted_local_indices_with_cap(total, [10, 20].into_iter());
        assert!(matches!(three_runs.repr(), SelectionRepr::Bitmap(_)));
        assert_eq!(three_runs.selected_rows(), total - 2);
        assert!(three_runs.any_selected_in(0..10));
        assert!(!three_runs.any_selected_in(10..11));
        assert!(three_runs.any_selected_in(11..20));
        assert!(!three_runs.any_selected_in(20..21));
        assert!(three_runs.any_selected_in(21..total));
    }

    // 4. OffsetIndex page skipping: 3 data pages of 64 rows each (192 rows).
    //    Excluding page 1 (rows 64..128) must request ONLY pages 0 and 2.
    const ROWS: usize = 192;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from_iter_values(0..ROWS as i32))],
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
        3
    );

    let mut page1_mask_b = BitBuilder::new(ROWS);
    for i in 0..ROWS {
        page1_mask_b.append((64..128).contains(&i));
    }
    let page1_mask = page1_mask_b.finish_bit_buf();
    let want_ids: Vec<i32> = (0..64).chain(128..192).collect();

    for rows in [
        Rows::exclude_ranges(std::iter::once(64..128)),
        Rows::exclude_indices(64..128u64),
        Rows::exclude_mask(page1_mask),
    ] {
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_rows(rows)
                    .with_prefetch_bytes(0),
            )
            .unwrap();
        let mut requested_pages = Vec::new();
        let mut got_ids = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    got_ids
                        .extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i32>().unwrap());
                }
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        if let Some(page) = req.page {
                            requested_pages.push(page);
                        }
                        scan.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::Finished => break,
            }
        }
        assert_eq!(got_ids, want_ids);
        assert_eq!(
            requested_pages,
            vec![0, 2],
            "excluded page 1 must never be fetched via OffsetIndex"
        );
    }
}

#[test]
fn exclude_range_and_cumulative_virtual_column_options() {
    use std::ops::Bound;

    use arrow_array::Int64Array;
    use par1_ir::pred::col;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::settings::{Columns, FooterMode, GroupRows, OpenOptions, Rows, VirtualColumn};

    let rg_sizes = [10usize, 15, 12];
    let total: u64 = rg_sizes.iter().map(|&n| n as u64).sum();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut next_id = 0i64;
    for &count in &rg_sizes {
        let ids: Vec<i64> = (next_id..next_id + count as i64).collect();
        next_id += count as i64;
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))])
                .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file = Bytes::from(out);
    let pf =
        ParquetFile::open(&file, OpenOptions::new().with_footer_mode(FooterMode::Lazy)).unwrap();

    let read_rns = |rows: Rows| -> Vec<i64> {
        let mut rns = Vec::new();
        for batch in pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_rows(rows)
                    .with_virtual_column(VirtualColumn::row_number("rn")),
            )
            .unwrap()
            .into_reader(file.clone())
        {
            let batch = batch.unwrap();
            rns.extend_from_slice(batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
        }
        rns
    };

    let all: Vec<i64> = (0..total as i64).collect();
    assert_eq!(read_rns(Rows::exclude_range(..5)), all[5..].to_vec());
    assert_eq!(read_rns(Rows::exclude_range(..=5)), all[6..].to_vec());
    assert_eq!(read_rns(Rows::exclude_range(30..)), all[..30].to_vec());
    assert_eq!(
        read_rns(Rows::exclude_range(8..26)),
        all[..8]
            .iter()
            .chain(&all[26..])
            .copied()
            .collect::<Vec<_>>()
    );
    assert_eq!(
        read_rns(Rows::exclude_range(8..=26)),
        all[..8]
            .iter()
            .chain(&all[27..])
            .copied()
            .collect::<Vec<_>>()
    );
    assert_eq!(
        read_rns(Rows::exclude_range((
            Bound::Excluded(2),
            Bound::Included(6)
        ))),
        all[..3]
            .iter()
            .chain(&all[7..])
            .copied()
            .collect::<Vec<_>>()
    );
    assert!(read_rns(Rows::exclude_range(..)).is_empty());
    assert_eq!(read_rns(Rows::exclude_range(4..4)), all);
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "intentionally testing inverted file row exclusion range"
    )]
    let inverted_file_range = 20..5;
    assert_eq!(read_rns(Rows::exclude_range(inverted_file_range)), all);
    assert_eq!(read_rns(Rows::exclude_range(total..total + 10)), all);
    assert_eq!(read_rns(Rows::exclude_range(u64::MAX..=u64::MAX)), all);
    assert_eq!(pf.footer().decoded_chunk_count(), Some(0));

    // Per-RG `GroupRows::exclude_range` including full exclusion (`SkipReason::Empty`).
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "intentionally testing inverted group row exclusion range"
    )]
    let inverted_group_range = 8..2;
    let grp_rows = Rows::builder()
        .row_group(0, GroupRows::exclude_range(..7))
        .row_group(1, GroupRows::exclude_range(..))
        .row_group(1, GroupRows::exclude_range(3..=12))
        .row_group(2, GroupRows::exclude_range(4..))
        .row_group(2, GroupRows::exclude_range(inverted_group_range))
        .row_group(2, GroupRows::exclude_range(usize::MAX..=usize::MAX))
        .build();
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(grp_rows)
                .with_virtual_column(VirtualColumn::row_number("rn")),
        )
        .unwrap();
    let mut got_grp = Vec::new();
    let mut skips = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                got_grp.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => panic!("pure-virtual scan should not require I/O"),
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(skips, vec![(1, SkipReason::Empty)]);
    let mut want_grp: Vec<i64> = Vec::new();
    want_grp.extend(7..10);
    want_grp.extend([10, 11, 12, 23, 24]);
    want_grp.extend(25..29);
    want_grp.extend(25..37);
    want_grp.extend(25..37);
    assert_eq!(got_grp, want_grp);

    // Cumulative `with_virtual_column` and `with_virtual_columns(IntoIterator)`.
    let opts = ScanOptions::new()
        .with_columns(Columns::None)
        .with_rows(Rows::range(0..4))
        .with_virtual_column(VirtualColumn::row_number("rn0"))
        .with_virtual_columns([
            VirtualColumn::row_number_with_offset("rn_hi", 100),
            VirtualColumn::row_group_index("rg0"),
        ])
        .with_virtual_columns(std::iter::once(VirtualColumn::row_number_with_offset(
            "rn_neg", -5,
        )))
        .with_virtual_column(VirtualColumn::row_group_index("rg1"))
        .with_filter(col("rn_hi").ge(101i64))
        .with_filter(col("rn_neg").le(-3i64));
    let reader = pf.scan(opts).unwrap().into_reader(file);
    assert_eq!(
        reader
            .schema()
            .fields()
            .iter()
            .map(|f| f.name())
            .collect::<Vec<_>>(),
        vec!["rn0", "rn_hi", "rg0", "rn_neg", "rg1"]
    );
    let batches: Vec<_> = reader.collect::<crate::Result<_>>().unwrap();
    assert_eq!(batches.len(), 1);
    let b = &batches[0];
    assert_eq!(
        b.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
        &[1, 2]
    );
    assert_eq!(
        b.column(1).unwrap().as_scalar_slice::<i64>().unwrap(),
        &[101, 102]
    );
    assert_eq!(
        b.column(2).unwrap().as_scalar_slice::<i64>().unwrap(),
        &[0, 0]
    );
    assert_eq!(
        b.column(3).unwrap().as_scalar_slice::<i64>().unwrap(),
        &[-4, -3]
    );
    assert_eq!(
        b.column(4).unwrap().as_scalar_slice::<i64>().unwrap(),
        &[0, 0]
    );
}
