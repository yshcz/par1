//! Tests of [`RowGroupDecoder`] and [`ParquetScan`] internals: batches cut
//! short by a column whose 32-bit offsets would overflow, request tracking,
//! adaptive filter ordering, and sparse window coalescing.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, LargeBinaryArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::metadata::{MetadataOptions, decode_footer};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::prelude::*;

use super::BoundColumn;
use crate::decode::{Resident, RowBudget, RowGroupDecoder};
use crate::leaf::FlatLeafDecoder;
use crate::leaf::tests::{TestChunk, byte_limited_reader};
use crate::value::{ChunkDecodeInfo, ChunkOptions};

/// A file of one row group of a `Utf8`, a `LargeBinary` and a `Utf8`
/// column, with nulls, and the arrow-rs reader's batch of it.
fn file(rng: &mut StdRng, rows: usize) -> (Bytes, RecordBatch) {
    let text = |rng: &mut StdRng| -> StringArray {
        (0..rows)
            .map(|_| {
                let len = rng.random_range(0..30);
                rng.random_bool(0.9).then(|| {
                    (0..len)
                        .map(|_| rng.random_range('a'..='z'))
                        .collect::<String>()
                })
            })
            .collect()
    };
    let a = text(rng);
    let c = text(rng);
    let b: LargeBinaryArray = (0..rows)
        .map(|_| {
            let len = rng.random_range(0..50);
            Some((0..len).map(|_| rng.random()).collect::<Vec<u8>>())
        })
        .collect();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::LargeBinary, false),
            Field::new("c", DataType::Utf8, true),
        ])),
        vec![Arc::new(a), Arc::new(b), Arc::new(c)],
    )
    .unwrap();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(50)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let expected = ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .with_batch_size(rows)
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    (file, expected)
}

/// The chunks of row group 0 of `file`.
fn chunks(file: &Bytes) -> Vec<TestChunk> {
    let meta = decode_footer(file, &MetadataOptions::new()).unwrap();
    let rg = &meta.row_groups()[0];
    (0..rg.num_columns())
        .map(|i| {
            let c = rg.column(i);
            let start = match c.dictionary_page_offset() {
                Some(d) if d > 0 && d < c.data_page_offset() => d,
                _ => c.data_page_offset(),
            } as usize;
            let len = c.total_compressed_size() as usize;
            TestChunk {
                data: file.slice(start..start + len),
                column: Arc::clone(meta.schema().column(i)),
                meta: ChunkDecodeInfo::from_metadata(c, start as u64).unwrap(),
                rows: rg.num_rows() as usize,
            }
        })
        .collect()
}

#[test]
fn a_batch_is_cut_to_its_shortest_column() {
    let mut rng = StdRng::seed_from_u64(11);
    let rows = 2000;
    let (file, expected) = file(&mut rng, rows);
    let schema = expected.schema();
    for limits in [
        [usize::MAX; 3],
        [40, usize::MAX, usize::MAX],
        [usize::MAX, 70, usize::MAX],
        [40, 70, 25],
        [13, 13, 13],
        [1, 1000, 1],
    ] {
        for (batch_size, range) in [(64, 0..rows), (7, 0..rows), (500, 0..1234), (1, 0..90)] {
            let chunks = chunks(&file);
            let columns: Vec<BoundColumn> = chunks
                .iter()
                .zip(schema.fields())
                .map(|(chunk, field)| {
                    BoundColumn::flat(
                        0,
                        Arc::clone(&chunk.column),
                        par1_arrow::type_from_arrow_checked(field.data_type()).unwrap(),
                    )
                })
                .collect();
            let decoders: Vec<FlatLeafDecoder> = chunks
                .iter()
                .zip(&columns)
                .zip(limits)
                .map(|((chunk, column), limit)| match limit {
                    usize::MAX => FlatLeafDecoder::try_new(
                        chunk.data.clone(),
                        &chunk.column,
                        &chunk.meta,
                        &column.ir_type,
                        &ChunkOptions::default(),
                    )
                    .unwrap(),
                    limit => byte_limited_reader(
                        chunk,
                        &par1_arrow::convert::type_to_arrow(&column.ir_type).unwrap(),
                        limit,
                    ),
                })
                .collect();
            let task = RowGroupDecoder::from_open_decoders(
                range.clone(),
                Arc::new(par1_arrow::schema_from_arrow(&schema).unwrap()),
                columns.into(),
                decoders,
                batch_size,
            );
            let batches = as_arrow_batches(task);
            let mut at = 0;
            let mut short = 0;
            for batch in &batches {
                let n = batch.num_rows();
                assert!(n > 0 && n <= batch_size);
                short += usize::from(n < batch_size && at + n < range.end);
                let want: Vec<ArrayRef> =
                    expected.columns().iter().map(|c| c.slice(at, n)).collect();
                for (got, want) in batch.columns().iter().zip(&want) {
                    assert_eq!(got.as_ref(), want.as_ref(), "{limits:?} {batch_size}");
                }
                at += n;
            }
            assert_eq!(at, range.end, "{limits:?} {batch_size}");
            if limits[0] == 13 && batch_size == 64 {
                assert!(short > 0, "no batch was cut short");
            }
        }
    }
}

fn as_arrow_batches(mut rg: RowGroupDecoder) -> Vec<RecordBatch> {
    let mut convert =
        par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(rg.schema())).unwrap();
    let mut budget = RowBudget::default();
    let mut out = Vec::new();
    while let Some(batch) = rg.step_resident(Resident::for_test(), &mut budget, None) {
        out.push(convert.convert(batch.unwrap()).unwrap());
    }
    out
}

/// A 2-row-group, 3-column (`id`, `a`, `b`) Parquet file for `ParquetScan`
/// request/prefetch tests, plus the full decoded batches.
fn two_rg_file() -> (Bytes, Vec<RecordBatch>) {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, false),
    ]));
    let options = WriteOptions::new().with_max_row_group_rows(Some(20));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
    let mut expected = Vec::new();
    for rg in 0..2i64 {
        let base = rg * 100;
        let ids: Int64Array = (0..20).map(|i| base + i).collect();
        let a: Int64Array = (0..20).map(|i| (base + i) * 3).collect();
        let b: StringArray = (0..20).map(|i| Some(format!("rg{rg}-v{i}"))).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(ids), Arc::new(a), Arc::new(b)],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        expected.push(batch);
    }
    writer.finish().unwrap();
    (Bytes::from(out), expected)
}

#[test]
fn native_reader_batches_use_the_registered_callback_and_projected_schema() {
    use crate::{ColumnSelector, Columns, Filter, ParquetFile, ScanOptions};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::schema::IrType;

    let (file, _) = two_rg_file();
    let meta = ParquetFile::open(&file, Default::default()).unwrap();
    let evaluator = |column: &par1_ir::IrColumn, data_type: &IrType| {
        assert_eq!(*data_type, IrType::Int64);
        let values = column.as_scalar_slice::<i64>().expect("expected INT64");
        let mut selected = BitBuilder::new(column.len());
        for value in values {
            selected.append(value % 2 == 0);
        }
        Ok(selected.finish_bit_buf())
    };
    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(Filter::Column {
                    column: ColumnSelector::Name("id".into()),
                    filter: Arc::new(evaluator),
                })
                .with_batch_size(7),
        )
        .unwrap()
        .into_reader(file);
    let schema = Arc::clone(reader.schema());
    let mut seen = Vec::new();
    for batch in reader.by_ref() {
        let batch = batch.unwrap();
        assert_eq!(schema.as_ref(), batch.schema());
        let values = batch.column(0).unwrap();
        let lanes = values.as_scalar_slice::<i64>().expect("expected INT64");
        seen.extend_from_slice(lanes);
    }
    assert_eq!(
        seen,
        (0..20)
            .chain(100..120)
            .filter(|v| v % 2 == 0)
            .collect::<Vec<_>>()
    );
    assert!(reader.next().is_none());
}

#[test]
fn limit_ended_row_group_does_not_sample_predicate_hit_rate() {
    use super::ScanPoll;
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::scan::ScanOptions;
    use crate::settings::OpenOptions;
    use crate::{FetchPolicy, PruningOptions};

    let (file, _) = two_rg_file();
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
        for (limit, expected) in [(Some(1), None), (None, Some(0.5))] {
            let mut options = ScanOptions::new()
                .with_fetch_policy(policy)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("id".into()),
                    pred: Predicate::Eq(ScalarValue::Int64(0)),
                    null_allowed: false,
                });
            if let Some(limit) = limit {
                options = options.with_limit(limit);
            }
            let mut decoder = meta.scan(options).unwrap();
            let mut emitted = 0;
            loop {
                match decoder.poll_batch().unwrap() {
                    ScanPoll::Ready(batch) => emitted += batch.num_rows(),
                    ScanPoll::NeedIo => {
                        let mut requests = Vec::new();
                        decoder.drain_requests(&mut requests);
                        assert!(!requests.is_empty());
                        for req in requests {
                            decoder
                                .complete(req.id, slice_for(&file, &req.range))
                                .unwrap();
                        }
                    }
                    ScanPoll::RowGroupSkipped { .. } => {}
                    ScanPoll::Finished => break,
                }
            }
            assert_eq!(emitted, 1, "policy={policy:?} limit={limit:?}");
            assert_eq!(
                decoder.adaptive.row_group_hit_rate(),
                expected,
                "policy={policy:?} limit={limit:?}"
            );
        }
    }
}

#[test]
fn terminal_payload_truncation_keeps_pre_limit_page_feedback() {
    use arrow_array::{BooleanArray, Int32Array};
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::row_group::FetchPhase;
    use super::{ScanPhase, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::scan::ScanOptions;
    use crate::settings::{OpenOptions, PageIndexPolicy};
    use crate::{Columns, FetchPolicy, PruningOptions};

    const ROWS: usize = 192;
    let schema = Arc::new(Schema::new(vec![
        Field::new("keep", DataType::Boolean, false),
        Field::new("id", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(BooleanArray::from_iter((0..ROWS).map(|i| Some(i % 8 == 1)))),
            Arc::new(Int32Array::from_iter_values((0..ROWS).map(|i| i as i32))),
        ],
    )
    .unwrap();
    let options = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(64)
        .with_statistics(StatisticsLevel::Page);
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, schema, options).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let meta = ParquetFile::open(&file, open).unwrap();
    assert_eq!(
        meta.page_index()
            .unwrap()
            .offset_index(0, 1)
            .unwrap()
            .page_locations()
            .len(),
        3
    );
    let mut decoder = meta
        .scan(
            ScanOptions::new()
                .with_batch_size(ROWS)
                .with_prefetch_bytes(0)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_columns(Columns::names(["id"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("keep".into()),
                    pred: Predicate::Eq(ScalarValue::Bool(true)),
                    null_allowed: false,
                })
                .with_limit(2),
        )
        .unwrap();
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => {
                assert_eq!(batch.num_rows(), 2);
                break;
            }
            ScanPoll::NeedIo => {
                let mut requests = Vec::new();
                decoder.drain_requests(&mut requests);
                assert!(!requests.is_empty());
                for req in requests {
                    if req.column == Some(1) {
                        assert_eq!(req.page, Some(0));
                    }
                    decoder
                        .complete(req.id, slice_for(&file, &req.range))
                        .unwrap();
                }
            }
            other => panic!("expected first batch, got {other:?}"),
        }
    }
    let ScanPhase::Reading(stage) = &decoder.active else {
        panic!("expected active filter-first stage");
    };
    assert!(matches!(stage.phase, FetchPhase::OnDemand));
    assert_eq!(
        stage.decoder.filter_metrics()[0].rows_out,
        (ROWS / 8) as u64
    );
    assert_eq!(stage.decoder.pages_survival_ratio(), Some(1.0));
}

fn slice_for(file: &Bytes, range: &std::ops::Range<u64>) -> Bytes {
    file.slice(range.start as usize..range.end as usize)
}

/// A 2-row-group, 3-column (`id`, `a`, `b`) uncompressed-dictionary-off Parquet
/// file with 2 data pages (10 rows each) per column chunk and attached page
/// indexes for `FilterFirst` request/prefetch tests.
fn two_rg_indexed_file() -> (Bytes, Vec<RecordBatch>) {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, false),
    ]));
    let options = WriteOptions::new()
        .with_dictionary(false)
        .with_max_row_group_rows(Some(20))
        .with_data_page_rows(10)
        .with_statistics(StatisticsLevel::Page);
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
    let mut expected = Vec::new();
    for rg in 0..2i64 {
        let base = rg * 100;
        let ids: Int64Array = (0..20).map(|i| base + i).collect();
        let a: Int64Array = (0..20).map(|i| (base + i) * 3).collect();
        let b: StringArray = (0..20).map(|i| Some(format!("rg{rg}-v{i}"))).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(ids), Arc::new(a), Arc::new(b)],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        expected.push(batch);
    }
    writer.finish().unwrap();
    (Bytes::from(out), expected)
}

fn filter_first_prefetch_options(filter_a: bool) -> crate::scan::ScanOptions {
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::io::IoHints;
    use crate::{Columns, FetchPolicy, PruningOptions, ScanOptions};

    let mut filters = vec![Filter::Pred {
        column: ColumnSelector::Name("id".into()),
        pred: Predicate::NotEq(ScalarValue::Int64(-1)),
        null_allowed: false,
    }];
    if filter_a {
        filters.push(Filter::Pred {
            column: ColumnSelector::Name("a".into()),
            pred: Predicate::NotEq(ScalarValue::Int64(-1)),
            null_allowed: false,
        });
    }
    ScanOptions::new()
        .with_fetch_policy(FetchPolicy::FilterFirst)
        .with_pruning(PruningOptions::DECODE_ONLY)
        .with_io_hints(IoHints::LOCAL)
        .with_batch_size(10)
        .with_window_bytes(10 * 1024)
        .with_prefetch_bytes(1024 * 1024)
        .with_columns(Columns::names(["id", "a", "b"]))
        .with_filters(filters)
}

#[test]
fn declined_prefetch_recovers_via_single_required_upgrade() {
    use super::ScanPoll;
    use crate::file::ParquetFile;
    use crate::io::IoIntent;
    use crate::settings::{OpenOptions, PageIndexPolicy};

    let (file, expected) = two_rg_indexed_file();
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    assert_eq!(
        meta.page_index()
            .unwrap()
            .offset_index(0, 0)
            .unwrap()
            .page_locations()
            .len(),
        2
    );

    // Manual protocol: decline window-1 filter Prefetch, verify no immediate
    // re-issue, complete window-0 Required pages and emit batch 0, then verify
    // single fresh Required upgrade on window-1 poll without duplicating before drain.
    let mut decoder = meta.scan(filter_first_prefetch_options(false)).unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].intent, IoIntent::Required);
    assert_eq!(reqs[0].column, Some(0));
    assert_eq!(reqs[0].page, Some(0));
    assert_eq!(reqs[1].intent, IoIntent::Prefetch);
    assert_eq!(reqs[1].column, Some(0));
    assert_eq!(reqs[1].page, Some(1));
    let len0 = reqs[0].range.end - reqs[0].range.start;
    let len1 = reqs[1].range.end - reqs[1].range.start;
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len0 + len1);

    // Declining a Prefetch succeeds without failing the decoder and does NOT
    // enqueue a replacement Prefetch immediately.
    decoder.decline(reqs[1].id).unwrap();
    let mut immediate = Vec::new();
    decoder.drain_requests(&mut immediate);
    assert!(
        immediate.is_empty(),
        "declined prefetch must not immediately re-issue: {immediate:?}"
    );
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len0);

    // Complete window-0 filter page, then window-0 payload pages to emit batch 0.
    decoder
        .complete(reqs[0].id, slice_for(&file, &reqs[0].range))
        .unwrap();
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, len0);

    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut payload0 = Vec::new();
    decoder.drain_requests(&mut payload0);
    assert!(!payload0.is_empty());
    assert!(
        !payload0
            .iter()
            .any(|r| r.column == Some(0) && r.page == Some(1)),
        "declined window-1 filter page must not be requested during window-0 payload fetch"
    );
    for r in &payload0 {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    let ScanPoll::Ready(batch0) = decoder.poll_batch().unwrap() else {
        panic!("expected window-0 batch");
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch0).unwrap(),
        expected[0].slice(0, 10)
    );

    // Advancing to window 1 upgrades declined `id` page 1 once to a fresh
    // Required request; a second poll before draining must not enqueue a duplicate.
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut upgraded = Vec::new();
    decoder.drain_requests(&mut upgraded);
    let id_p1: Vec<_> = upgraded
        .iter()
        .filter(|r| r.column == Some(0) && r.page == Some(1))
        .collect();
    assert_eq!(id_p1.len(), 1);
    assert_ne!(id_p1[0].id, reqs[1].id);
    assert_eq!(id_p1[0].intent, IoIntent::Required);
    assert_eq!(id_p1[0].range, reqs[1].range);
    let upgraded_bytes: u64 = upgraded.iter().map(|r| r.range.end - r.range.start).sum();
    assert_eq!(
        decoder.memory_usage().in_flight_request_bytes,
        upgraded_bytes
    );

    for r in &upgraded {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    let batch1 = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => {
                let mut more = Vec::new();
                decoder.drain_requests(&mut more);
                for r in &more {
                    decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
                }
            }
            other => panic!("expected window-1 batch, got {other:?}"),
        }
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch1).unwrap(),
        expected[0].slice(10, 10)
    );
}

#[test]
fn failed_prefetch_recovers_like_decline_while_required_failures_end_read() {
    use std::io;

    use super::ScanPoll;
    use crate::file::ParquetFile;
    use crate::io::IoIntent;
    use crate::scan::ScanOptions;
    use crate::settings::{OpenOptions, PageIndexPolicy};

    let (file, expected) = two_rg_indexed_file();
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();

    // 1. Failed Prefetch counts as declined: no error, no immediate re-issue,
    //    upgrades to fresh Required on next poll, and completes without error.
    let mut decoder = meta.scan(filter_first_prefetch_options(false)).unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].intent, IoIntent::Required);
    assert_eq!(reqs[1].intent, IoIntent::Prefetch);
    let len0 = reqs[0].range.end - reqs[0].range.start;

    decoder.fail(reqs[1].id, io::Error::other("transient prefetch failure"));
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len0);
    let mut immediate = Vec::new();
    decoder.drain_requests(&mut immediate);
    assert!(immediate.is_empty());

    decoder
        .complete(reqs[0].id, slice_for(&file, &reqs[0].range))
        .unwrap();
    // Finish window 0 (payload pages + batch 0).
    let batch0 = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => {
                let mut more = Vec::new();
                decoder.drain_requests(&mut more);
                for r in &more {
                    decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
                }
            }
            other => panic!("expected window-0 batch, got {other:?}"),
        }
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch0).unwrap(),
        expected[0].slice(0, 10)
    );

    // Advancing to window 1 upgrades the failed prefetch to a fresh Required request.
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut upgraded = Vec::new();
    decoder.drain_requests(&mut upgraded);
    let id_p1: Vec<_> = upgraded
        .iter()
        .filter(|r| r.column == Some(0) && r.page == Some(1))
        .collect();
    assert_eq!(id_p1.len(), 1);
    assert_ne!(id_p1[0].id, reqs[1].id);
    assert_eq!(id_p1[0].intent, IoIntent::Required);
    for r in &upgraded {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    let batch1 = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => {
                let mut more = Vec::new();
                decoder.drain_requests(&mut more);
                for r in &more {
                    decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
                }
            }
            other => panic!("expected window-1 batch, got {other:?}"),
        }
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch1).unwrap(),
        expected[0].slice(10, 10)
    );

    // 2. Declined Required still fails the read immediately and on next poll.
    let mut dec_req = meta.scan(ScanOptions::default()).unwrap();
    assert!(matches!(dec_req.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs = Vec::new();
    dec_req.drain_requests(&mut reqs);
    assert!(matches!(
        (dec_req.decline(reqs[0].id)).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
    ));
    assert!(matches!(
        (dec_req.poll_batch()).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
    ));

    // 3. Failed Required still fails the next poll with `ParquetError::Io`.
    let mut fail_req = meta.scan(ScanOptions::default()).unwrap();
    assert!(matches!(fail_req.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs = Vec::new();
    fail_req.drain_requests(&mut reqs);
    fail_req.fail(reqs[0].id, io::Error::other("disk read error"));
    assert!(matches!(
        (fail_req.poll_batch()).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::Io(_))
    ));
}

#[test]
fn abandoned_prefetch_and_required_requests_preserve_memory_accounting() {
    use std::io;

    use super::{ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::io::IoIntent;
    use crate::settings::{OpenOptions, PageIndexPolicy};

    let (file, _) = two_rg_indexed_file();
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();

    // Case 1: skip_row_group abandons both Prefetch and Required in-flight
    // requests and drops buffered bytes from already-completed slots.
    let mut decoder = meta.scan(filter_first_prefetch_options(true)).unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 4);
    let req_id = &reqs[0];
    let req_a = &reqs[1];
    let pre_id = &reqs[2];
    let pre_a = &reqs[3];
    assert_eq!(req_id.intent, IoIntent::Required);
    assert_eq!(req_a.intent, IoIntent::Required);
    assert_eq!(pre_id.intent, IoIntent::Prefetch);
    assert_eq!(pre_a.intent, IoIntent::Prefetch);
    let len_req_id = req_id.range.end - req_id.range.start;
    let len_req_a = req_a.range.end - req_a.range.start;
    let len_pre_id = pre_id.range.end - pre_id.range.start;
    let len_pre_a = pre_a.range.end - pre_a.range.start;

    // Complete one required slot so `buffered_compressed_bytes` is non-zero before skip.
    decoder
        .complete(req_a.id, slice_for(&file, &req_a.range))
        .unwrap();
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, len_req_a);
    assert_eq!(
        decoder.memory_usage().in_flight_request_bytes,
        len_req_id + len_pre_id + len_pre_a
    );

    assert!(decoder.skip_row_group(0));
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
    assert_eq!(
        decoder.memory_usage().in_flight_request_bytes,
        len_req_id + len_pre_id + len_pre_a
    );

    // Abandoned Prefetch answered via `decline`/`complete` and abandoned Required via `fail`.
    decoder.decline(pre_id.id).unwrap();
    assert_eq!(
        decoder.memory_usage().in_flight_request_bytes,
        len_req_id + len_pre_a
    );
    decoder.fail(req_id.id, io::Error::other("late failure"));
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len_pre_a);
    decoder
        .complete(pre_a.id, slice_for(&file, &pre_a.range))
        .unwrap();
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert!(matches!(
        decoder.poll_batch().unwrap(),
        ScanPoll::RowGroupSkipped {
            row_group: 0,
            reason: SkipReason::CallerSkipped
        }
    ));

    // Case 2: tighten_limit(0) abandons requests without error and accepts
    // late `complete` replies on abandoned Prefetch/Required requests.
    let mut decoder = meta.scan(filter_first_prefetch_options(false)).unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    let total: u64 = reqs.iter().map(|r| r.range.end - r.range.start).sum();
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, total);

    decoder.tighten_limit(0);
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, total);
    for r in &reqs {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
}

#[test]
fn duplicate_row_group_plan_routes_strictly_by_plan_idx() {
    use std::io;

    use super::{ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::io::IoIntent;
    use crate::settings::{OpenOptions, PageIndexPolicy};

    let (file, expected) = two_rg_indexed_file();
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();

    // Plan [0, 1, 1]: abandon plan_idx=0 (RG 0) while keeping its drained
    // requests in flight, then process plan_idx=1 (first RG 1) and plan_idx=2
    // (second RG 1) with independent `plan_idx` ownership and late answers to
    // plan_idx=0's abandoned requests arriving mid-flight.
    let mut decoder = meta
        .scan(filter_first_prefetch_options(true).with_rows(crate::Rows::row_groups([0, 1, 1])))
        .unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert_eq!(decoder.active.plan_idx(), Some(0));
    let mut rg0_reqs = Vec::new();
    decoder.drain_requests(&mut rg0_reqs);
    assert_eq!(rg0_reqs.len(), 4);
    assert!(decoder.skip_row_group(0));
    assert!(matches!(
        decoder.poll_batch().unwrap(),
        ScanPoll::RowGroupSkipped {
            row_group: 0,
            reason: SkipReason::CallerSkipped
        }
    ));

    // Occurrence 1 (plan_idx = 1, row_group = 1).
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert_eq!(decoder.active.plan_idx(), Some(1));
    let mut occ1_reqs = Vec::new();
    decoder.drain_requests(&mut occ1_reqs);
    assert_eq!(occ1_reqs.len(), 4);
    assert!(
        occ1_reqs
            .iter()
            .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 1)
    );

    // Late answers to abandoned plan_idx=0 must NOT mutate plan_idx=1.
    decoder
        .complete(rg0_reqs[0].id, slice_for(&file, &rg0_reqs[0].range))
        .unwrap();
    decoder.decline(rg0_reqs[2].id).unwrap();
    decoder.fail(rg0_reqs[1].id, io::Error::other("stale"));
    decoder
        .complete(rg0_reqs[3].id, slice_for(&file, &rg0_reqs[3].range))
        .unwrap();
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);

    // Decline prefetches (page 1), complete required (page 0), drain window 0,
    // then upgrade declined page 1 to Required on window 1.
    decoder.decline(occ1_reqs[2].id).unwrap();
    decoder.decline(occ1_reqs[3].id).unwrap();
    for r in &occ1_reqs[..2] {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    let batch1_0 = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => {
                let mut more = Vec::new();
                decoder.drain_requests(&mut more);
                assert!(
                    more.iter()
                        .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 1)
                );
                for r in &more {
                    decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
                }
            }
            other => panic!("expected window-0 batch for plan_idx=1, got {other:?}"),
        }
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch1_0).unwrap(),
        expected[1].slice(0, 10)
    );
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut up1 = Vec::new();
    decoder.drain_requests(&mut up1);
    assert!(
        up1.iter()
            .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 1)
    );
    assert!(up1.iter().any(|r| r.column == Some(0)
        && r.page == Some(1)
        && r.intent == IoIntent::Required
        && r.id != occ1_reqs[2].id));
    for r in &up1 {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    let batch1_1 = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => {
                let mut more = Vec::new();
                decoder.drain_requests(&mut more);
                assert!(
                    more.iter()
                        .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 1)
                );
                for r in &more {
                    decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
                }
            }
            other => panic!("expected window-1 batch for plan_idx=1, got {other:?}"),
        }
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch1_1).unwrap(),
        expected[1].slice(10, 10)
    );

    // Occurrence 2 (plan_idx = 2, row_group = 1): fail prefetch, upgrade and complete.
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert_eq!(decoder.active.plan_idx(), Some(2));
    let mut occ2_reqs = Vec::new();
    decoder.drain_requests(&mut occ2_reqs);
    assert_eq!(occ2_reqs.len(), 4);
    assert!(
        occ2_reqs
            .iter()
            .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 2)
    );
    decoder.fail(occ2_reqs[2].id, io::Error::other("prefetch fail"));
    decoder.decline(occ2_reqs[3].id).unwrap();
    for r in &occ2_reqs[..2] {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    let batch2_0 = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => {
                let mut more = Vec::new();
                decoder.drain_requests(&mut more);
                assert!(
                    more.iter()
                        .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 2)
                );
                for r in &more {
                    decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
                }
            }
            other => panic!("expected window-0 batch for plan_idx=2, got {other:?}"),
        }
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch2_0).unwrap(),
        expected[1].slice(0, 10)
    );
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut up2 = Vec::new();
    decoder.drain_requests(&mut up2);
    assert!(
        up2.iter()
            .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 2)
    );
    assert!(up2.iter().any(|r| r.column == Some(0)
        && r.page == Some(1)
        && r.intent == IoIntent::Required
        && r.id != occ2_reqs[2].id));
    for r in &up2 {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    let batch2_1 = loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => break b,
            ScanPoll::NeedIo => {
                let mut more = Vec::new();
                decoder.drain_requests(&mut more);
                assert!(
                    more.iter()
                        .all(|r| decoder.tracker.get(r.id).unwrap().key.plan_idx() == 2)
                );
                for r in &more {
                    decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
                }
            }
            other => panic!("expected window-1 batch for plan_idx=2, got {other:?}"),
        }
    };
    assert_eq!(
        par1_arrow::convert::batch_to_arrow(batch2_1).unwrap(),
        expected[1].slice(10, 10)
    );
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::Finished));
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
}

#[test]
fn filter_first_request_ledger_counts_undrained_and_in_flight_bytes() {
    use super::ScanPoll;
    use crate::file::ParquetFile;
    use crate::io::IoIntent;
    use crate::settings::{OpenOptions, PageIndexPolicy};

    let (file, _) = two_rg_indexed_file();
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let oi = meta.page_index().unwrap().offset_index(0, 0).unwrap();
    let locs = oi.page_locations();
    let len0 = locs[0].compressed_page_size() as u64;
    let len1 = locs[1].compressed_page_size() as u64;
    assert!(len0 > 0 && len1 > 0);

    // Budget fits page 1 alone, but NOT undrained required page 0 + prefetched page 1.
    let mut tight = meta
        .scan(filter_first_prefetch_options(false).with_prefetch_bytes(len0 + len1 - 1))
        .unwrap();
    assert!(matches!(tight.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert_eq!(tight.tracker.pending_bytes(), len0);
    assert_eq!(tight.tracker.in_flight_bytes(), 0);
    assert_eq!(tight.tracker.total_committed_bytes(), len0);
    let mut reqs = Vec::new();
    tight.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].intent, IoIntent::Required);
    assert_eq!(tight.tracker.pending_bytes(), 0);
    assert_eq!(tight.tracker.in_flight_bytes(), len0);

    // Increasing the budget by 1 byte admits window 1's prefetch alongside undrained page 0.
    let mut exact = meta
        .scan(filter_first_prefetch_options(false).with_prefetch_bytes(len0 + len1))
        .unwrap();
    assert!(matches!(exact.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert_eq!(exact.tracker.pending_bytes(), len0 + len1);
    assert_eq!(exact.tracker.total_committed_bytes(), len0 + len1);
    let mut reqs = Vec::new();
    exact.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].intent, IoIntent::Required);
    assert_eq!(reqs[1].intent, IoIntent::Prefetch);
    assert_eq!(exact.tracker.pending_bytes(), 0);
    assert_eq!(exact.tracker.in_flight_bytes(), len0 + len1);
}

#[test]
fn sparse_buffered_bytes_drop_after_pages_are_consumed() {
    use super::row_group::FetchPhase;
    use super::{ScanPhase, ScanPoll};
    use crate::file::ParquetFile;
    use crate::settings::{OpenOptions, PageIndexPolicy};

    let (file, _) = two_rg_indexed_file();
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let mut decoder = meta
        .scan(filter_first_prefetch_options(false).with_prefetch_bytes(0))
        .unwrap();

    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut filter_reqs = Vec::new();
    decoder.drain_requests(&mut filter_reqs);
    assert_eq!(filter_reqs.len(), 1);
    let id_len0 = filter_reqs[0].range.end - filter_reqs[0].range.start;
    decoder
        .complete(filter_reqs[0].id, slice_for(&file, &filter_reqs[0].range))
        .unwrap();

    // Flushing window 0's filter page leaves it accounted until window 0 commits.
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let ScanPhase::Reading(stage) = &decoder.active else {
        panic!("expected active FilterFirst stage");
    };
    assert!(matches!(stage.phase, FetchPhase::OnDemand));
    assert_eq!(
        stage.decoder.buffered_bytes_with(decoder.plan.budget),
        id_len0
    );

    let mut payload_reqs = Vec::new();
    decoder.drain_requests(&mut payload_reqs);
    assert_eq!(payload_reqs.len(), 2);
    let payload_len0: u64 = payload_reqs
        .iter()
        .map(|r| r.range.end - r.range.start)
        .sum();
    for r in &payload_reqs {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }

    let ScanPoll::Ready(batch) = decoder.poll_batch().unwrap() else {
        panic!("expected window 0 batch");
    };
    assert_eq!(batch.num_rows(), 10);
    assert_eq!(decoder.peek_row_group_index(), Some(1));
    let ScanPhase::Reading(stage) = &decoder.active else {
        panic!("expected FilterFirst stage paused before window 1");
    };
    assert!(matches!(stage.phase, FetchPhase::OnDemand));
    assert_eq!(stage.decoder.buffered_bytes_with(decoder.plan.budget), 0);
    assert_eq!(
        stage.decoder.metrics().compressed_bytes_consumed,
        id_len0 + payload_len0
    );
}

#[test]
fn adaptive_cold_start_tier_size_and_registration_tiebreak() {
    use std::sync::atomic::{AtomicU64, Ordering};

    use arrow_array::{Int32Array, Int64Array};
    use par1_arrow::writer::ParquetWriter;
    use par1_format::metadata::{ColumnChunkMetadata, PageEncodingStats, RowGroupMetadata};
    use par1_format::types::{Encoding, PageType};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::{BitBuf, IrBatch};

    use crate::decode::{AdaptiveFeedback, FilterMetrics, cold_filter_keys, rank_adaptive_filters};
    use crate::file::ParquetFile;
    use crate::filter::compile::{CompileCtl, FilterPlan};
    use crate::filter::{
        ColumnFilter, ColumnSelector, DynamicFilter, Filter, FilterOrder, Predicate, ScalarValue,
    };
    use crate::settings::Columns;
    use crate::settings::OpenOptions;

    struct DummyArrayFilter;
    impl ColumnFilter for DummyArrayFilter {
        fn filter(
            &self,
            values: &par1_ir::IrColumn,
            _data_type: &par1_ir::schema::IrType,
        ) -> par1_format::errors::Result<BitBuf> {
            let mut mask = BitBuilder::new(values.len());
            mask.append_n(values.len(), true);
            Ok(mask.finish_bit_buf())
        }
    }

    struct StubDyn(AtomicU64);
    impl DynamicFilter for StubDyn {
        fn generation(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }
        fn current(&self) -> Option<Predicate> {
            None
        }
    }

    // Build a 6-column file covering dictionary, fixed-width, and variable-width columns.
    let schema = Arc::new(Schema::new(vec![
        Field::new("null_col", DataType::Int32, true),
        Field::new("dict_small", DataType::Utf8, false),
        Field::new("dict_large", DataType::Utf8, false),
        Field::new("fixed_small", DataType::Int32, false),
        Field::new("fixed_large", DataType::Int64, false),
        Field::new("varlen_plain", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), None, Some(3), Some(4)])),
            Arc::new(StringArray::from(vec!["a", "a", "b", "b"])),
            Arc::new(StringArray::from(vec!["x", "y", "x", "y"])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
            Arc::new(Int64Array::from(vec![100, 200, 300, 400])),
            Arc::new(StringArray::from(vec!["s0", "s1", "s2", "s3"])),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut out, schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let bytes = Bytes::from(out);
    let meta = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // Synthesize controlled RowGroupMetadata sizes & encoding_stats to verify
    // every cold-start tier, compressed-size tie-break, and registration tie-break.
    let make_chunk = |size: i64, dict: bool| -> ColumnChunkMetadata {
        let mut c = ColumnChunkMetadata::default();
        c.set_total_compressed_size(size);
        if dict {
            c.set_dictionary_page_offset(Some(4));
            c.set_encoding_stats(Some(vec![
                PageEncodingStats::new(PageType::DICTIONARY_PAGE, Encoding::PLAIN, 1),
                PageEncodingStats::new(PageType::DATA_PAGE, Encoding::RLE_DICTIONARY, 1),
            ]));
        } else {
            c.set_encoding_stats(Some(vec![PageEncodingStats::new(
                PageType::DATA_PAGE,
                Encoding::PLAIN,
                1,
            )]));
        }
        c
    };
    let rg_meta = RowGroupMetadata::from_columns([
        make_chunk(9000, false), // 0: null_col
        make_chunk(200, true),   // 1: dict_small
        make_chunk(800, true),   // 2: dict_large
        make_chunk(300, false),  // 3: fixed_small
        make_chunk(300, false),  // 4: fixed_large (same compressed size as fixed_small)
        make_chunk(150, false),  // 5: varlen_plain (smaller size, but BYTE_ARRAY tier 3)
    ]);

    let dyn_src = Arc::new(StubDyn(AtomicU64::new(0)));
    // Register in mixed order to verify complete cold-start sorting.
    let filters = vec![
        // id 0: Batch (tier 5)
        Filter::Batch {
            columns: Columns::names(["fixed_small", "varlen_plain"]),
            filter: Arc::new(|batch: &IrBatch| {
                let mut mask = BitBuilder::new(batch.num_rows());
                mask.append_n(batch.num_rows(), true);
                Ok(mask.finish_bit_buf())
            }),
        },
        // id 1: Column hook (tier 4)
        Filter::Column {
            column: ColumnSelector::Name("fixed_small".into()),
            filter: Arc::new(DummyArrayFilter),
        },
        // id 2: Variable-width PLAIN BYTE_ARRAY (tier 3, size 150)
        Filter::Pred {
            column: ColumnSelector::Name("varlen_plain".into()),
            pred: Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"s1"))),
            null_allowed: false,
        },
        // id 3: Fixed-width PLAIN (tier 2, size 300, id 3)
        Filter::Pred {
            column: ColumnSelector::Name("fixed_large".into()),
            pred: Predicate::Eq(ScalarValue::Int64(200)),
            null_allowed: false,
        },
        // id 4: Fixed-width PLAIN (tier 2, size 300, id 4 -> tie-breaks after id 3)
        Filter::Pred {
            column: ColumnSelector::Name("fixed_small".into()),
            pred: Predicate::Eq(ScalarValue::Int32(20)),
            null_allowed: false,
        },
        // id 5: Dict-encoded (tier 1, size 800)
        Filter::Pred {
            column: ColumnSelector::Name("dict_large".into()),
            pred: Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"x"))),
            null_allowed: false,
        },
        // id 6: Dict-encoded (tier 1, size 200 -> before id 5)
        Filter::Pred {
            column: ColumnSelector::Name("dict_small".into()),
            pred: Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"a"))),
            null_allowed: false,
        },
        // id 7: IsNull (tier 0, even though compressed size is 9000)
        Filter::Pred {
            column: ColumnSelector::Name("null_col".into()),
            pred: Predicate::IsNull,
            null_allowed: false,
        },
        // id 8: Dynamic on dict_small (tier 1, size 200, id 8 -> after id 6)
        Filter::Dynamic {
            column: ColumnSelector::Name("dict_small".into()),
            source: Arc::clone(&dyn_src) as Arc<dyn DynamicFilter>,
        },
    ];

    let ctl = CompileCtl {
        parquet_schema: meta.parquet_schema(),
        mapping: meta.leaf_mapping().mapping(),
        virtual_columns: &[],
        utf8_replace: false,
    };
    let compiled = FilterPlan::compile(&ctl, &filters, FilterOrder::Adaptive).unwrap();
    let synthetic_footer = par1_format::metadata::DecodedFooter::new(
        meta.footer().properties().clone(),
        Arc::clone(meta.footer().schema_ptr()),
        Arc::from([rg_meta]),
    );
    let mut rg_chunks = crate::file::footer::RowGroupChunkCache::new();
    let keys = cold_filter_keys(
        &compiled,
        par1_format::metadata::FooterView::from_eager(&synthetic_footer),
        0,
        &mut rg_chunks,
    )
    .unwrap();

    // Expected cold-start order:
    // tier 0: id 7 (IsNull)
    // tier 1 (dict): id 6 (200B), id 8 (200B, reg tiebreak), id 5 (800B)
    // tier 2 (fixed): id 3 (300B, id 3), id 4 (300B, id 4)
    // tier 3 (varlen): id 2 (150B)
    // tier 4 (Column hook): id 1
    // tier 5 (Batch): id 0
    let cold_order = rank_adaptive_filters(&keys, &[]);
    assert_eq!(cold_order, vec![7, 6, 8, 5, 3, 4, 2, 1, 0]);

    // Runtime feedback ranking:
    // - Filter 2 (varlen) drops 95% of rows fast -> moves to #1 (Bucket 0)
    // - Filter 3 (fixed) drops 50% of rows at same per-row cost -> #2 (Bucket 0)
    // - Filter 7 (IsNull) drops 0% of rows -> pushed to end (Bucket 2)
    // - Filter 8 (Dynamic) drops 0% of rows -> Bucket 2, until generation increments
    let mut fb = AdaptiveFeedback::default();
    let mut metrics = vec![FilterMetrics::default(); filters.len()];
    let mut eval_rows = vec![0u64; filters.len()];
    metrics[7] = FilterMetrics {
        rows_in: 1000,
        rows_out: 1000,
        run_nanos: 1000,
    };
    eval_rows[7] = 1000;
    metrics[8] = FilterMetrics {
        rows_in: 1000,
        rows_out: 1000,
        run_nanos: 500,
    };
    eval_rows[8] = 1000;
    metrics[3] = FilterMetrics {
        rows_in: 1000,
        rows_out: 500,
        run_nanos: 2000,
    };
    eval_rows[3] = 1000;
    // Filter 2 ran second after Filter 3 cut rows_in to 500, scanned full 1000-row
    // window in 2000 ns (same 2 ns/row), and dropped 475/500 (95% drop rate).
    metrics[2] = FilterMetrics {
        rows_in: 500,
        rows_out: 25,
        run_nanos: 2000,
    };
    eval_rows[2] = 1000;

    fb.sync_dynamic_generations(&compiled);
    fb.record_filter_metrics(&metrics, &eval_rows);

    let learned = fb.rank_filters(&keys);
    // Bucket 0: 2 (cost/drop = 2.0 / 0.95 = 2.105) before 3 (2.0 / 0.50 = 4.0)
    // Bucket 1 (unobserved): cold order [6, 5, 4, 1, 0]
    // Bucket 2 (0-drop): 8 (0.5 ns/row) before 7 (1.0 ns/row)
    assert_eq!(learned, vec![2, 3, 6, 5, 4, 1, 0, 8, 7]);

    // Advancing dynamic filter generation resets its stale 0-drop bucket back to Bucket 1.
    dyn_src.0.store(1, Ordering::SeqCst);
    fb.sync_dynamic_generations(&compiled);
    let after_gen = fb.rank_filters(&keys);
    assert_eq!(after_gen, vec![2, 3, 6, 8, 5, 4, 1, 0, 7]);

    // Coarse timer (run_nanos == 0) still ranks higher drop rate first, and
    // repeating record_filter_metrics / record_survival_ratio stays bounded and finite.
    let mut coarse = AdaptiveFeedback::default();
    let coarse_m = vec![
        FilterMetrics {
            rows_in: 500,
            rows_out: 450,
            run_nanos: 0,
        },
        FilterMetrics {
            rows_in: 500,
            rows_out: 10,
            run_nanos: 0,
        },
    ];
    for _ in 0..500 {
        coarse.record_filter_metrics(&coarse_m, &[500, 500]);
        coarse.record_survival_ratio(0.25);
    }
    coarse.record_survival_ratio(f64::NAN);
    coarse.record_survival_ratio(f64::INFINITY);
    assert!((coarse.survival_ratio().unwrap() - 0.25).abs() < 1e-9);
    let two_keys = &keys[..2];
    assert_eq!(coarse.rank_filters(two_keys), vec![1, 0]);
}

/// A one-row-group file of `key`, `gate`, `id` and long `s` strings in
/// small PLAIN pages: `key == 0` on every 37th row except in a band of
/// rows that no window of which survives, `gate == 0` on even rows.
fn sparse_filter_file(rows: i64) -> Bytes {
    use arrow_array::{Int32Array, Int64Array};
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("gate", DataType::Int32, false),
        Field::new("id", DataType::Int64, false),
        Field::new("s", DataType::Utf8, false),
    ]));
    let options = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(500);
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
    let key: Int32Array = (0..rows)
        .map(|i| i32::from(i % 37 != 0 || (2000..5000).contains(&i)))
        .collect();
    let gate: Int32Array = (0..rows).map(|i| (i % 2) as i32).collect();
    let id: Int64Array = (0..rows).collect();
    let s: StringArray = (0..rows)
        .map(|i| Some(format!("value-{i:08}-long-enough")))
        .collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(key), Arc::new(gate), Arc::new(id), Arc::new(s)],
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    Bytes::from(out)
}

#[test]
fn sparse_filtered_windows_read_output_columns_once_per_batch() {
    use arrow_array::{Int64Array, StringViewArray};
    use par1_ir::IrData;

    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, FilterOrder, Predicate, ScalarValue};
    use crate::scan::ScanOptions;
    use crate::settings::{OpenOptions, SchemaOptions};
    use crate::{Columns, FetchPolicy, PruningOptions};

    const ROWS: i64 = 20_000;
    const BATCH: usize = 128;
    let file = sparse_filter_file(ROWS);
    let config = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let meta = ParquetFile::open(&file, config).unwrap();
    let want: Vec<i64> = (0..ROWS)
        .filter(|i| i % 37 == 0 && !(2000..5000).contains(i) && i % 2 == 0)
        .collect();
    let eq = |column: &str| Filter::Pred {
        column: ColumnSelector::Name(column.into()),
        pred: Predicate::Eq(ScalarValue::Int32(0)),
        null_allowed: false,
    };

    for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
        for limit in [None, Some(want.len() - 3)] {
            let mut options = ScanOptions::new()
                .with_columns(Columns::names(["id", "s"]))
                .with_filters([eq("key"), eq("gate")])
                .with_filter_order(order)
                .with_fetch_policy(FetchPolicy::RowGroup)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(BATCH)
                // Windows of a few rows, most of them without a survivor
                .with_window_bytes(512);
            if let Some(limit) = limit {
                options = options.with_limit(limit);
            }
            let mut reader = meta.scan(options).unwrap().into_reader(file.clone());
            let mut convert =
                par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(reader.schema()))
                    .unwrap();
            let (mut ids, mut strings) = (Vec::new(), Vec::new());
            for batch in reader.by_ref() {
                let batch = batch.unwrap();
                assert!(batch.num_rows() <= BATCH);
                let IrData::Utf8View(leaf) = batch.column(1).unwrap().data() else {
                    panic!("expected views")
                };
                let buffers = leaf.buffers();
                if limit.is_none() {
                    // Read once over all joined windows: one packed buffer,
                    // not one per window
                    assert!(buffers.len() <= 1, "{order:?}: {} buffers", buffers.len());
                }
                let batch = convert.convert(batch).unwrap();
                let id = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                ids.extend(id.values().iter().copied());
                let s = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                strings.extend(s.iter().map(|v| v.unwrap().to_owned()));
            }
            let want = &want[..limit.unwrap_or(want.len())];
            assert_eq!(ids, want, "{order:?} {limit:?}");
            let want_strings: Vec<String> = want
                .iter()
                .map(|i| format!("value-{i:08}-long-enough"))
                .collect();
            assert_eq!(strings, want_strings, "{order:?} {limit:?}");
        }
    }
}

#[test]
fn sparse_filtered_windows_join_with_filter_and_output_columns() {
    use arrow_array::{Int32Array, Int64Array, StringViewArray};
    use par1_arrow::writer::{ParquetWriter, WriteOptions};
    use par1_ir::IrData;

    use crate::file::ParquetFile;
    use crate::filter::{
        ColumnFilter, ColumnSelector, Filter, FilterOrder, Predicate, ScalarValue,
    };
    use crate::scan::ScanOptions;
    use crate::settings::{OpenOptions, SchemaOptions};
    use crate::{Columns, FetchPolicy, PruningOptions};

    struct ContainsMarker;
    impl ColumnFilter for ContainsMarker {
        fn filter(
            &self,
            column: &par1_ir::IrColumn,
            _data_type: &par1_ir::schema::IrType,
        ) -> par1_format::errors::Result<par1_ir::BitBuf> {
            let IrData::Utf8View(view) = column.data() else {
                panic!("expected View column");
            };
            let len = column.len();
            let mut out = par1_ir::bitmap::BitBuilder::new(len);
            for i in 0..len {
                out.append(view.value(i).as_bytes().windows(6).any(|w| w == b"needle"));
            }
            Ok(out.finish_bit_buf())
        }
    }

    const ROWS: i64 = 4_000;
    const BATCH: usize = 128;
    let schema = Arc::new(Schema::new(vec![
        Field::new("gate", DataType::Int32, false),
        Field::new("url", DataType::Utf8, false),
        Field::new("phrase", DataType::Utf8, false),
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    // 1000 rows * ~140B = ~140 KiB per PLAIN page (> 64 KiB compaction cutoff).
    let options = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(1000)
        .with_data_page_bytes(1024 * 1024);
    let pad = "x".repeat(120);
    let gate: Int32Array = (0..ROWS)
        .map(|i| i32::from((1000..2200).contains(&i) || i % 2 != 0))
        .collect();
    let url: StringArray = (0..ROWS)
        .map(|i| {
            if i % 41 == 0 {
                Some(format!("https://example.org/needle/{i:06}/{pad}"))
            } else {
                Some(format!("https://example.org/normal/{i:06}/{pad}"))
            }
        })
        .collect();
    let phrase: StringArray = (0..ROWS)
        .map(|i| {
            if i % 37 == 0 {
                Some(format!("query-{i:06}-{pad}"))
            } else {
                Some(String::new())
            }
        })
        .collect();
    let id: Int64Array = (0..ROWS).collect();
    let payload: StringArray = (0..ROWS)
        .map(|i| Some(format!("payload-{i:06}-long-enough")))
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(gate),
            Arc::new(url),
            Arc::new(phrase),
            Arc::new(id),
            Arc::new(payload),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, schema, options).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(out);

    let config = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let meta = ParquetFile::open(&file, config).unwrap();

    // Case 1: Materialized FilterAndOutput (`url` via Column hook) + FilterOnly
    // (`gate == 0` creating empty windows where `url` stays Undecoded) +
    // OutputOnly (`id`, `payload`).
    let want_case1: Vec<i64> = (0..ROWS)
        .filter(|i| !(1000..2200).contains(i) && i % 2 == 0 && i % 41 == 0)
        .collect();
    assert!(want_case1.len() > 20 && want_case1.len() < BATCH);
    for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
        for batch_bytes in [64 << 20, 4096] {
            let mut reader = meta
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["url", "id", "payload"]))
                        .with_filters([
                            Filter::Pred {
                                column: ColumnSelector::Name("gate".into()),
                                pred: Predicate::Eq(ScalarValue::Int32(0)),
                                null_allowed: false,
                            },
                            Filter::Column {
                                column: ColumnSelector::Name("url".into()),
                                filter: Arc::new(ContainsMarker),
                            },
                        ])
                        .with_filter_order(order)
                        .with_fetch_policy(FetchPolicy::RowGroup)
                        .with_pruning(PruningOptions::DECODE_ONLY)
                        .with_batch_size(BATCH)
                        .with_batch_bytes(batch_bytes)
                        .with_window_bytes(2048),
                )
                .unwrap()
                .into_reader(file.clone());
            let mut convert =
                par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(reader.schema()))
                    .unwrap();
            let (mut got_urls, mut got_ids, mut got_payloads) =
                (Vec::new(), Vec::new(), Vec::new());
            let mut batches_seen = 0usize;
            for batch in reader.by_ref() {
                let batch = batch.unwrap();
                batches_seen += 1;
                if batch_bytes == (64 << 20) {
                    let IrData::Utf8View(p_leaf) = batch.column(2).unwrap().data() else {
                        panic!("expected views for payload");
                    };
                    let p_bufs = p_leaf.buffers();
                    // OutputOnly `payload` read once over all joined windows.
                    assert!(
                        p_bufs.len() <= 1,
                        "case1 {order:?}: payload had {} buffers",
                        p_bufs.len()
                    );
                    let IrData::Utf8View(u_leaf) = batch.column(0).unwrap().data() else {
                        panic!("expected views for url");
                    };
                    let u_bufs = u_leaf.buffers();
                    let u_buf_bytes: usize = u_bufs.iter().map(|b| b.len()).sum();
                    // Sparse FilterAndOutput `url` compacted away the ~140 KiB page buffers.
                    assert!(
                        u_buf_bytes < 16 * 1024,
                        "case1 {order:?}: url retained {u_buf_bytes} bytes"
                    );
                }
                let batch = convert.convert(batch).unwrap();
                let urls = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                got_urls.extend(urls.iter().map(|v| v.unwrap().to_owned()));
                let ids = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                got_ids.extend(ids.values().iter().copied());
                let payloads = batch
                    .column(2)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                got_payloads.extend(payloads.iter().map(|v| v.unwrap().to_owned()));
            }
            if batch_bytes == (64 << 20) {
                assert_eq!(batches_seen, 1, "case1 {order:?}: expected 1 joined batch");
            }
            assert_eq!(got_ids, want_case1, "case1 {order:?} bytes={batch_bytes}");
            assert_eq!(
                got_urls,
                want_case1
                    .iter()
                    .map(|i| format!("https://example.org/needle/{i:06}/{pad}"))
                    .collect::<Vec<_>>(),
                "case1 {order:?} bytes={batch_bytes}"
            );
            assert_eq!(
                got_payloads,
                want_case1
                    .iter()
                    .map(|i| format!("payload-{i:06}-long-enough"))
                    .collect::<Vec<_>>(),
                "case1 {order:?} bytes={batch_bytes}"
            );
        }
    }

    // Case 2: Selected FilterAndOutput (`phrase <> ''` via FilterMode::Select) +
    // OutputOnly (`id`, `payload`).
    let want_case2: Vec<i64> = (0..ROWS).filter(|i| i % 37 == 0).collect();
    assert!(want_case2.len() > 80 && want_case2.len() < BATCH);
    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["phrase", "id", "payload"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("phrase".into()),
                    pred: Predicate::NotEq(ScalarValue::Bytes(Bytes::new())),
                    null_allowed: false,
                })
                .with_fetch_policy(FetchPolicy::RowGroup)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(BATCH)
                .with_window_bytes(4096),
        )
        .unwrap()
        .into_reader(file);
    let mut convert =
        par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(reader.schema())).unwrap();
    let (mut got_phrases, mut got_ids, mut got_payloads) = (Vec::new(), Vec::new(), Vec::new());
    let mut batches_seen = 0usize;
    for batch in reader.by_ref() {
        let batch = batch.unwrap();
        batches_seen += 1;
        let IrData::Utf8View(p_leaf) = batch.column(2).unwrap().data() else {
            panic!("expected views for payload");
        };
        let p_bufs = p_leaf.buffers();
        assert!(
            p_bufs.len() <= 1,
            "case2: payload had {} buffers",
            p_bufs.len()
        );
        let batch = convert.convert(batch).unwrap();
        let phrases = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        got_phrases.extend(phrases.iter().map(|v| v.unwrap().to_owned()));
        let ids = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        got_ids.extend(ids.values().iter().copied());
        let payloads = batch
            .column(2)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        got_payloads.extend(payloads.iter().map(|v| v.unwrap().to_owned()));
    }
    assert_eq!(batches_seen, 1, "case2: expected 1 joined batch");
    assert_eq!(got_ids, want_case2);
    assert_eq!(
        got_phrases,
        want_case2
            .iter()
            .map(|i| format!("query-{i:06}-{pad}"))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        got_payloads,
        want_case2
            .iter()
            .map(|i| format!("payload-{i:06}-long-enough"))
            .collect::<Vec<_>>()
    );
}

#[test]
fn remote_bloom_filters_are_batched_across_row_groups() {
    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::io::{IoHints, IoIntent};
    use crate::settings::OpenOptions;
    use crate::settings::PruningOptions;
    use arrow_array::Int64Array;

    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let props = parquet::file::properties::WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_bloom_filter_enabled(true)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props)).unwrap();
    for _ in 0..3 {
        let keys: Int64Array = (0..100).map(|i| i * 2).collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(keys)]).unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::new()).unwrap();
    assert_eq!(meta.num_row_groups(), 3);
    assert!(
        (0..3).all(|rg| {
            meta.footer_view()
                .try_column(rg, 0)
                .unwrap()
                .bloom_filter_length()
                .is_some_and(|len| len > 0)
        }),
        "expected explicit bloom filter lengths"
    );

    let miss_filter = Filter::Pred {
        column: ColumnSelector::Name("k".into()),
        pred: Predicate::Eq(ScalarValue::Int64(77)),
        null_allowed: false,
    };
    let slice_req =
        |range: &std::ops::Range<u64>| file.slice(range.start as usize..range.end as usize);

    // Remote scan without limit batches all three row groups into one round:
    // front row group Required, upcoming row groups Prefetch.
    let mut dec = meta
        .scan(
            ScanOptions::new()
                .with_filter(miss_filter.clone())
                .with_pruning(PruningOptions::ALL)
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();
    assert!(matches!(dec.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut reqs = Vec::new();
    dec.drain_requests(&mut reqs);
    let summary: Vec<(Option<u32>, IoIntent)> =
        reqs.iter().map(|r| (r.row_group, r.intent)).collect();
    assert_eq!(
        summary,
        vec![
            (Some(0), IoIntent::Required),
            (Some(1), IoIntent::Prefetch),
            (Some(2), IoIntent::Prefetch),
        ]
    );
    for req in std::mem::take(&mut reqs) {
        dec.complete(req.id, slice_req(&req.range)).unwrap();
    }
    let mut skipped = Vec::new();
    loop {
        match dec.poll_batch().unwrap() {
            ScanPoll::RowGroupSkipped { row_group, reason } => skipped.push((row_group, reason)),
            ScanPoll::Finished => break,
            ScanPoll::NeedIo => panic!("expected all row groups resolved in one bloom round"),
            ScanPoll::Ready(_) => panic!("unexpected matching batch"),
        }
    }
    assert_eq!(
        skipped,
        vec![
            (0, SkipReason::BloomPruned),
            (1, SkipReason::BloomPruned),
            (2, SkipReason::BloomPruned),
        ]
    );

    // Declining a prefetched bloom filter omits it from cache and retries it as
    // Required when that row group reaches the front, while keeping cached peers.
    let mut dec = meta
        .scan(
            ScanOptions::new()
                .with_filter(miss_filter.clone())
                .with_pruning(PruningOptions::ALL)
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();
    assert!(matches!(dec.poll_batch().unwrap(), ScanPoll::NeedIo));
    dec.drain_requests(&mut reqs);
    for req in std::mem::take(&mut reqs) {
        if req.row_group == Some(1) {
            dec.decline(req.id).unwrap();
        } else {
            dec.complete(req.id, slice_req(&req.range)).unwrap();
        }
    }
    assert!(matches!(
        dec.poll_batch().unwrap(),
        ScanPoll::RowGroupSkipped {
            row_group: 0,
            reason: SkipReason::BloomPruned
        }
    ));
    assert!(matches!(dec.poll_batch().unwrap(), ScanPoll::NeedIo));
    dec.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        (reqs[0].row_group, reqs[0].intent),
        (Some(1), IoIntent::Required)
    );
    let retry = reqs.pop().unwrap();
    dec.complete(retry.id, slice_req(&retry.range)).unwrap();
    assert!(matches!(
        dec.poll_batch().unwrap(),
        ScanPoll::RowGroupSkipped {
            row_group: 1,
            reason: SkipReason::BloomPruned
        }
    ));
    assert!(matches!(
        dec.poll_batch().unwrap(),
        ScanPoll::RowGroupSkipped {
            row_group: 2,
            reason: SkipReason::BloomPruned
        }
    ));
    assert!(matches!(dec.poll_batch().unwrap(), ScanPoll::Finished));

    // Active row limit, in-memory hints, and concurrency == 1 stay single-RG.
    for opts in [
        ScanOptions::new()
            .with_filter(miss_filter.clone())
            .with_pruning(PruningOptions::ALL)
            .with_io_hints(IoHints::REMOTE)
            .with_limit(1),
        ScanOptions::new()
            .with_filter(miss_filter.clone())
            .with_pruning(PruningOptions::ALL)
            .with_io_hints(IoHints::IN_MEMORY),
        ScanOptions::new()
            .with_filter(miss_filter)
            .with_pruning(PruningOptions::ALL)
            .with_io_hints(IoHints::REMOTE.with_concurrency(1)),
    ] {
        let mut dec = meta.scan(opts).unwrap();
        assert!(matches!(dec.poll_batch().unwrap(), ScanPoll::NeedIo));
        dec.drain_requests(&mut reqs);
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            (reqs[0].row_group, reqs[0].intent),
            (Some(0), IoIntent::Required)
        );
        reqs.clear();
    }

    // Matching equality query returns all three rows across the three row groups.
    let mut dec = meta
        .scan(
            ScanOptions::new()
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("k".into()),
                    pred: Predicate::Eq(ScalarValue::Int64(42)),
                    null_allowed: false,
                })
                .with_pruning(PruningOptions::ALL)
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();
    let mut rows_out = 0usize;
    let mut bloom_rounds = 0usize;
    loop {
        match dec.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => rows_out += batch.num_rows(),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                dec.drain_requests(&mut reqs);
                if reqs.iter().all(|r| {
                    r.row_group.is_some() && r.kind == crate::io::RangeKind::BloomFilterBitset
                }) {
                    bloom_rounds += 1;
                }
                for req in std::mem::take(&mut reqs) {
                    dec.complete(req.id, slice_req(&req.range)).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(rows_out, 3);
    assert_eq!(bloom_rounds, 1);
}

#[test]
fn limit_and_offset_preserve_pre_budget_rows_decoded_and_survival_ratio() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::{ScanOptions, ScanPhase, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter};
    use crate::settings::{OpenOptions, PruningOptions};

    const ROWS: usize = 1000;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(0..ROWS as i64))],
    )
    .unwrap();

    // Case 1: No OffsetIndex -> pages_survival_ratio falls back to row survival
    // ratio (334 / 1000), which must reflect pre-LIMIT filter counts.
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_statistics(StatisticsLevel::None)
            .with_offset_index(false),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::new()).unwrap();

    let every_third = Arc::new(|col: &par1_ir::IrColumn, _ty: &par1_ir::schema::IrType| {
        let vals = col.as_scalar_slice::<i64>().unwrap();
        let mut bits = par1_ir::bitmap::BitBuilder::new(vals.len());
        for &v in vals {
            bits.append(v % 3 == 0);
        }
        Ok(bits.finish_bit_buf())
    });

    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_filter(Filter::Column {
                    column: ColumnSelector::Name("id".into()),
                    filter: every_third,
                })
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(ROWS)
                .with_limit(1),
        )
        .unwrap();

    let mut reqs = Vec::new();
    let mut emitted = 0usize;
    let mut observed_ratio = None;
    loop {
        match reader.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                emitted += b.num_rows();
                if let ScanPhase::Reading(stage) = &reader.active {
                    observed_ratio = stage.decoder.pages_survival_ratio();
                }
            }
            ScanPoll::NeedIo => {
                reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    reader
                        .complete(req.id, slice_for(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(emitted, 1);
    assert_eq!(reader.metrics().rows_decoded, ROWS as u64);
    let ratio = observed_ratio.expect("expected pages_survival_ratio sample");
    let expected_ratio = 334.0 / ROWS as f64;
    assert!(
        (ratio - expected_ratio).abs() < 1e-6,
        "expected row survival ratio ~{expected_ratio}, got {ratio}"
    );

    // Case 2: Multi-page OffsetIndex (10 pages of 100 rows, 3 pages match) ->
    // pages_survival_ratio reflects pre-LIMIT page ratio (3/10 = 0.3), not 1.0.
    let mut out_paged = Vec::new();
    let mut writer_paged = ParquetWriter::try_new_with(
        &mut out_paged,
        schema,
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(100)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    writer_paged.write(&batch).unwrap();
    writer_paged.finish().unwrap();
    let file_paged = Bytes::from(out_paged);
    let meta_paged = ParquetFile::open(&file_paged, OpenOptions::new()).unwrap();

    let first_three_pages = Arc::new(|col: &par1_ir::IrColumn, _ty: &par1_ir::schema::IrType| {
        let vals = col.as_scalar_slice::<i64>().unwrap();
        let mut bits = par1_ir::bitmap::BitBuilder::new(vals.len());
        for &v in vals {
            bits.append(v < 300);
        }
        Ok(bits.finish_bit_buf())
    });

    let mut reader_paged = meta_paged
        .scan(
            ScanOptions::new()
                .with_filter(Filter::Column {
                    column: ColumnSelector::Name("id".into()),
                    filter: first_three_pages,
                })
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(ROWS)
                .with_limit(1),
        )
        .unwrap();
    let mut emitted_paged = 0usize;
    let mut observed_paged_ratio = None;
    loop {
        match reader_paged.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                emitted_paged += b.num_rows();
                if let ScanPhase::Reading(stage) = &reader_paged.active {
                    observed_paged_ratio = stage.decoder.pages_survival_ratio();
                }
            }
            ScanPoll::NeedIo => {
                reader_paged.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    reader_paged
                        .complete(req.id, slice_for(&file_paged, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(emitted_paged, 1);
    assert_eq!(reader_paged.metrics().rows_decoded, ROWS as u64);
    let paged_ratio = observed_paged_ratio.expect("expected paged survival ratio sample");
    assert!(
        (paged_ratio - 0.3).abs() < 1e-6,
        "expected page survival ratio 0.3, got {paged_ratio}"
    );

    // Case 3: Multi-page OffsetIndex with 100%-passing filter + OFFSET ->
    // pages_survival_ratio and adaptive survival feedback stay 1.0 even when
    // OFFSET skips most or all surviving rows.
    let pass_all: Arc<dyn crate::filter::ColumnFilter> =
        Arc::new(|col: &par1_ir::IrColumn, _ty: &par1_ir::schema::IrType| {
            let vals = col.as_scalar_slice::<i64>().unwrap();
            let mut bits = par1_ir::bitmap::BitBuilder::new(vals.len());
            for &v in vals {
                bits.append(v >= 0);
            }
            Ok(bits.finish_bit_buf())
        });

    // 3a: OFFSET consumes every surviving row -> SkipReason::OffsetSkipped, survival_ratio = 1.0.
    let mut reader_off_all = meta_paged
        .scan(
            ScanOptions::new()
                .with_filter(Filter::Column {
                    column: ColumnSelector::Name("id".into()),
                    filter: Arc::clone(&pass_all),
                })
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(ROWS)
                .with_offset(ROWS),
        )
        .unwrap();
    let mut off_all_skips = Vec::new();
    let mut off_all_emitted = 0usize;
    loop {
        match reader_off_all.poll_batch().unwrap() {
            ScanPoll::Ready(b) => off_all_emitted += b.num_rows(),
            ScanPoll::RowGroupSkipped { row_group, reason } => {
                off_all_skips.push((row_group, reason));
            }
            ScanPoll::NeedIo => {
                reader_off_all.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    reader_off_all
                        .complete(req.id, slice_for(&file_paged, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(off_all_emitted, 0);
    assert_eq!(off_all_skips, vec![(0, SkipReason::OffsetSkipped)]);
    assert_eq!(reader_off_all.metrics().rows_decoded, ROWS as u64);
    let adaptive_all = reader_off_all
        .adaptive
        .survival_ratio()
        .expect("OFFSET-skipped row group must still record survival ratio");
    assert!(
        (adaptive_all - 1.0).abs() < 1e-6,
        "expected adaptive survival ratio 1.0 after full OFFSET skip, got {adaptive_all}"
    );

    // 3b: OFFSET leaves only the final 10 rows (on page 9) -> ratio stays 1.0, not 0.1.
    let mut reader_off_part = meta_paged
        .scan(
            ScanOptions::new()
                .with_filter(Filter::Column {
                    column: ColumnSelector::Name("id".into()),
                    filter: pass_all,
                })
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(ROWS)
                .with_offset(ROWS - 10),
        )
        .unwrap();
    let mut off_part_emitted = 0usize;
    let mut observed_off_part = None;
    loop {
        match reader_off_part.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                off_part_emitted += b.num_rows();
                if let ScanPhase::Reading(stage) = &reader_off_part.active {
                    observed_off_part = stage.decoder.pages_survival_ratio();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                reader_off_part.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    reader_off_part
                        .complete(req.id, slice_for(&file_paged, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(off_part_emitted, 10);
    assert_eq!(reader_off_part.metrics().rows_decoded, ROWS as u64);
    let off_part_ratio = observed_off_part.expect("expected partial OFFSET survival ratio");
    assert!(
        (off_part_ratio - 1.0).abs() < 1e-6,
        "expected pre-OFFSET page survival ratio 1.0, got {off_part_ratio}"
    );
    let adaptive_part = reader_off_part
        .adaptive
        .survival_ratio()
        .expect("expected adaptive survival ratio after partial OFFSET");
    assert!(
        (adaptive_part - 1.0).abs() < 1e-6,
        "expected adaptive survival ratio 1.0, got {adaptive_part}"
    );
}

#[test]
fn batch_releases_row_selection_cursor_storage_after_drain() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    use super::{MemoryUsage, ScanOptions, ScanPhase, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::settings::{OpenOptions, PruningOptions, Rows};

    const ROWS: usize = 20_000;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(0..ROWS as i64))],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer =
        ParquetWriter::try_new_with(&mut out, schema, WriteOptions::new().with_dictionary(false))
            .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::new()).unwrap();

    // Test both `Ranges` (from ranges) and `Bitmap` (from unverified sliced `BitBuf`).
    let even_ranges: Vec<std::ops::Range<usize>> = (0..ROWS).step_by(2).map(|i| i..i + 1).collect();
    let ranges_rows = Rows::builder().row_group(0, even_ranges).build();

    let mut bmp_builder = par1_ir::bitmap::BitBuilder::new(ROWS + 16);
    bmp_builder.append_n(5, true);
    for i in 0..ROWS {
        bmp_builder.append(i % 2 == 0);
    }
    bmp_builder.append_n(11, true);
    let bmp_buf = bmp_builder.finish_bit_buf().into_slice(5, ROWS).unwrap();
    let bitmap_rows = Rows::builder().row_group(0, bmp_buf).build();

    for (label, rows) in [("ranges", ranges_rows), ("bitmap", bitmap_rows)] {
        let mut reader = meta
            .scan(
                ScanOptions::new()
                    .with_rows(rows)
                    .with_filter(Filter::Pred {
                        column: ColumnSelector::Name("id".into()),
                        pred: Predicate::Range {
                            lower: Some((ScalarValue::Int64(0), true)),
                            upper: None,
                        },
                        null_allowed: false,
                    })
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_limit(4),
            )
            .unwrap();

        let mut reqs = Vec::new();
        let batch = loop {
            match reader.poll_batch().unwrap() {
                ScanPoll::Ready(b) => break b,
                ScanPoll::NeedIo => {
                    reader.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        reader
                            .complete(req.id, slice_for(&file, &req.range))
                            .unwrap();
                    }
                }
                other => panic!("{label}: expected batch, got {other:?}"),
            }
        };
        assert_eq!(
            batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
            &[0, 2, 4, 6],
            "{label}"
        );
        if let ScanPhase::Reading(stage) = &reader.active {
            assert!(
                !stage.decoder.cursor_retains_storage(),
                "{label}: limit-exhausted decoder must release RowSelection backing allocation"
            );
        }
        assert!(matches!(reader.poll_batch().unwrap(), ScanPoll::Finished));
        assert_eq!(reader.memory_usage(), MemoryUsage::default(), "{label}");
    }
}

#[test]
fn batch_evicts_lazy_page_indexes_and_tracks_parent_cache_memory() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::{ScanOptions, ScanPoll};
    use crate::file::{PageIndexKind, ParquetFile};
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::settings::{OpenOptions, PageIndexPolicy, Rows};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(16)
            .with_max_row_group_rows(Some(32))
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..3i64 {
        let base = rg * 100;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i))),
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i * 10))),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert!(meta.page_index().is_none());

    let filter = || Filter::Pred {
        column: ColumnSelector::Name("id".into()),
        pred: Predicate::Range {
            lower: Some((ScalarValue::Int64(10), true)),
            upper: Some((ScalarValue::Int64(225), false)),
        },
        null_allowed: false,
    };

    // Drive plan `[2, 0, 2]` through `poll_batch`, verifying per-RG lazy page-index
    // retention for repeated RG 2 and immediate eviction after last occurrence.
    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_groups([2, 0, 2]))
                .with_filter(filter())
                .with_batch_size(8),
        )
        .unwrap();

    let answer_io = |r: &mut super::ParquetScan| -> Vec<crate::io::IoRequest> {
        let mut reqs = Vec::new();
        r.drain_requests(&mut reqs);
        for req in &reqs {
            r.complete(req.id, slice_for(&file, &req.range)).unwrap();
        }
        reqs
    };

    let drain_rows = |r: &mut super::ParquetScan, expected_rows: usize| -> Vec<i64> {
        let mut ids = Vec::new();
        while ids.len() < expected_rows {
            match r.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap())
                }
                ScanPoll::NeedIo => {
                    answer_io(r);
                }
                other => panic!("expected batch, got {other:?}"),
            }
        }
        ids
    };

    // 1st occurrence of RG 2 (rows 200..225): drain all 25 rows, then advance to
    // finalize RG 2 and enter RG 0 (NeedIo for RG 0 page indexes). Because a 2nd
    // occurrence of RG 2 remains in the plan, RG 2's lazy cache must stay resident.
    assert_eq!(drain_rows(&mut reader, 25), (200..225).collect::<Vec<_>>());
    assert!(matches!(reader.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert!(reader.lazy_page_index.contains_row_group(2));
    assert!(reader.lazy_page_index.has_attempted_row_group(2));
    assert!(
        reader.memory_usage().decode_state_bytes > 0,
        "parent memory_usage must reflect retained lazy page indexes"
    );
    answer_io(&mut reader);

    // RG 0 (rows 10..32, only occurrence): drain all 22 rows, then advance to
    // finalize RG 0 and start the 2nd RG 2. RG 0 must be evicted immediately while
    // RG 2 remains cached (requiring zero page-index I/O on its second pass).
    assert_eq!(drain_rows(&mut reader, 22), (10..32).collect::<Vec<_>>());
    assert!(matches!(reader.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert!(!reader.lazy_page_index.contains_row_group(0));
    assert!(!reader.lazy_page_index.has_attempted_row_group(0));
    assert!(reader.lazy_page_index.contains_row_group(2));
    let rg2_second_reqs = answer_io(&mut reader);
    assert!(
        rg2_second_reqs
            .iter()
            .all(|r| r.kind != crate::io::RangeKind::ColumnIndex
                && r.kind != crate::io::RangeKind::OffsetIndex),
        "second occurrence of RG 2 should reuse cached lazy page indexes: {rg2_second_reqs:?}"
    );

    // 2nd (last) occurrence of RG 2: drain all 25 rows and finish -> both caches
    // evicted and backing capacity released.
    assert_eq!(drain_rows(&mut reader, 25), (200..225).collect::<Vec<_>>());
    assert!(matches!(reader.poll_batch().unwrap(), ScanPoll::Finished));
    assert!(!reader.lazy_page_index.contains_row_group(2));
    assert!(!reader.lazy_page_index.has_attempted_any());
    assert_eq!(reader.lazy_page_index.outer_capacity(), 0);
    assert_eq!(reader.memory_usage().decode_state_bytes, 0);

    // Shared ParquetFile page indexes must not be double-counted in reader memory_usage.
    let preloaded = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let r_shared = preloaded
        .scan(ScanOptions::new().with_filter(filter()))
        .unwrap();
    assert_eq!(r_shared.memory_usage().decode_state_bytes, 0);
    assert!(preloaded.page_index().unwrap().column_index(0, 0).is_some());
    let _ = PageIndexKind::Column;
}

#[test]
fn lazy_unfiltered_row_group_does_not_decode_inactive_filter_chunk() {
    use arrow_array::{Int64Array, StringArray};
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::settings::{Columns, FooterMode, OpenOptions, Rows};

    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("bad_filter_col", DataType::Utf8, false),
    ]));
    let wide: Vec<String> = (0..32)
        .map(|i| format!("{i:04}:{}", "x".repeat(256)))
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..32)),
            Arc::new(StringArray::from(wide)),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer =
        ParquetWriter::try_new_with(&mut out, schema, WriteOptions::new().with_dictionary(false))
            .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let clean = Bytes::from(out.clone());

    // Baseline: reading `a` with no filter decodes only 1 chunk (`a`).
    let f_base = ParquetFile::open(
        &clean,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let base_batches: Vec<_> = f_base
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["a"]))
                .with_window_bytes(256),
        )
        .unwrap()
        .into_reader(clean.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(f_base.footer().decoded_chunk_count(), Some(1));

    // Unfiltered RG with filter on `bad_filter_col`: must NOT decode `bad_filter_col`.
    let f_unfiltered = ParquetFile::open(
        &clean,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let unfiltered_batches: Vec<_> = f_unfiltered
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["a"]))
                .with_rows(Rows::builder().row_group_unfiltered(0, ..).build())
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("bad_filter_col".into()),
                    pred: Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"nope"))),
                    null_allowed: false,
                })
                .with_window_bytes(256),
        )
        .unwrap()
        .into_reader(clean)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        f_unfiltered.footer().decoded_chunk_count(),
        Some(1),
        "inactive filter-only column must not be decoded during window sizing"
    );
    let base_vals: Vec<i64> = base_batches
        .iter()
        .flat_map(|b| b.column(0).unwrap().as_scalar_slice::<i64>().unwrap())
        .copied()
        .collect();
    let unfiltered_vals: Vec<i64> = unfiltered_batches
        .iter()
        .flat_map(|b| b.column(0).unwrap().as_scalar_slice::<i64>().unwrap())
        .copied()
        .collect();
    assert_eq!(base_vals, unfiltered_vals);

    // Corrupt `bad_filter_col`'s codec in the footer while preserving Thrift framing.
    let needle = b"\x0ebad_filter_col\x15\x00";
    let pos = out
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("expected bad_filter_col codec field in footer");
    out[pos + needle.len() - 1] = 0x7e;
    let corrupt = Bytes::from(out);

    let f_corrupt = ParquetFile::open(
        &corrupt,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    // Unfiltered RG succeeds without touching the corrupt filter column.
    let ok_batches: Vec<_> = f_corrupt
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["a"]))
                .with_rows(Rows::builder().row_group_unfiltered(0, ..).build())
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("bad_filter_col".into()),
                    pred: Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"nope"))),
                    null_allowed: false,
                }),
        )
        .unwrap()
        .into_reader(corrupt.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(ok_batches.iter().map(|b| b.num_rows()).sum::<usize>(), 32);
    assert_eq!(f_corrupt.footer().decoded_chunk_count(), Some(1));

    // When the filter IS active, the corrupt filter column error surfaces.
    let mut filtered = f_corrupt
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["a"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("bad_filter_col".into()),
                    pred: Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"nope"))),
                    null_allowed: false,
                }),
        )
        .unwrap();
    let err = match filtered.poll_batch() {
        Err(e) => e,
        Ok(ScanPoll::RowGroupSkipped { .. }) => panic!("expected corrupt chunk error, not skip"),
        Ok(other) => panic!("expected error, got {other:?}"),
    };
    assert!(err.to_string().contains("column 1"), "{err}");
}

#[test]
fn bloom_lookahead_caps_inspected_entries_when_no_targets_adoptable() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{BloomFilterOptions, ParquetWriter, WriteOptions};

    use super::pruning::MAX_BLOOM_LOOKAHEAD_ROW_GROUPS;
    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::io::IoHints;
    use crate::settings::{Columns, FooterMode, OpenOptions, Rows};

    const NUM_RGS: usize = MAX_BLOOM_LOOKAHEAD_ROW_GROUPS + 36; // 100 row groups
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
            .with_max_row_group_rows(Some(8))
            .with_bloom_filter(Some(BloomFilterOptions::new())),
    )
    .unwrap();
    for rg in 0..NUM_RGS as i64 {
        // Every RG spans [0, 100] with even values only, so `k == 51` passes stats
        // but is absent from every Bloom filter (unless rg == NUM_RGS - 1).
        let ks: Vec<i64> = if rg as usize == NUM_RGS - 1 {
            vec![0, 51, 20, 40, 60, 80, 90, 100]
        } else {
            vec![0, 10, 20, 40, 60, 80, 90, 100]
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ks)),
                Arc::new(Int64Array::from_iter_values((0..8).map(|i| rg * 10 + i))),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let raw = Bytes::from(out);

    // Strip `bloom_filter_length` from every chunk so 0 future targets are adoptable.
    let eager = ParquetFile::open(&raw, OpenOptions::new()).unwrap();
    let mut footer = eager.footer().materialize().unwrap().as_ref().clone();
    let mut rgs = footer.row_groups().to_vec();
    for rg in &mut rgs {
        for col in 0..2 {
            rg.column_mut(col).set_bloom_filter_length(None);
        }
    }
    footer.set_row_groups(rgs.into());
    let old_footer_len =
        u32::from_le_bytes(raw[raw.len() - 8..raw.len() - 4].try_into().unwrap()) as usize + 8;
    let mut stripped_vec = raw[..raw.len() - old_footer_len].to_vec();
    par1_format::metadata::encode_footer(
        &mut stripped_vec,
        footer.properties(),
        footer.schema(),
        footer.row_groups(),
        true,
    )
    .unwrap();
    let stripped = Bytes::from(stripped_vec);

    let lazy = ParquetFile::open(
        &stripped,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let filter = Filter::Pred {
        column: ColumnSelector::Name("k".into()),
        pred: Predicate::Eq(ScalarValue::Int64(51)),
        null_allowed: false,
    };

    let mut reader = lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["v"]))
                .with_filter(filter.clone())
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap();

    let mut reqs = Vec::new();
    let mut got_vals = Vec::new();
    let mut max_per_pass = 0usize;
    loop {
        match reader.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                got_vals.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap())
            }
            ScanPoll::NeedIo => {
                max_per_pass = max_per_pass.max(reader.last_bloom_lookahead_inspected);
                assert!(
                    reader.last_bloom_lookahead_inspected <= MAX_BLOOM_LOOKAHEAD_ROW_GROUPS,
                    "inspected {} > cap {}",
                    reader.last_bloom_lookahead_inspected,
                    MAX_BLOOM_LOOKAHEAD_ROW_GROUPS
                );
                reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    reader
                        .complete(req.id, slice_for(&stripped, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(max_per_pass, MAX_BLOOM_LOOKAHEAD_ROW_GROUPS);
    assert_eq!(got_vals, vec![(NUM_RGS as i64 - 1) * 10 + 1]);

    // Compare against prefetch_bytes(0) with mixed duplicates/unfiltered/skipped entries.
    let mut builder = Rows::builder().row_group(0, ..);
    for rg in 1..NUM_RGS {
        if rg % 5 == 0 {
            builder = builder.row_group_unfiltered(rg, ..);
        } else {
            builder = builder.row_group(rg, ..);
        }
    }
    let rows_plan = builder.build();
    let no_prefetch: Vec<i64> = eager
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["v"]))
                .with_rows(rows_plan.clone())
                .with_filter(filter.clone())
                .with_io_hints(IoHints::REMOTE)
                .with_prefetch_bytes(0),
        )
        .unwrap()
        .into_reader(raw.clone())
        .flat_map(|b| {
            b.unwrap()
                .column(0)
                .unwrap()
                .as_scalar_slice::<i64>()
                .unwrap()
                .to_vec()
        })
        .collect();
    let with_prefetch: Vec<i64> = eager
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["v"]))
                .with_rows(rows_plan)
                .with_filter(filter)
                .with_io_hints(IoHints::REMOTE),
        )
        .unwrap()
        .into_reader(raw)
        .flat_map(|b| {
            b.unwrap()
                .column(0)
                .unwrap()
                .as_scalar_slice::<i64>()
                .unwrap()
                .to_vec()
        })
        .collect();
    assert_eq!(with_prefetch, no_prefetch);
}

#[test]
fn lazy_page_index_location_scans_are_single_pass_and_cancel_safe() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::{ScanOptions, ScanPoll};
    use crate::file::{PageIndexKind, ParquetFile, SparsePageIndex};
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::io::RangeKind;
    use crate::settings::{Columns, FooterMode, IndexErrorPolicy, OpenOptions, PageIndexPolicy};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..64)),
            Arc::new(Int64Array::from_iter_values(100..164)),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(16)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let indexed = Bytes::from(out);

    let filter = || Filter::Pred {
        column: ColumnSelector::Name("id".into()),
        pred: Predicate::Range {
            lower: Some((ScalarValue::Int64(20), true)),
            upper: Some((ScalarValue::Int64(40), false)),
        },
        null_allowed: false,
    };

    // 1. Both CI & OI missing: filter leaf `id` was already decoded into `rg_chunks`
    //    during stats pruning (0 location scans), output leaf `val` scanned ONCE.
    let lazy = ParquetFile::open(
        &indexed,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    let mut reader = lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["val"]))
                .with_filter(filter()),
        )
        .unwrap();
    let mut reqs = Vec::new();
    let mut index_kinds = Vec::new();
    loop {
        match reader.poll_batch().unwrap() {
            ScanPoll::Ready(_) => {}
            ScanPoll::NeedIo => {
                reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    if matches!(req.kind, RangeKind::ColumnIndex | RangeKind::OffsetIndex) {
                        index_kinds.push((req.column.unwrap(), req.kind));
                    }
                    reader
                        .complete(req.id, slice_for(&indexed, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        reader.total_page_index_location_scans, 1,
        "only uncached leaf `val` should scan footer locations once"
    );
    assert!(index_kinds.contains(&(0, RangeKind::ColumnIndex)));
    assert!(index_kinds.contains(&(0, RangeKind::OffsetIndex)));
    assert!(index_kinds.contains(&(1, RangeKind::OffsetIndex)));

    // 2. Partial cache (only CI of leaf 0 cached): only missing OI ranges requested.
    let full_preloaded = ParquetFile::open(
        &indexed,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let mut partial = SparsePageIndex::default();
    partial.insert_column_index(
        0,
        0,
        full_preloaded
            .page_index()
            .unwrap()
            .column_index(0, 0)
            .unwrap()
            .as_ref()
            .clone(),
    );
    let partial_file = lazy.with_page_index(Arc::new(partial));
    let mut partial_reader = partial_file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["val"]))
                .with_filter(filter()),
        )
        .unwrap();
    let mut partial_kinds = Vec::new();
    loop {
        match partial_reader.poll_batch().unwrap() {
            ScanPoll::Ready(_) => {}
            ScanPoll::NeedIo => {
                partial_reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    if matches!(req.kind, RangeKind::ColumnIndex | RangeKind::OffsetIndex) {
                        partial_kinds.push((req.column.unwrap(), req.kind));
                    }
                    partial_reader
                        .complete(req.id, slice_for(&indexed, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert!(
        !partial_kinds.contains(&(0, RangeKind::ColumnIndex)),
        "cached CI must not be re-requested"
    );
    assert!(partial_kinds.contains(&(0, RangeKind::OffsetIndex)));
    assert!(partial_kinds.contains(&(1, RangeKind::OffsetIndex)));

    // 3. Full cache hit: 0 location scans and 0 page-index I/O requests.
    let mut full_reader = full_preloaded
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["val"]))
                .with_filter(filter()),
        )
        .unwrap();
    let mut full_idx_reqs = 0usize;
    loop {
        match full_reader.poll_batch().unwrap() {
            ScanPoll::Ready(_) => {}
            ScanPoll::NeedIo => {
                full_reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    if matches!(req.kind, RangeKind::ColumnIndex | RangeKind::OffsetIndex) {
                        full_idx_reqs += 1;
                    }
                    full_reader
                        .complete(req.id, slice_for(&indexed, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(full_reader.total_page_index_location_scans, 0);
    assert_eq!(full_idx_reqs, 0);

    // 4. Cancel in-flight PageIndex stage and resume: attempted keys must NOT
    //    be poisoned before settlement, so resume still loads page indexes.
    let mut cancel_reader = lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["val"]))
                .with_filter(filter()),
        )
        .unwrap();
    assert!(matches!(
        cancel_reader.poll_batch().unwrap(),
        ScanPoll::NeedIo
    ));
    assert!(
        !cancel_reader.lazy_page_index.has_attempted_any(),
        "attempted page indexes must not be populated while PageIndex I/O is still in flight"
    );
    cancel_reader.drain_requests(&mut reqs);
    assert!(
        reqs.iter()
            .any(|r| matches!(r.kind, RangeKind::ColumnIndex | RangeKind::OffsetIndex))
    );
    reqs.clear();
    // Toggle filter disabled -> enabled to cancel and restart the unemitted PageIndex stage.
    cancel_reader.set_row_group_filter_enabled(0, false);
    cancel_reader.set_row_group_filter_enabled(0, true);
    assert!(!cancel_reader.lazy_page_index.has_attempted_any());
    let mut resumed_idx_reqs = 0usize;
    let mut resumed_vals = Vec::new();
    loop {
        match cancel_reader.poll_batch().unwrap() {
            ScanPoll::Ready(b) => resumed_vals
                .extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap()),
            ScanPoll::NeedIo => {
                cancel_reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    if matches!(req.kind, RangeKind::ColumnIndex | RangeKind::OffsetIndex) {
                        resumed_idx_reqs += 1;
                    }
                    cancel_reader
                        .complete(req.id, slice_for(&indexed, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert!(
        resumed_idx_reqs > 0,
        "resumed reader must re-request canceled page indexes"
    );
    assert_eq!(resumed_vals, (120..140).collect::<Vec<_>>());

    // 5. Public PageIndexLoader location scan count: 1 scan for (CI + OI) on same leaf.
    let pi_loader = lazy
        .page_index_loader(
            &[
                (0, 0, PageIndexKind::Column),
                (0, 0, PageIndexKind::Offset),
                (0, 1, PageIndexKind::Column),
                (0, 1, PageIndexKind::Offset),
            ],
            IndexErrorPolicy::Fail,
        )
        .unwrap();
    assert_eq!(pi_loader.location_scans(), 2);

    // 6. File with no page indexes and repeated RG `[0, 0]`: scans at most once per leaf.
    let mut no_idx_buf = Vec::new();
    let mut no_idx_writer = ParquetWriter::try_new_with(
        &mut no_idx_buf,
        schema,
        WriteOptions::new()
            .with_dictionary(false)
            .with_statistics(StatisticsLevel::Chunk)
            .with_offset_index(false),
    )
    .unwrap();
    no_idx_writer.write(&batch).unwrap();
    no_idx_writer.finish().unwrap();
    let no_idx = Bytes::from(no_idx_buf);
    let lazy_no_idx = ParquetFile::open(
        &no_idx,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let mut rep = lazy_no_idx
        .scan(
            ScanOptions::new()
                .with_rows(crate::Rows::row_groups([0, 0]))
                .with_columns(Columns::names(["val"]))
                .with_filter(filter()),
        )
        .unwrap();
    loop {
        match rep.poll_batch().unwrap() {
            ScanPoll::Ready(_) => {}
            ScanPoll::NeedIo => {
                rep.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    rep.complete(req.id, slice_for(&no_idx, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        rep.total_page_index_location_scans, 1,
        "repeated RG must not re-scan absent page-index locations"
    );
}

#[test]
fn rows_binding_shapes_errors_zero_row_rg_and_lazy_footer() {
    use std::ops::Bound;

    use arrow_array::Int32Array;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::FileMetadata;
    use par1_ir::BitBuf;
    use par1_ir::bitmap::BitBuilder;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::selection::SelectionRepr;
    use crate::settings::{Columns, FooterMode, GroupRows, OpenOptions, Rows, SchemaOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]));
    let rg_lens = [100usize, 150, 80];
    let total_rows: usize = rg_lens.iter().sum();

    let mut buf = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut buf,
        Arc::clone(&schema),
        WriteOptions::new().with_dictionary(false),
    )
    .unwrap();
    let mut next_id = 0i32;
    for &len in &rg_lens {
        let ids: Int32Array = (next_id..next_id + len as i32).collect();
        let vals: Int32Array = (next_id..next_id + len as i32).map(|x| x * 10).collect();
        next_id += len as i32;
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(vals)]).unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file_bytes = Bytes::from(buf);

    let read_ids = |file: &ParquetFile, rows: Rows| -> (Vec<i32>, Vec<(usize, SkipReason)>) {
        let mut dec = file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_rows(rows)
                    .with_batch_size(37),
            )
            .unwrap();
        let mut out = Vec::new();
        let mut skips = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match dec.poll_batch().unwrap() {
                ScanPoll::Ready(batch) => {
                    let vals = batch
                        .column(0)
                        .unwrap()
                        .as_scalar_slice::<i32>()
                        .expect("id column is Int32");
                    out.extend_from_slice(vals);
                }
                ScanPoll::NeedIo => {
                    dec.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        dec.complete(req.id, slice_for(&file_bytes, &req.range))
                            .unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
                ScanPoll::Finished => break,
            }
        }
        (out, skips)
    };

    // Build a sliced `BitBuf` at `bit_offset` surrounded by dirty `outer_bit` bits.
    let sliced_bit_buf = |bits: &[bool], bit_offset: usize, outer_bit: bool| -> BitBuf {
        let total = bit_offset + bits.len() + 65;
        let mut b = BitBuilder::new(total);
        b.append_n(bit_offset, outer_bit);
        for &bit in bits {
            b.append(bit);
        }
        b.append_n(65, outer_bit);
        b.finish_bit_buf().slice(bit_offset, bits.len()).unwrap()
    };

    // 1. Lazy footer binding decodes 0 column chunks across every `Rows` mode.
    let lazy = ParquetFile::open(
        &file_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(lazy.footer().decoded_chunk_count(), Some(0));

    let file_bits: Vec<bool> = (0..total_rows).map(|i| i < 100 && i % 7 == 0).collect();
    let file_mask = sliced_bit_buf(&file_bits, 7, true);
    let rg0_mask = sliced_bit_buf(&file_bits[..100], 63, true);
    for rows in [
        Rows::all(),
        Rows::none(),
        Rows::range(80..120),
        Rows::range(..100),
        Rows::range(100..),
        Rows::range(..),
        Rows::range(0..=u64::MAX),
        Rows::ranges([]),
        Rows::ranges([10..20, 95..110]),
        Rows::indices([]),
        Rows::indices([1, 105, 329]),
        Rows::mask(file_mask.clone()),
        Rows::row_group(1),
        Rows::row_groups([2, 0, 2]),
        Rows::builder()
            .row_group(0, ..)
            .row_group(1, [])
            .row_group(2, 0..=usize::MAX)
            .row_group(0, rg0_mask.clone())
            .row_group_unfiltered(1, 5..15)
            .build(),
    ] {
        let _ = lazy.scan(ScanOptions::new().with_rows(rows)).unwrap();
        assert_eq!(
            lazy.footer().decoded_chunk_count(),
            Some(0),
            "Rows binding must not decode lazy column chunks"
        );
    }

    // 2. File-wide range / ranges / indices / mask / row_groups semantics.
    let meta = ParquetFile::open(&file_bytes, OpenOptions::default()).unwrap();
    assert_eq!(read_ids(&meta, Rows::all()).0, (0..330).collect::<Vec<_>>());
    assert!(read_ids(&meta, Rows::none()).0.is_empty());
    assert_eq!(
        read_ids(&meta, Rows::range(80..120)).0,
        (80..120).collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(&meta, Rows::range(..100)).0,
        (0..100).collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(&meta, Rows::range(250..)).0,
        (250..330).collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(&meta, Rows::range(..)).0,
        (0..330).collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(&meta, Rows::range(0..=u64::MAX)).0,
        (0..330).collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(&meta, Rows::range(98..=101)).0,
        vec![98, 99, 100, 101]
    );
    assert_eq!(
        read_ids(
            &meta,
            Rows::range((Bound::Excluded(98), Bound::Excluded(102)))
        )
        .0,
        vec![99, 100, 101]
    );
    assert!(
        read_ids(
            &meta,
            Rows::range((Bound::Excluded(u64::MAX), Bound::Unbounded))
        )
        .0
        .is_empty()
    );
    let inverted = std::ops::Range { start: 50, end: 20 };
    assert!(read_ids(&meta, Rows::range(inverted.clone())).0.is_empty());
    assert!(read_ids(&meta, Rows::range(1000..2000)).0.is_empty());
    assert!(read_ids(&meta, Rows::ranges([])).0.is_empty());
    assert_eq!(
        read_ids(
            &meta,
            Rows::ranges([
                95..110,
                inverted,
                500..600,
                10..20,
                15..25,
                25..30,
                325..400
            ])
        )
        .0,
        (10..30).chain(95..110).chain(325..330).collect::<Vec<_>>()
    );
    assert!(read_ids(&meta, Rows::indices([])).0.is_empty());
    assert_eq!(
        read_ids(&meta, Rows::indices([105, 3, 105, 1, 99, 250, 329])).0,
        vec![1, 3, 99, 105, 250, 329]
    );

    // Dense RG-local indices (`50 * 128 > 100`) switch internally to `SelectionRepr::Bitmap`.
    let even_rg0: Vec<u64> = (0..100).step_by(2).collect();
    let dense_dec = meta
        .scan(ScanOptions::new().with_rows(Rows::indices(even_rg0.clone())))
        .unwrap();
    assert_eq!(dense_dec.plan.entries.len(), 1);
    assert!(matches!(
        dense_dec.plan.entries[0].selection.repr(),
        SelectionRepr::Bitmap(_)
    ));
    assert_eq!(
        read_ids(&meta, Rows::indices(even_rg0)).0,
        (0..100).step_by(2).collect::<Vec<_>>()
    );

    // Repeated / reordered row groups preserve order and duplicates.
    assert_eq!(
        read_ids(&meta, Rows::row_groups([2, 0, 2])).0,
        (250..330).chain(0..100).chain(250..330).collect::<Vec<_>>()
    );
    assert_eq!(
        read_ids(&meta, Rows::row_group(1)).0,
        (100..250).collect::<Vec<_>>()
    );

    // 3. Sliced `BitBuf` at offsets 1, 7, 63 with dirty 1/0 outer bits (file-wide & group-local).
    // RG 1 is all-false so file-wide `Rows::mask` omits RG 1 from the plan (0 `RowGroupSkipped`).
    let sparse_file_bits: Vec<bool> = (0..total_rows)
        .map(|i| (i < 100 && i % 9 == 0) || (i >= 250 && i % 11 == 0))
        .collect();
    let expected_sparse: Vec<i32> = sparse_file_bits
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i as i32))
        .collect();
    for offset in [1usize, 7, 63] {
        for outer in [false, true] {
            let mask = sliced_bit_buf(&sparse_file_bits, offset, outer);
            let (got, skips) = read_ids(&meta, Rows::mask(mask));
            assert_eq!(
                got, expected_sparse,
                "file mask offset={offset} outer={outer}"
            );
            assert!(
                skips.is_empty(),
                "file-wide mask must omit all-zero RG 1 from plan"
            );

            // Explicit builder entry with all-zero mask emits `SkipReason::Empty` for RG 1.
            let m0 = sliced_bit_buf(&sparse_file_bits[..100], offset, outer);
            let m1 = sliced_bit_buf(&sparse_file_bits[100..250], offset, outer);
            let m2 = sliced_bit_buf(&sparse_file_bits[250..330], offset, outer);
            let (got_b, skips_b) = read_ids(
                &meta,
                Rows::builder()
                    .row_group(0, m0)
                    .row_group(1, m1)
                    .row_group(2, m2)
                    .build(),
            );
            assert_eq!(got_b, expected_sparse);
            assert_eq!(skips_b, vec![(1, SkipReason::Empty)]);
        }
    }

    // 4. Every `IntoGroupRows` impl + `push_row_group` / `push_row_group_unfiltered`.
    let mut builder = Rows::builder()
        .row_group(0, 2..5)
        .row_group(0, ..2)
        .row_group(0, 98..)
        .row_group(0, 10..=11)
        .row_group(0, ..=0)
        .row_group(0, (Bound::Excluded(4), Bound::Excluded(7)))
        .row_group(0, [20..22, 24..25])
        .row_group(0, vec![30..31, 32..33])
        .row_group(0, &[35..36, 37..38][..])
        .row_group(0, [])
        .row_group(0, GroupRows::none())
        .row_group(0, GroupRows::indices([50, 48, 50]))
        .row_group(0, GroupRows::range(0..=usize::MAX))
        .row_group(2, 79..usize::MAX);
    builder.push_row_group(1, GroupRows::ranges([0..1, 1..2]));
    builder.push_row_group_unfiltered(2, GroupRows::all());
    let (got_builder, skips_builder) = read_ids(&meta, builder.build());
    let expected_builder: Vec<i32> = [
        2, 3, 4, 0, 1, 98, 99, 10, 11, 0, 5, 6, 20, 21, 24, 30, 32, 35, 37, 48, 50,
    ]
    .into_iter()
    .chain(0..100)
    .chain([329, 100, 101])
    .chain(250..330)
    .collect();
    assert_eq!(got_builder, expected_builder);
    assert_eq!(
        skips_builder,
        vec![(0, SkipReason::Empty), (0, SkipReason::Empty)]
    );

    // 5. File containing a 0-row RG spliced between RG 0 (100 rows) and RG 2 (150 rows).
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
    // Row 100 still lands at local row 0 of RG 2 (skipping 0-row RG 1 cleanly).
    assert_eq!(
        read_ids(&with_zero_rg, Rows::range(98..103)).0,
        vec![98, 99, 100, 101, 102]
    );
    assert_eq!(
        read_ids(&with_zero_rg, Rows::indices([99, 100, 329])).0,
        vec![99, 100, 329]
    );
    assert_eq!(
        read_ids(
            &with_zero_rg,
            Rows::mask(sliced_bit_buf(&sparse_file_bits, 1, true))
        )
        .0,
        expected_sparse
    );

    // 6. Error cases all return `ParquetErrorKind::InvalidInput`.
    let assert_invalid = |rows: Rows, label: &str| {
        let err = meta
            .scan(ScanOptions::new().with_rows(rows))
            .expect_err(label);
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    };
    assert_invalid(
        Rows::indices([total_rows as u64]),
        "file index == file_rows",
    );
    assert_invalid(Rows::indices([u64::MAX]), "file index u64::MAX");
    assert_invalid(
        Rows::builder()
            .row_group(0, GroupRows::indices([100]))
            .build(),
        "group index == rg_rows",
    );
    assert_invalid(Rows::row_group(3), "row_group out of bounds");
    assert_invalid(Rows::row_groups([0, 3]), "row_groups out of bounds");
    assert_invalid(
        Rows::builder().row_group(3, ..).build(),
        "builder row_group out of bounds",
    );
    assert_invalid(
        Rows::mask(sliced_bit_buf(&vec![true; total_rows - 1], 0, false)),
        "file mask too short",
    );
    assert_invalid(
        Rows::mask(sliced_bit_buf(&vec![true; total_rows + 1], 0, false)),
        "file mask too long",
    );
    assert_invalid(
        Rows::builder()
            .row_group(0, sliced_bit_buf(&[true; 99], 0, false))
            .build(),
        "group mask too short",
    );
    assert_invalid(
        Rows::builder()
            .row_group(0, sliced_bit_buf(&[true; 101], 0, false))
            .build(),
        "group mask too long",
    );
}

#[test]
fn is_at_row_group_boundary_is_true_for_exhausted_on_demand_row_group() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::settings::{Columns, FetchPolicy, OpenOptions, PruningOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(16)
            .with_max_row_group_rows(Some(32))
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..2i64 {
        let base = rg * 100;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i))),
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i * 10))),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::new()).unwrap();

    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["val"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("id".into()),
                    pred: Predicate::Range {
                        lower: Some((ScalarValue::Int64(0), true)),
                        upper: None,
                    },
                    null_allowed: false,
                })
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_batch_size(16),
        )
        .unwrap();

    let mut reqs = Vec::new();
    let mut poll_one_batch = |r: &mut super::ParquetScan| -> Option<par1_ir::IrBatch> {
        loop {
            match r.poll_batch().unwrap() {
                ScanPoll::Ready(b) => return Some(b),
                ScanPoll::NeedIo => {
                    r.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        r.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::Finished => return None,
            }
        }
    };

    // First batch (16 of 32 rows) -> mid-RG in OnDemand phase.
    let b1 = poll_one_batch(&mut reader).unwrap();
    assert_eq!(b1.num_rows(), 16);
    assert!(!reader.is_at_row_group_boundary());

    // Second batch exhausts RG 0 (32 of 32 rows) -> must report at boundary.
    let b2 = poll_one_batch(&mut reader).unwrap();
    assert_eq!(b2.num_rows(), 16);
    assert!(
        reader.is_at_row_group_boundary(),
        "exhausted OnDemand row group must report at row-group boundary"
    );

    // Same when tighten_limit(0) drains a mid-RG OnDemand row group (RG 1).
    let b3 = poll_one_batch(&mut reader).unwrap();
    assert_eq!(b3.num_rows(), 16);
    assert!(!reader.is_at_row_group_boundary());
    reader.tighten_limit(0);
    assert!(
        reader.is_at_row_group_boundary(),
        "limit-exhausted OnDemand row group must report at row-group boundary"
    );
}

#[test]
fn repeated_row_group_lazy_page_index_eviction_scales_linearly() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::{ScanOptions, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::io::RangeKind;
    use crate::settings::{OpenOptions, PageIndexPolicy, Rows};

    let run_repeated_scan = |num_rgs: usize| -> (usize, usize, usize, usize) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let mut out = Vec::new();
        let mut writer = ParquetWriter::try_new_with(
            &mut out,
            Arc::clone(&schema),
            WriteOptions::new()
                .with_dictionary(false)
                .with_data_page_rows(8)
                .with_max_row_group_rows(Some(16))
                .with_statistics(StatisticsLevel::Page),
        )
        .unwrap();
        for rg in 0..num_rgs as i64 {
            // Every RG covers id in [0..16) so `id >= 4 && id < 12` partially
            // matches stats and triggers lazy CI(id) + OI(id) + OI(val).
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(0..16)),
                    Arc::new(Int64Array::from_iter_values((0..16).map(|i| rg * 100 + i))),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
            writer.flush_row_group().unwrap();
        }
        writer.finish().unwrap();
        let file = Bytes::from(out);
        let meta = ParquetFile::open(
            &file,
            OpenOptions::new().with_page_index(PageIndexPolicy::Skip),
        )
        .unwrap();

        let filter = Filter::Pred {
            column: ColumnSelector::Name("id".into()),
            pred: Predicate::Range {
                lower: Some((ScalarValue::Int64(4), true)),
                upper: Some((ScalarValue::Int64(12), false)),
            },
            null_allowed: false,
        };
        let mut reader = meta
            .scan(
                ScanOptions::new()
                    .with_rows(Rows::row_groups((0..num_rgs).chain(0..num_rgs)))
                    .with_filter(filter),
            )
            .unwrap();

        let mut reqs = Vec::new();
        let mut rows_out = 0usize;
        let mut first_pass_idx_reqs = 0usize;
        let mut second_pass_idx_reqs = 0usize;
        let expected_first_pass_rows = num_rgs * 8;
        loop {
            match reader.poll_batch().unwrap() {
                ScanPoll::Ready(b) => rows_out += b.num_rows(),
                ScanPoll::NeedIo => {
                    reader.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        if matches!(req.kind, RangeKind::ColumnIndex | RangeKind::OffsetIndex) {
                            if rows_out < expected_first_pass_rows {
                                first_pass_idx_reqs += 1;
                            } else {
                                second_pass_idx_reqs += 1;
                            }
                        }
                        reader
                            .complete(req.id, slice_for(&file, &req.range))
                            .unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::Finished => break,
            }
        }
        assert_eq!(rows_out, num_rgs * 8 * 2);
        assert_eq!(reader.lazy_page_index.outer_capacity(), 0);
        assert!(!reader.lazy_page_index.has_attempted_any());
        assert_eq!(reader.memory_usage().decode_state_bytes, 0);
        let (lookups, entries_dropped) = reader.lazy_page_index.eviction_work();
        (
            lookups,
            entries_dropped,
            first_pass_idx_reqs,
            second_pass_idx_reqs,
        )
    };

    let (l32, d32, fi32, si32) = run_repeated_scan(32);
    let (l64, d64, fi64, si64) = run_repeated_scan(64);
    let (l128, d128, fi128, si128) = run_repeated_scan(128);

    // Every RG loads 3 indexes once on pass 1 and reuses them on pass 2 (0 index I/O).
    assert_eq!((fi32, si32), (32 * 3, 0));
    assert_eq!((fi64, si64), (64 * 3, 0));
    assert_eq!((fi128, si128), (128 * 3, 0));

    // Eviction work scales linearly (exact 2x when N doubles): 1 O(1) map lookup
    // and 3 dropped entries per row group, never O(N^2) scanning remaining groups.
    assert_eq!((l32, d32), (32, 32 * 3));
    assert_eq!((l64, d64), (64, 64 * 3));
    assert_eq!((l128, d128), (128, 128 * 3));
}

#[test]
fn indices_selection_streams_into_bitmap_with_bounded_temp_ranges() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    use super::ScanOptions;
    use super::builder::selection_from_sorted_local_indices_with_cap;
    use crate::file::ParquetFile;
    use crate::selection::SelectionRepr;
    use crate::settings::{GroupRows, OpenOptions, Rows};

    // 1. 3M-row alternating selection: must spill to Bitmap at threshold without
    //    allocating a 1.5M-range temporary Vec.
    let rg_rows = 3_000_000usize;
    let (sel, max_ranges_cap) =
        selection_from_sorted_local_indices_with_cap(rg_rows, (0..rg_rows).step_by(2));
    assert_eq!(sel.total_rows(), rg_rows);
    assert_eq!(sel.selected_rows(), rg_rows / 2);
    assert!(matches!(sel.repr(), SelectionRepr::Bitmap(_)));
    let max_expected_cap = (rg_rows / 128).next_power_of_two();
    assert!(
        max_ranges_cap <= max_expected_cap,
        "temp range Vec capacity {max_ranges_cap} exceeded threshold bound {max_expected_cap}"
    );
    // Verify sampled coordinates before, across, and after the spill boundary.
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
            sel.any_selected_in(row..row + 1),
            row % 2 == 0,
            "mismatch at row {row}"
        );
    }

    // 2. Exact threshold boundary: rg_rows = 256 / 257 => max_ranges = 2.
    for total in [256usize, 257] {
        let (two_runs, _) =
            selection_from_sorted_local_indices_with_cap(total, [0, 2, 3, 4].into_iter());
        assert!(matches!(two_runs.repr(), SelectionRepr::Ranges { .. }));
        assert_eq!(two_runs.total_rows(), total);
        assert_eq!(two_runs.selected_rows(), 4);

        let (three_runs, _) =
            selection_from_sorted_local_indices_with_cap(total, [0, 2, 4].into_iter());
        assert!(matches!(three_runs.repr(), SelectionRepr::Bitmap(_)));
        assert_eq!(three_runs.total_rows(), total);
        assert_eq!(three_runs.selected_rows(), 3);
        assert!(three_runs.any_selected_in(0..1));
        assert!(!three_runs.any_selected_in(1..2));
        assert!(three_runs.any_selected_in(2..3));
        assert!(!three_runs.any_selected_in(3..4));
        assert!(three_runs.any_selected_in(4..5));
        assert!(!three_runs.any_selected_in(5..total));
    }

    // 3. End-to-end equivalence across contiguous, sparse, alternating, reverse,
    //    and duplicate inputs for both `Rows::indices` and `GroupRows::indices`.
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(300)),
    )
    .unwrap();
    for rg in 0..2i64 {
        let base = rg * 300;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(base..base + 300))],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::new()).unwrap();

    let read_ids = |rows: Rows| -> Vec<i64> {
        meta.scan(ScanOptions::new().with_rows(rows))
            .unwrap()
            .into_reader(file.clone())
            .flat_map(|b| {
                b.unwrap()
                    .column(0)
                    .unwrap()
                    .as_scalar_slice::<i64>()
                    .unwrap()
                    .to_vec()
            })
            .collect()
    };

    let patterns: Vec<Vec<u64>> = vec![
        (10..60).collect(),                                  // contiguous
        vec![0, 150, 299, 300, 599],                         // sparse across RGs
        (0..600).step_by(2).collect(),                       // alternating -> bitmap
        vec![599, 302, 300, 10, 5, 5, 0, 300, 10, 599],      // reverse + duplicates
        (0..300).rev().chain((0..300).step_by(3)).collect(), // mixed dense + duplicates
    ];
    for input in patterns {
        let mut expected: Vec<i64> = input.iter().map(|&i| i as i64).collect();
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(read_ids(Rows::indices(input.clone())), expected);

        let rg0: Vec<usize> = input
            .iter()
            .copied()
            .filter(|&i| i < 300)
            .map(|i| i as usize)
            .collect();
        let rg1: Vec<usize> = input
            .iter()
            .copied()
            .filter(|&i| i >= 300)
            .map(|i| (i - 300) as usize)
            .collect();
        let rows = Rows::builder()
            .row_group(0, GroupRows::indices(rg0))
            .row_group(1, GroupRows::indices(rg1))
            .build();
        assert_eq!(read_ids(rows), expected);
    }
}

#[test]
fn fatal_io_error_releases_plan_and_shared_row_mask() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::BitBuf;
    use par1_ir::buffer::RawBuf;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::io::{IoHints, IoIntent};
    use crate::settings::{FetchPolicy, OpenOptions, PruningOptions, Rows};

    struct SharedMaskOwner(Arc<Vec<u8>>);
    impl AsRef<[u8]> for SharedMaskOwner {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(16)
            .with_max_row_group_rows(Some(32))
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..2i64 {
        let base = rg * 100;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i))),
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i * 10))),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::new()).unwrap();

    // Alternating mask across both row groups (64 rows = 8 bytes of 0x55).
    let owner = Arc::new(vec![0x55u8; 8]);
    assert_eq!(Arc::strong_count(&owner), 1);
    let make_mask = || {
        let raw = RawBuf::from_owner(Bytes::from_owner(SharedMaskOwner(Arc::clone(&owner))));
        BitBuf::try_new(raw, 0, 64).unwrap()
    };

    // 1. Fatal required I/O failure releases plan entries and shared mask immediately
    //    while `reader` stays alive.
    let mut reader = meta
        .scan(ScanOptions::new().with_rows(Rows::mask(make_mask())))
        .unwrap();
    assert!(Arc::strong_count(&owner) >= 2);
    let mut reqs = Vec::new();
    let mut failed_required_data = false;
    while !failed_required_data {
        assert!(matches!(reader.poll_batch().unwrap(), ScanPoll::NeedIo));
        reader.drain_requests(&mut reqs);
        assert!(!reqs.is_empty());
        if let Some(pos) = reqs.iter().position(|r| {
            r.intent == IoIntent::Required
                && matches!(
                    r.kind,
                    crate::io::RangeKind::ColumnChunk
                        | crate::io::RangeKind::DataPage
                        | crate::io::RangeKind::DictionaryPage
                )
        }) {
            let req = reqs.remove(pos);
            reader.fail(req.id, std::io::Error::other("disk failed"));
            failed_required_data = true;
        } else {
            for req in std::mem::take(&mut reqs) {
                reader
                    .complete(req.id, slice_for(&file, &req.range))
                    .unwrap();
            }
        }
    }

    // Reader is still alive, yet its plan no longer pins the caller's mask buffer.
    assert_eq!(
        Arc::strong_count(&owner),
        1,
        "fatal I/O failure must release remaining ScanPlan bitmap references"
    );

    // First poll returns the original error; subsequent polls stay failed even after
    // late answers to abandoned requests.
    let err1 = reader.poll_batch().unwrap_err();
    assert!(err1.to_string().contains("disk failed"), "{err1}");
    for leftover in std::mem::take(&mut reqs) {
        reader
            .complete(leftover.id, slice_for(&file, &leftover.range))
            .unwrap();
    }
    assert!(reader.poll_batch().is_err());
    drop(reader);
    assert_eq!(Arc::strong_count(&owner), 1);

    // 2. Recoverable prefetch failure keeps the plan intact and finishes normally.
    let mut prefetch_reader = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::mask(make_mask()))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("id".into()),
                    pred: Predicate::Range {
                        lower: Some((ScalarValue::Int64(0), true)),
                        upper: None,
                    },
                    null_allowed: false,
                })
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_fetch_policy(FetchPolicy::FilterFirst)
                .with_io_hints(IoHints::REMOTE)
                .with_batch_size(16),
        )
        .unwrap();
    let mut declined_prefetch = false;
    let mut got_ids = Vec::new();
    loop {
        match prefetch_reader.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                got_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::NeedIo => {
                prefetch_reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    if req.intent == IoIntent::Prefetch && !declined_prefetch {
                        declined_prefetch = true;
                        prefetch_reader.fail(req.id, std::io::Error::other("transient prefetch"));
                    } else {
                        prefetch_reader
                            .complete(req.id, slice_for(&file, &req.range))
                            .unwrap();
                    }
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert!(declined_prefetch, "expected at least one prefetch request");
    let expected_all: Vec<i64> = (0..32).step_by(2).chain((100..132).step_by(2)).collect();
    assert_eq!(got_ids, expected_all);
    drop(prefetch_reader);
    assert_eq!(Arc::strong_count(&owner), 1);

    // 3. Caller-canceling RG 0 keeps RG 1 in the plan and returns its selected rows.
    let mut skip_reader = meta
        .scan(ScanOptions::new().with_rows(Rows::mask(make_mask())))
        .unwrap();
    assert!(skip_reader.skip_row_group(0));
    let mut skipped_rg0 = false;
    let mut rg1_ids = Vec::new();
    loop {
        match skip_reader.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                rg1_ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
            }
            ScanPoll::NeedIo => {
                skip_reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    skip_reader
                        .complete(req.id, slice_for(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => {
                assert_eq!(row_group, 0);
                assert_eq!(reason, SkipReason::CallerSkipped);
                skipped_rg0 = true;
            }
            ScanPoll::Finished => break,
        }
    }
    assert!(skipped_rg0);
    assert_eq!(rg1_ids, (100..132).step_by(2).collect::<Vec<_>>());
    drop(skip_reader);
    assert_eq!(Arc::strong_count(&owner), 1);
}

#[test]
fn deferred_bitmap_verification_skips_limit_and_stats_pruned_groups() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::BitBuf;
    use par1_ir::buffer::RawBuf;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::settings::{GroupRows, OpenOptions, PageIndexPolicy, Rows};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(16)
            .with_max_row_group_rows(Some(32))
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..3i64 {
        let base = rg * 100;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i))),
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i * 10))),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();

    // Unverified alternating mask over 96 rows (3 RGs x 32 rows = 12 bytes of 0x55).
    let make_unverified_mask = || {
        let buf = BitBuf::try_new(RawBuf::from_vec(vec![0x55u8; 12]), 0, 96).unwrap();
        assert!(buf.known_set_count().is_none());
        buf
    };

    let drain = |r: &mut super::ParquetScan| -> (Vec<i64>, Vec<(usize, SkipReason)>) {
        let mut reqs = Vec::new();
        let mut ids = Vec::new();
        let mut skips = Vec::new();
        loop {
            match r.poll_batch().unwrap() {
                ScanPoll::Ready(b) => {
                    ids.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
                }
                ScanPoll::NeedIo => {
                    r.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        r.complete(req.id, slice_for(&file, &req.range)).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => {
                    skips.push((row_group, reason));
                }
                ScanPoll::Finished => break,
            }
        }
        (ids, skips)
    };

    // 1. LIMIT 0: zero full bitmap popcounts across all 3 row groups.
    let mut r_lim0 = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::mask(make_unverified_mask()))
                .with_limit(0),
        )
        .unwrap();
    let (ids, skips) = drain(&mut r_lim0);
    assert!(ids.is_empty());
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::LimitReached),
            (1, SkipReason::LimitReached),
            (2, SkipReason::LimitReached),
        ]
    );
    assert_eq!(r_lim0.total_bitmap_verifications, 0);

    // 2. LIMIT 1 exhausted in RG 0: only RG 0 verified (1 popcount); RG 1 & 2 skip popcount.
    let mut r_lim1 = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::mask(make_unverified_mask()))
                .with_limit(1),
        )
        .unwrap();
    let (ids, skips) = drain(&mut r_lim1);
    assert_eq!(ids, vec![0]);
    assert_eq!(
        skips,
        vec![(1, SkipReason::LimitReached), (2, SkipReason::LimitReached),]
    );
    assert_eq!(r_lim1.total_bitmap_verifications, 1);

    // 3. Stats pruning skips RG 0 and RG 2 without popcounting their bitmaps.
    let filter_rg1 = Filter::Pred {
        column: ColumnSelector::Name("id".into()),
        pred: Predicate::Range {
            lower: Some((ScalarValue::Int64(104), true)),
            upper: Some((ScalarValue::Int64(120), false)),
        },
        null_allowed: false,
    };
    let mut r_stats = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::mask(make_unverified_mask()))
                .with_filter(filter_rg1.clone()),
        )
        .unwrap();
    let (ids, skips) = drain(&mut r_stats);
    assert_eq!(ids, (104..120).step_by(2).collect::<Vec<_>>());
    assert_eq!(
        skips,
        vec![(0, SkipReason::StatsPruned), (2, SkipReason::StatsPruned)]
    );
    assert_eq!(r_stats.total_bitmap_verifications, 1);

    // 4. Cancel and resume after lazy PageIndex NeedIo reuses the verified bitmap
    //    on RG 1 (still only 1 popcount total).
    let mut r_resume = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::mask(make_unverified_mask()))
                .with_filter(filter_rg1),
        )
        .unwrap();
    assert!(matches!(
        r_resume.poll_batch().unwrap(),
        ScanPoll::RowGroupSkipped {
            row_group: 0,
            reason: SkipReason::StatsPruned,
        }
    ));
    assert_eq!(r_resume.total_bitmap_verifications, 0);
    // Enter RG 1 -> verifies bitmap once, then requests lazy page indexes.
    assert!(matches!(r_resume.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert_eq!(r_resume.total_bitmap_verifications, 1);
    // Cancel the unemitted PageIndex stage and re-enable filter -> must NOT re-popcount.
    assert!(r_resume.set_row_group_filter_enabled(1, false));
    assert!(r_resume.set_row_group_filter_enabled(1, true));
    let (ids, skips) = drain(&mut r_resume);
    assert_eq!(ids, (104..120).step_by(2).collect::<Vec<_>>());
    assert_eq!(skips, vec![(2, SkipReason::StatsPruned)]);
    assert_eq!(
        r_resume.total_bitmap_verifications, 1,
        "cached verified bitmap must be reused after cancel/resume"
    );

    // 5. Skip priority preserved: all-zero GroupRows::mask reports Empty before LimitReached,
    //    and CallerSkipped reports before LimitReached.
    let zero_rg_mask = BitBuf::try_new(RawBuf::from_vec(vec![0u8; 4]), 0, 32).unwrap();
    let nonzero_rg_mask = BitBuf::try_new(RawBuf::from_vec(vec![0x55u8; 4]), 0, 32).unwrap();
    let mut r_prio = meta
        .scan(
            ScanOptions::new()
                .with_rows(
                    Rows::builder()
                        .row_group(0, GroupRows::mask(zero_rg_mask))
                        .row_group(1, GroupRows::mask(nonzero_rg_mask.clone()))
                        .row_group(2, GroupRows::mask(nonzero_rg_mask))
                        .build(),
                )
                .with_limit(0),
        )
        .unwrap();
    assert!(r_prio.skip_row_group(1));
    let (ids, skips) = drain(&mut r_prio);
    assert!(ids.is_empty());
    assert_eq!(
        skips,
        vec![
            (0, SkipReason::Empty),
            (1, SkipReason::CallerSkipped),
            (2, SkipReason::LimitReached),
        ]
    );
    assert_eq!(r_prio.total_bitmap_verifications, 0);
}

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
        OutputPlan, Resident, RowBudget, RowGroupDecoder, RowGroupInit, VirtualColumnPlan,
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
            let mut decoder = RowGroupDecoder::new(RowGroupInit {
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
    let mut neg_multi = RowGroupDecoder::new(RowGroupInit {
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
    let mut bad_rn = RowGroupDecoder::new(RowGroupInit {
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
        let mut wide_rg = RowGroupDecoder::new(RowGroupInit {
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
        let mut bad_rg = RowGroupDecoder::new(RowGroupInit {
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
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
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
        .with_filter(Filter::Pred {
            column: ColumnSelector::Name("id".into()),
            pred: Predicate::Range {
                lower: Some((ScalarValue::Int64(20), true)),
                upper: Some((ScalarValue::Int64(100), false)),
            },
            null_allowed: false,
        })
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
        OutputPlan, Resident, RowBudget, RowGroupDecoder, RowGroupInit, VirtualColumnPlan,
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
        let mut decoder = RowGroupDecoder::new(RowGroupInit {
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
    use crate::filter::{ColumnSelector, DynamicFilter, Filter, Predicate};
    use crate::settings::{Columns, OpenOptions, Rows, VirtualColumn};

    struct EmptyDynamicFilter;
    impl DynamicFilter for EmptyDynamicFilter {
        fn generation(&self) -> u64 {
            1
        }

        fn current(&self) -> Option<Predicate> {
            None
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

    // 1. Filter::Batch(Columns::None) passing all 12 rows with OFFSET 4:
    //    rows_emitted == 8, rows_decoded == 12 (before filters/offset).
    let mut r = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(Filter::Batch {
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

    // 2. Filter::Batch(Columns::None) passing half (6 of 12) with OFFSET 4 and
    //    LIMIT 1: rows_emitted == 1, rows_decoded == 12, adaptive survival ratio == 0.5.
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(Filter::Batch {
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

    // 3. Filter::Batch(Columns::None) dropping all rows still accounts 12
    //    pre-filter rows decoded.
    let mut r_drop = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(Filter::Batch {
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

    // 4. Empty DynamicFilter snapshot (physical column slot exists, zero
    //    physical decode happens) with OFFSET 4: rows_emitted == 8,
    //    rows_decoded == 12.
    let mut r_dyn = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_filter(Filter::Dynamic {
                    column: ColumnSelector::Name("id".into()),
                    source: Arc::new(EmptyDynamicFilter),
                })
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
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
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
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("id".into()),
                    pred: Predicate::Range {
                        lower: Some((ScalarValue::Int64(15), true)),
                        upper: Some((ScalarValue::Int64(90), false)),
                    },
                    null_allowed: false,
                })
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
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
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
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("val".into()),
                    pred: Predicate::Eq(ScalarValue::Int64(1)),
                    null_allowed: false,
                })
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
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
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
    let even_filter = Filter::Pred {
        column: ColumnSelector::Name("parity".into()),
        pred: Predicate::Eq(ScalarValue::Int64(0)),
        null_allowed: false,
    };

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
fn virtual_filter_pruning_lazy_footer_offset_index_and_filter_toggle() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::errors::ParquetErrorKind;

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::filter::{
        DynamicFilter, Filter, Predicate, ScalarValue, col, row_group_index, row_number,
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
    impl DynamicFilter for FixedDynRg {
        fn generation(&self) -> u64 {
            1
        }
        fn current(&self) -> Option<Predicate> {
            Some(Predicate::Eq(ScalarValue::Int64(99)))
        }
    }
    let pf_dyn = open_lazy();
    let mut scan = pf_dyn
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["x"]))
                .with_filter(Filter::Dynamic {
                    column: row_group_index(),
                    source: Arc::new(FixedDynRg),
                }),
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

// =========================================================================
// Window-level virtual-column filter execution tests
// =========================================================================

#[test]
fn virtual_filter_decode_only_matches_pruning_all_across_predicates() {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::ScanOptions;
    use crate::file::ParquetFile;
    use crate::filter::{Filter, FilterOrder, col, row_group_index, row_number};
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

    let run_ids = |filters: Vec<Filter>,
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
    let cases: Vec<(&str, Vec<Filter>, bool)> = vec![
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
        Filter::from(row_number().between(8_i64, 58_i64)),
        Filter::from(row_number().eq(15_i64)),
        Filter::from(row_number().ne(15_i64)),
        Filter::from(row_number().is_in([5_i64, 15, 25, 35, 65])),
        Filter::from(row_number().not_in([10_i64, 20, 30, 40])),
        Filter::from(row_group_index().eq(1_i64)),
    ] {
        let chained = vec![Filter::from(col("k").ge(2_i64)), vfilter];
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
        DynamicFilter, Filter, FilterOrder, Predicate, ScalarValue, col, row_group_index,
        row_number,
    };
    use crate::settings::{Columns, FooterMode, OpenOptions, PageIndexPolicy, PruningOptions};

    struct MutableDyn {
        state: Mutex<(u64, Option<Predicate>)>,
    }
    impl MutableDyn {
        fn new(pred: Option<Predicate>) -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new((1, pred)),
            })
        }
        fn set(&self, pred: Option<Predicate>) {
            let mut guard = self.state.lock().unwrap();
            guard.0 += 1;
            guard.1 = pred;
        }
    }
    impl DynamicFilter for MutableDyn {
        fn generation(&self) -> u64 {
            self.state.lock().unwrap().0
        }
        fn current(&self) -> Option<Predicate> {
            self.state.lock().unwrap().1.clone()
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
                    .with_filter(Filter::Dynamic {
                        column: row_number(),
                        source: Arc::clone(&dyn_rn) as Arc<dyn DynamicFilter>,
                    }),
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
        dyn_rn.set(Some(Predicate::Range {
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
                .with_filter(Filter::Dynamic {
                    column: row_group_index(),
                    source: Arc::clone(&dyn_rg) as Arc<dyn DynamicFilter>,
                }),
        )
        .unwrap();
    let mut skips = Vec::new();
    let mut got = Vec::new();
    // Batch 0 of RG 0 emits rows 0..10.
    let b0 = poll_next(&mut scan_rg, &mut skips).unwrap();
    got.extend_from_slice(b0.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    assert_eq!(got, (0..10_i64).collect::<Vec<_>>());
    // Tighten mid-RG 0 to `row_group_index() != 0`: drops remaining rows 10..40 of RG 0.
    dyn_rg.set(Some(Predicate::NotEq(ScalarValue::Int64(0))));
    // Next batch comes from RG 1 (40..50).
    let b1 = poll_next(&mut scan_rg, &mut skips).unwrap();
    got.extend_from_slice(b1.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    assert_eq!(got, (0..10_i64).chain(40..50_i64).collect::<Vec<_>>());
    // Tighten to `row_group_index() == 1`: rest of RG 1 emits, RG 2 pruned with 0 chunk decodes.
    dyn_rg.set(Some(Predicate::Eq(ScalarValue::Int64(1))));
    while let Some(b) = poll_next(&mut scan_rg, &mut skips) {
        got.extend_from_slice(b.column(0).unwrap().as_scalar_slice::<i64>().unwrap());
    }
    assert_eq!(got, (0..10_i64).chain(40..80_i64).collect::<Vec<_>>());
    assert_eq!(skips, vec![(2, SkipReason::DynamicFilterPruned)]);
    assert_eq!(pf_rg.footer().decoded_chunk_count(), Some(2));

    // 3. Dynamic virtual `IsNotNull` (`AlwaysTrue`) tightened to `IsNull` (`AlwaysFalse`) mid-RG.
    let pf_null = open_lazy();
    let dyn_null = MutableDyn::new(Some(Predicate::IsNotNull));
    let mut scan_null = pf_null
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_batch_size(10)
                .with_filter(Filter::Dynamic {
                    column: row_number(),
                    source: Arc::clone(&dyn_null) as Arc<dyn DynamicFilter>,
                }),
        )
        .unwrap();
    let mut skips = Vec::new();
    let b0 = poll_next(&mut scan_null, &mut skips).unwrap();
    assert_eq!(
        b0.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
        &(0..10_i64).collect::<Vec<_>>()
    );
    dyn_null.set(Some(Predicate::IsNull));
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
    let dyn_bad = MutableDyn::new(Some(Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(
        b"bad",
    )))));
    let mut reader_bad = pf_bad
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(Filter::Dynamic {
                    column: row_number(),
                    source: dyn_bad,
                }),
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
                .with_filter(Filter::Dynamic {
                    column: row_number(),
                    source: Arc::clone(&dyn_adapt) as Arc<dyn DynamicFilter>,
                }),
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
                    dyn_adapt.set(Some(Predicate::Range {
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
    use crate::filter::{ColumnFilter, Filter, FilterOrder, col, row_group_index, row_number};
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

    // 1. Filter::Column on `row_number()` and `row_group_index()` WITHOUT with_virtual_columns.
    let rn_col_x = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_batch_size(9)
            .with_filter(Filter::Column {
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
            .with_filter(Filter::Column {
                column: row_group_index(),
                filter: Arc::new(ModColumnFilter {
                    pred: |rg| rg == 0 || rg == 2,
                }),
            }),
    );
    assert_eq!(rg_col_x, (0..20_i64).chain(40..60_i64).collect::<Vec<_>>());

    // 2. Filter::Column on shifted `col("rn")` (positive & negative offsets) WITH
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
            .with_filter(Filter::Column {
                column: col("rn"),
                filter: Arc::new(ModColumnFilter {
                    pred: |v| (1_015..1_045).contains(&v) && v % 2 == 0,
                }),
            })
            .with_filter(Filter::Column {
                column: col("rn_neg"),
                filter: Arc::new(ModColumnFilter {
                    pred: |v| (-30..-10).contains(&v),
                }),
            })
            .with_filter(Filter::Column {
                column: row_number(),
                filter: Arc::new(ModColumnFilter { pred: |v| v < 36 }),
            }),
    );
    // File rows matching all four: >= 10, in 15..45 & even, in 20..40, and < 36.
    assert_eq!(
        shifted_pos_x,
        (20..36_i64).filter(|v| v % 2 == 0).collect::<Vec<_>>()
    );

    // Wrong mask length from virtual Filter::Column returns InvalidInput.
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
                .with_filter(Filter::Column {
                    column: row_number(),
                    filter: Arc::new(BadLenFilter),
                }),
        )
        .unwrap()
        .into_reader(file.clone());
    let err = r_bad.next().unwrap().unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // 3. Pure-virtual Filter::Batch (`Columns::from([row_number()])`) with
    //    Columns::None + FooterMode::Lazy performs 0 physical I/O and 0 chunk decodes.
    let pf_pure = open_lazy();
    let seen_pure_names: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_pure_clone = Arc::clone(&seen_pure_names);
    let mut scan_pure = pf_pure
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vec![VirtualColumn::row_number("my_rn")])
                .with_filter(Filter::Batch {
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
            ScanPoll::NeedIo => panic!("pure-virtual Filter::Batch must not request I/O"),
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

    // 4. Mixed physical + virtual Filter::Batch simulating Iceberg V3
    //    `COALESCE(physical_row_id, first_row_id + row_number)`.
    let seen_mixed_names: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_mixed_clone = Arc::clone(&seen_mixed_names);
    let mixed_x = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_virtual_columns(vec![VirtualColumn::row_number_with_offset("_pos", 10_000)])
            .with_batch_size(11)
            .with_filter(Filter::Batch {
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

    // Same mixed Filter::Batch using explicit `row_number()` WITHOUT with_virtual_columns.
    let mixed_unproj = collect_x(
        ScanOptions::new()
            .with_columns(Columns::names(["x"]))
            .with_batch_size(13)
            .with_filter(Filter::Batch {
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

    // 5. `Filter::Batch { columns: Columns::All, .. }` stays strictly physical-only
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
            .with_filter(Filter::Batch {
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
            .with_filter(Filter::Column {
                column: col("x"),
                filter: Arc::new(CountingPhysFilter(Arc::clone(&phys_calls))),
            })
            .with_filter(Filter::Column {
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
    use crate::filter::{ColumnFilter, DynamicFilter, Filter, Predicate, ScalarValue, row_number};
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

    // 1. FilterFirst + Filter::Column(row_number()) keeping only rows in page 2 (128..192):
    //    pages 0, 1, 3 MUST fetch zero payload pages.
    let (vals, pages, skips, pages_skipped) = run_recording_pages(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0)
            .with_filter(Filter::Column {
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

    // 2. FilterFirst + Filter::Column(row_number()) dropping ALL rows fetches ZERO payload pages.
    let (vals, pages, skips, pages_skipped) = run_recording_pages(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0)
            .with_filter(Filter::Column {
                column: row_number(),
                filter: Arc::new(RangeHook { keep: |_| false }),
            }),
    );
    assert!(vals.is_empty());
    assert!(pages.is_empty());
    assert_eq!(skips, vec![SkipReason::FilteredOut]);
    assert_eq!(pages_skipped, 4);

    // 3. FilterFirst + pure-virtual Filter::Batch keeping page 0 and page 3 only:
    //    middle pages 1 and 2 fetch ZERO payload pages.
    let (vals, pages, skips, pages_skipped) = run_recording_pages(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_prefetch_bytes(0)
            .with_filter(Filter::Batch {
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

    // 4. FilterFirst + Filter::Dynamic(row_number()) tightening after batch 0 (page 0):
    //    pages 1, 2, 3 fetch ZERO payload pages.
    struct ToggleDyn {
        state: Mutex<(u64, Option<Predicate>)>,
    }
    impl DynamicFilter for ToggleDyn {
        fn generation(&self) -> u64 {
            self.state.lock().unwrap().0
        }
        fn current(&self) -> Option<Predicate> {
            self.state.lock().unwrap().1.clone()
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
                .with_filter(Filter::Dynamic {
                    column: row_number(),
                    source: Arc::clone(&dyn_src) as Arc<dyn DynamicFilter>,
                }),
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
                    guard.1 = Some(Predicate::Range {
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
            .with_filter(Filter::Column {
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
    use crate::filter::{ColumnFilter, Filter, row_group_index, row_number};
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

    // 1. Columns::None WITHOUT with_virtual_columns + Filter::Column(row_number())
    //    keeping even rows (10 per RG = 20 total), OFFSET 3, LIMIT 7 -> stops in RG 0.
    let pf1 = open_lazy();
    let (batches, skips, m) = drive_no_io(
        &pf1,
        ScanOptions::new()
            .with_columns(Columns::None)
            .with_offset(3)
            .with_limit(7)
            .with_filter(Filter::Column {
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
            .with_filter(Filter::Column {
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
            .with_filter(Filter::Column {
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
            .with_filter(Filter::Batch {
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

    use crate::decode::{
        AdaptiveFeedback, FilterBinding, FilterRuntime, OutputPlan, Resident, RowBudget,
        RowGroupDecoder, RowGroupInit, VirtualColumnPlan,
    };
    use crate::file::footer::RowGroupChunkCache;
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::filter::compile::{CompileCtl, FilterPlan};
    use crate::filter::{ColumnFilter, DynamicFilter, Filter, FilterOrder, Predicate, col};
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
                               filter: Filter,
                               binding: FilterBinding|
     -> Result<Vec<i64>> {
        let vcols = vec![VirtualColumn::row_number_with_offset("rn", col_offset)];
        let ctl = CompileCtl {
            parquet_schema: pf.parquet_schema(),
            mapping: pf.leaf_mapping().mapping(),
            virtual_columns: &vcols,
            utf8_replace: false,
        };
        let filter_plan_arg = vec![filter];
        let plan = Arc::new(FilterPlan::compile(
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
        let mut decoder = RowGroupDecoder::new(RowGroupInit {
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
    struct FixedDynPred(Predicate);
    impl DynamicFilter for FixedDynPred {
        fn generation(&self) -> u64 {
            1
        }
        fn current(&self) -> Option<Predicate> {
            Some(self.0.clone())
        }
    }
    assert_eq!(
        run_virtual_decoder(
            i64::MAX - 2,
            -20,
            Filter::Dynamic {
                column: col("rn"),
                source: Arc::new(FixedDynPred(Predicate::Range {
                    lower: Some((crate::filter::ScalarValue::Int64(base + 6), true)),
                    upper: None,
                })),
            },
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
            Filter::Column {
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
            Filter::Batch {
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

#[test]
fn virtual_dynamic_plus_page_index_and_empty_bitmap_skip_reasons() {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_ir::pred::{Predicate, col, row_number};

    use super::{ScanOptions, ScanPoll, SkipReason};
    use crate::file::ParquetFile;
    use crate::settings::{Columns, GroupRows, OpenOptions, PageIndexPolicy, Rows};
    use crate::{DynamicFilter, Filter};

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

    struct FixedDyn(Option<Predicate>);
    impl DynamicFilter for FixedDyn {
        fn generation(&self) -> u64 {
            1
        }
        fn current(&self) -> Option<Predicate> {
            self.0.clone()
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
            .with_filter(Filter::Dynamic {
                column: row_number(),
                source: Arc::new(FixedDyn(Some(row_number().ge(128_i64).pred))),
            }),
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
            .with_filter(Filter::Dynamic {
                column: row_number(),
                source: Arc::new(FixedDyn(Some(row_number().ge(128_i64).pred))),
            }),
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
            .with_filter(Filter::Dynamic {
                column: row_number(),
                source: Arc::new(FixedDyn(Some(row_number().ge(128_i64).pred))),
            }),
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
    use crate::{ColumnFilter, Filter, FilterOrder, RangeKind, Result};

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
    //    Filter::Column registered SECOND (keeping only page 2: rows 140..150).
    //    Zero-I/O virtual prepass runs first and avoids fetching physical `k` pages 0, 1, 3.
    let log = Arc::new(Mutex::new(Vec::new()));
    let (rows, k_pages, payload_pages) = run_recording(
        ScanOptions::new()
            .with_columns(Columns::names(["payload"]))
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_filter_order(FilterOrder::Adaptive)
            .with_prefetch_bytes(0)
            .with_filter(Filter::Column {
                column: col("k"),
                filter: Arc::new(Hook {
                    tag: "phys",
                    keep: |v| v % 2 == 0,
                    log: Arc::clone(&log),
                }),
            })
            .with_filter(Filter::Column {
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
            .with_filter(Filter::Column {
                column: col("k"),
                filter: Arc::new(Hook {
                    tag: "phys",
                    keep: |_| true,
                    log: Arc::clone(&fixed_log),
                }),
            })
            .with_filter(Filter::Column {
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
            .with_filter(Filter::Column {
                column: row_number(),
                filter: Arc::new(Hook {
                    tag: "virt",
                    keep: |_| false,
                    log: Arc::clone(&fixed_virt_first_log),
                }),
            })
            .with_filter(Filter::Column {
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
    use crate::filter::{DynamicFilter, Filter, Predicate, ScalarValue};
    use crate::settings::{
        Columns, FooterMode, GroupRows, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
    };

    struct MutableDyn {
        generation: AtomicU64,
        pred: Mutex<Option<Predicate>>,
    }

    impl MutableDyn {
        fn new(pred: Option<Predicate>) -> Arc<Self> {
            Arc::new(Self {
                generation: AtomicU64::new(0),
                pred: Mutex::new(pred),
            })
        }
    }

    impl DynamicFilter for MutableDyn {
        fn current(&self) -> Option<Predicate> {
            self.pred.lock().unwrap().clone()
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
    let dyn_rn = MutableDyn::new(Some(Predicate::Range {
        lower: Some((ScalarValue::Int64(22), true)),
        upper: Some((ScalarValue::Int64(26), true)),
    }));
    let mut scan_dyn = pf_dyn
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_filter(Filter::Dynamic {
                    column: row_number(),
                    source: dyn_rn as Arc<dyn DynamicFilter>,
                }),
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
    use crate::filter::{DynamicFilter, Filter, Predicate, ScalarValue};
    use crate::io::IoHints;
    use crate::settings::{
        Columns, FooterMode, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
    };

    struct StaticDyn(Predicate);
    impl DynamicFilter for StaticDyn {
        fn current(&self) -> Option<Predicate> {
            Some(self.0.clone())
        }
        fn generation(&self) -> u64 {
            1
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
    let dyn_rn = Arc::new(StaticDyn(Predicate::Range {
        lower: None,
        upper: Some((ScalarValue::Int64(8), false)),
    }));
    let mut scan_dyn = pf_dyn
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["k"]))
                .with_pruning(pruning)
                .with_filter(col("k").eq(51_i64))
                .with_filter(Filter::Dynamic {
                    column: row_number(),
                    source: dyn_rn,
                })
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
    use crate::filter::{BatchFilter, ColumnFilter, Filter, FilterOrder};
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
            .with_filter(Filter::Column {
                column: col("k"),
                filter: Arc::new(LogColHook {
                    tag: "phys",
                    keep: |v| v % 2 == 0,
                    log: Arc::clone(&fixed_log),
                }),
            })
            .with_filter(Filter::Column {
                column: row_number(),
                filter: Arc::new(LogColHook {
                    tag: "virt_col",
                    keep: |r| r >= 10,
                    log: Arc::clone(&fixed_log),
                }),
            })
            .with_filter(Filter::Batch {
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
            .with_filter(Filter::Column {
                column: col("k"),
                filter: Arc::new(LogColHook {
                    tag: "phys",
                    keep: |_| true,
                    log: Arc::clone(&adaptive_log),
                }),
            })
            .with_filter(Filter::Column {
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
    use crate::filter::{BatchFilter, ColumnFilter, DynamicFilter, Filter, Predicate, ScalarValue};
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

    struct StaticDyn(Predicate, AtomicU64);
    impl DynamicFilter for StaticDyn {
        fn current(&self) -> Option<Predicate> {
            Some(self.0.clone())
        }
        fn generation(&self) -> u64 {
            self.1.load(Ordering::Acquire)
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
        Predicate::Range {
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
            for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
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
                            .with_filter(Filter::Dynamic {
                                column: row_number(),
                                source: Arc::clone(&dyn_rn) as Arc<dyn DynamicFilter>,
                            })
                            .with_filter(Filter::Column {
                                column: row_number(),
                                filter: Arc::new(ModColHook(3)),
                            })
                            .with_filter(Filter::Batch {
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
    use crate::filter::{ColumnFilter, DynamicFilter, Filter, Predicate, ScalarValue};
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
    impl DynamicFilter for PassAllRnDyn {
        fn current(&self) -> Option<Predicate> {
            Some(Predicate::Range {
                lower: Some((ScalarValue::Int64(0), true)),
                upper: None,
            })
        }
        fn generation(&self) -> u64 {
            1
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

        let filter_variants: Vec<(&str, Filter)> = vec![
            ("static_virtual_pred", row_number().ge(0_i64).into()),
            (
                "dynamic_virtual",
                Filter::Dynamic {
                    column: row_number(),
                    source: Arc::new(PassAllRnDyn),
                },
            ),
            (
                "opaque_virtual_col",
                Filter::Column {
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
                       lhs_filter: Option<crate::Filter>,
                       rhs_rows: Rows,
                       rhs_filter: Option<crate::Filter>| {
        for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
            let make = |rows: Rows, extra: Option<crate::Filter>| {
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
    use par1_ir::pred::{Predicate, ScalarValue, col, row_group_index, row_number};

    use super::{ScanOptions, ScanPhase, ScanPoll};
    use crate::file::{ParquetFile, ParquetFooter};
    use crate::filter::{DynamicFilter, Filter};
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

    // 5. `Filter::Batch` targeting `row_number()` + `unfiltered -> enable(true)` on
    //    corrupt preceding RG fails rather than falling back to offset 0.
    let batch_filter = Filter::Batch {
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
    struct DynBox(Mutex<(u64, Option<Predicate>)>);
    impl DynamicFilter for DynBox {
        fn generation(&self) -> u64 {
            self.0.lock().unwrap().0
        }
        fn current(&self) -> Option<Predicate> {
            self.0.lock().unwrap().1.clone()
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
                .with_filter(Filter::Dynamic {
                    column: row_number(),
                    source: Arc::clone(&dyn_rn) as Arc<dyn DynamicFilter>,
                }),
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
        g.1 = Some(Predicate::Range {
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
    use par1_ir::pred::{Predicate, ScalarValue, col, row_number};

    use super::{FetchPhase, ScanOptions, ScanPhase, ScanPoll};
    use crate::file::ParquetFile;
    use crate::filter::{DynamicFilter, Filter};
    use crate::io::IoHints;
    use crate::settings::{
        Columns, FetchPolicy, OpenOptions, PageIndexPolicy, PruningOptions, VirtualColumn,
    };

    #[derive(Debug)]
    struct DynBox(Mutex<(u64, Option<Predicate>)>);
    impl DynamicFilter for DynBox {
        fn generation(&self) -> u64 {
            self.0.lock().unwrap().0
        }
        fn current(&self) -> Option<Predicate> {
            self.0.lock().unwrap().1.clone()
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
        g.1 = Some(Predicate::Range {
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
                    .with_filter(Filter::Dynamic {
                        column: row_number(),
                        source: Arc::clone(&dyn_idle) as Arc<dyn DynamicFilter>,
                    }),
            )
            .unwrap();
        assert_eq!(scan_idle.planned_row_range().unwrap(), Some(0..512));
        tighten(&dyn_idle, 1000);
        assert_eq!(scan_idle.planned_row_range().unwrap(), None);
        assert!(drain_remaining_rows(&mut scan_idle).is_empty());

        // 2. Payload-wait state (`SuspendedWindow::Payload`, `ready_rows() == 0`):
        //    only `Filter::Dynamic(row_number())` -> prepass approves window 0 (rows 0..64),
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
                    .with_filter(Filter::Dynamic {
                        column: row_number(),
                        source: Arc::clone(&dyn_payload) as Arc<dyn DynamicFilter>,
                    }),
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
                    .with_filter(Filter::Dynamic {
                        column: row_number(),
                        source: Arc::clone(&dyn_filter_wait) as Arc<dyn DynamicFilter>,
                    })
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
                    .with_filter(Filter::Dynamic {
                        column: row_number(),
                        source: Arc::clone(&dyn_after_b0) as Arc<dyn DynamicFilter>,
                    }),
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
