//! Tests of [`RowGroupDecoder`] that the file-level tests cannot reach: batches
//! cut short by a column whose 32-bit offsets would overflow.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, LargeBinaryArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::metadata::{MetadataOptions, read_footer};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::prelude::*;

use super::{BoundColumn, RowGroupDecoder};
use crate::flat::FlatLeafDecoder;
use crate::flat::tests::{TestChunk, byte_limited_reader};
use crate::value::{ChunkMeta, ChunkOptions};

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
    let meta = read_footer(file, &MetadataOptions::new()).unwrap();
    let rg = &meta.row_groups[0];
    (0..rg.num_columns())
        .map(|i| {
            let c = rg.column(i);
            let start = match c.dictionary_page_offset {
                Some(d) if d > 0 && d < c.data_page_offset => d,
                _ => c.data_page_offset,
            } as usize;
            let len = c.total_compressed_size as usize;
            TestChunk {
                data: file.slice(start..start + len),
                column: Arc::clone(meta.file_metadata.schema_descr.column(i)),
                meta: ChunkMeta::from_metadata(c, start as u64).unwrap(),
                rows: rg.num_rows as usize,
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
            let task = RowGroupDecoder::with_decoders(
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

fn as_arrow_batches(rg: super::RowGroupDecoder) -> Vec<RecordBatch> {
    let mut convert =
        par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(rg.schema())).unwrap();
    rg.map(|batch| convert.convert(batch.unwrap()).unwrap())
        .collect()
}

/// A 2-row-group, 3-column (`id`, `a`, `b`) Parquet file for `FileDecoder`
/// request/prefetch tests, plus the full decoded batches.
fn two_rg_file() -> (Bytes, Vec<RecordBatch>) {
    use arrow_array::Int64Array;
    use par1_arrow::writer::{ParquetWriter, WriterProperties};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(20))
        .build();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut out, Arc::clone(&schema), Some(props)).unwrap();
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
    writer.close().unwrap();
    (Bytes::from(out), expected)
}

#[test]
fn native_reader_batches_use_the_registered_callback_and_projected_schema() {
    use crate::{ColumnTarget, Filter, ParquetReader, Projection, ReadOptions};
    use par1_ir::bitmap::BitBufferBuilder;
    use par1_ir::column::ColumnData;
    use par1_ir::schema::DataType as IrType;

    let (file, _) = two_rg_file();
    let meta = ParquetReader::open_metadata(&file, Default::default()).unwrap();
    let evaluator = |column: &par1_ir::IrColumn, ty: &IrType| {
        assert_eq!(*ty, IrType::Int64);
        let ColumnData::Int64(values) = column.data() else {
            panic!("expected INT64")
        };
        let mut selected = BitBufferBuilder::new(column.len());
        for value in &values.as_slice()?[column.offset()..column.offset() + column.len()] {
            selected.append(value % 2 == 0);
        }
        Ok(selected.finish_bitmap())
    };
    let mut reader = ParquetReader::from_metadata(
        file,
        meta,
        ReadOptions::new()
            .with_projection(Projection::names(["id"]))
            .with_filter(Filter::Column {
                target: ColumnTarget::Name("id".into()),
                filter: Arc::new(evaluator),
            })
            .with_batch_size(7),
    )
    .unwrap();
    let schema = Arc::clone(reader.schema());
    let mut seen = Vec::new();
    for batch in reader.by_ref() {
        let batch = batch.unwrap();
        assert!(Arc::ptr_eq(&schema, batch.schema_arc()));
        let values = batch.column(0).unwrap();
        let ColumnData::Int64(lanes) = values.data() else {
            panic!("expected INT64")
        };
        seen.extend_from_slice(
            &lanes.as_slice().unwrap()[values.offset()..values.offset() + values.len()],
        );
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
    use super::PollDecode;
    use crate::filter::{ColumnPred, ColumnTarget, Filter, ScalarValue};
    use crate::metadata::OpenOptions;
    use crate::reader::{ParquetReader, ReadOptions};
    use crate::{FetchPolicy, FileDecoder, PruningOptions};

    let (file, _) = two_rg_file();
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();
    for (limit, expected) in [(Some(1), None), (None, Some(0.5))] {
        let mut options = ReadOptions::new()
            .with_fetch_policy(FetchPolicy::RowGroup)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("id".into()),
                pred: ColumnPred::Eq(ScalarValue::Int64(0)),
                null_allowed: false,
            });
        if let Some(limit) = limit {
            options = options.with_limit(limit);
        }
        let mut decoder = FileDecoder::try_new(meta.clone(), options).unwrap();
        let mut emitted = 0;
        loop {
            match decoder.poll_batch().unwrap() {
                PollDecode::Ready(batch) => emitted += batch.row_count(),
                PollDecode::NeedIo => {
                    let mut requests = Vec::new();
                    decoder.drain_requests(&mut requests);
                    assert!(!requests.is_empty());
                    for req in requests {
                        decoder
                            .complete(req.id, slice_for(&file, &req.range))
                            .unwrap();
                    }
                }
                PollDecode::RowGroupSkipped { .. } => {}
                PollDecode::Finished => break,
            }
        }
        assert_eq!(emitted, 1);
        assert_eq!(decoder.adaptive.row_group_hit_rate(), expected);
    }
}

#[test]
fn terminal_payload_truncation_keeps_pre_limit_page_feedback() {
    use arrow_array::{BooleanArray, Int32Array};
    use par1_arrow::writer::{EnabledStatistics, ParquetWriter, WriterProperties};

    use super::{LoadingRowGroup, PollDecode};
    use crate::filter::{ColumnPred, ColumnTarget, Filter, ScalarValue};
    use crate::metadata::{OpenOptions, PageIndexPolicy};
    use crate::reader::{ParquetReader, ReadOptions};
    use crate::{FetchPolicy, FileDecoder, Projection, PruningOptions};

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
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(64)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut out, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let open = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let meta = ParquetReader::open_metadata(&file, open).unwrap();
    assert_eq!(
        meta.page_index()
            .unwrap()
            .offset_index(0, 1)
            .unwrap()
            .page_locations
            .len(),
        3
    );
    let mut decoder = FileDecoder::try_new(
        meta,
        ReadOptions::new()
            .with_batch_size(ROWS)
            .with_prefetch_bytes(0)
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_projection(Projection::names(["id"]))
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("keep".into()),
                pred: ColumnPred::Eq(ScalarValue::Bool(true)),
                null_allowed: false,
            })
            .with_limit(2),
    )
    .unwrap();
    loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::Ready(batch) => {
                assert_eq!(batch.row_count(), 2);
                break;
            }
            PollDecode::NeedIo => {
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
    let Some(LoadingRowGroup::FilterFirst(stage)) = &decoder.head else {
        panic!("expected active filter-first stage");
    };
    assert_eq!(stage.rg.filter_metrics()[0].rows_out, (ROWS / 8) as u64);
    assert_eq!(stage.rg.pages_survival_ratio(), Some(1.0));
}

fn slice_for(file: &Bytes, range: &std::ops::Range<u64>) -> Bytes {
    file.slice(range.start as usize..range.end as usize)
}

#[test]
fn declined_prefetch_recovers_via_single_required_upgrade_and_sync_dispatcher() {
    use super::PollDecode;
    use crate::FileDecoder;
    use crate::io::{IoBudget, IoHints, IoIntent, SyncDispatcher};
    use crate::metadata::OpenOptions;
    use crate::reader::{ParquetReader, ReadOptions};

    let (file, expected) = two_rg_file();
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();

    // 1. Manual protocol: decline slot 0 (Prefetch), verify no immediate re-issue,
    //    complete slots 1 & 2, verify single fresh Required upgrade on poll.
    let mut decoder = FileDecoder::try_new(meta.clone(), ReadOptions::default()).unwrap();
    decoder.start_head_with_prefetch(&[0, 1]).unwrap();
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 3);
    assert_eq!(reqs[0].intent, IoIntent::Prefetch);
    assert_eq!(reqs[1].intent, IoIntent::Prefetch);
    assert_eq!(reqs[2].intent, IoIntent::Required);
    let len0 = reqs[0].range.end - reqs[0].range.start;
    let len1 = reqs[1].range.end - reqs[1].range.start;
    let len2 = reqs[2].range.end - reqs[2].range.start;
    assert_eq!(
        decoder.memory_usage().in_flight_request_bytes,
        len0 + len1 + len2
    );

    // Declining a Prefetch succeeds without failing the decoder and does NOT
    // enqueue a replacement Prefetch immediately.
    decoder.decline(reqs[0].id).unwrap();
    let mut immediate = Vec::new();
    decoder.drain_requests(&mut immediate);
    assert!(
        immediate.is_empty(),
        "declined prefetch must not immediately re-issue: {immediate:?}"
    );
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len1 + len2);

    // Complete slots 1 and 2.
    decoder
        .complete(reqs[1].id, slice_for(&file, &reqs[1].range))
        .unwrap();
    decoder
        .complete(reqs[2].id, slice_for(&file, &reqs[2].range))
        .unwrap();
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(
        decoder.memory_usage().buffered_compressed_bytes,
        len1 + len2
    );

    // Polling upgrades slot 0 once to a fresh Required request; a second poll
    // before draining must not enqueue a duplicate.
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::NeedIo
    ));
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::NeedIo
    ));
    let mut upgraded = Vec::new();
    decoder.drain_requests(&mut upgraded);
    assert_eq!(upgraded.len(), 1);
    assert_ne!(upgraded[0].id, reqs[0].id);
    assert_eq!(upgraded[0].intent, IoIntent::Required);
    assert_eq!(upgraded[0].range, reqs[0].range);
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len0);

    decoder
        .complete(upgraded[0].id, slice_for(&file, &upgraded[0].range))
        .unwrap();
    let PollDecode::Ready(rg) = decoder.poll_row_group().unwrap() else {
        panic!("expected Ready after upgraded Required request completed");
    };
    let got = as_arrow_batches(rg);
    assert_eq!(got, vec![expected[0].clone()]);

    // 2. Real SyncDispatcher + IoScheduler with `max_buffered_bytes = 0`
    //    (declines every prefetch): must recover on round 2 without hitting
    //    `idle_rounds >= 2`.
    let mut decoder = FileDecoder::try_new(meta, ReadOptions::default()).unwrap();
    decoder.start_head_with_prefetch(&[0, 1, 2]).unwrap();
    let mut dispatcher =
        SyncDispatcher::new(IoHints::LOCAL, IoBudget::new().with_max_buffered_bytes(0));
    let mut batches = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::Ready(b) => {
                dispatcher.progressed();
                batches.push(par1_arrow::convert::batch_to_arrow(b).unwrap());
            }
            PollDecode::RowGroupSkipped { .. } => dispatcher.progressed(),
            PollDecode::NeedIo => dispatcher.round(&file, &mut decoder).unwrap(),
            PollDecode::Finished => break,
        }
    }
    assert_eq!(batches, expected);
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
}

#[test]
fn failed_prefetch_recovers_like_decline_while_required_failures_end_read() {
    use std::io;

    use par1_format::errors::ParquetError;

    use super::PollDecode;
    use crate::FileDecoder;
    use crate::io::IoIntent;
    use crate::metadata::OpenOptions;
    use crate::reader::{ParquetReader, ReadOptions};

    let (file, expected) = two_rg_file();
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();

    // 1. Failed Prefetch counts as declined: no error, no immediate re-issue,
    //    upgrades to fresh Required on next poll, and completes without error.
    let mut decoder = FileDecoder::try_new(meta.clone(), ReadOptions::default()).unwrap();
    decoder.start_head_with_prefetch(&[0]).unwrap();
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    assert_eq!(reqs[0].intent, IoIntent::Prefetch);
    let len0 = reqs[0].range.end - reqs[0].range.start;
    let total_in_flight = decoder.memory_usage().in_flight_request_bytes;

    decoder.fail(reqs[0].id, io::Error::other("transient prefetch failure"));
    assert_eq!(
        decoder.memory_usage().in_flight_request_bytes,
        total_in_flight - len0
    );
    let mut immediate = Vec::new();
    decoder.drain_requests(&mut immediate);
    assert!(immediate.is_empty());

    for r in &reqs[1..] {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::NeedIo
    ));
    let mut upgraded = Vec::new();
    decoder.drain_requests(&mut upgraded);
    assert_eq!(upgraded.len(), 1);
    assert_ne!(upgraded[0].id, reqs[0].id);
    assert_eq!(upgraded[0].intent, IoIntent::Required);
    decoder
        .complete(upgraded[0].id, slice_for(&file, &upgraded[0].range))
        .unwrap();
    let PollDecode::Ready(rg) = decoder.poll_row_group().unwrap() else {
        panic!("expected Ready after failed prefetch upgraded to Required");
    };
    let got = as_arrow_batches(rg);
    assert_eq!(got, vec![expected[0].clone()]);

    // 2. Declined Required still fails the read immediately and on next poll.
    let mut dec_req = FileDecoder::try_new(meta.clone(), ReadOptions::default()).unwrap();
    assert!(matches!(
        dec_req.poll_row_group().unwrap(),
        PollDecode::NeedIo
    ));
    let mut reqs = Vec::new();
    dec_req.drain_requests(&mut reqs);
    assert!(matches!(
        dec_req.decline(reqs[0].id),
        Err(ParquetError::InvalidInput(_))
    ));
    assert!(matches!(
        dec_req.poll_row_group(),
        Err(ParquetError::InvalidInput(_))
    ));

    // 3. Failed Required still fails the next poll with `ParquetError::Io`.
    let mut fail_req = FileDecoder::try_new(meta, ReadOptions::default()).unwrap();
    assert!(matches!(
        fail_req.poll_row_group().unwrap(),
        PollDecode::NeedIo
    ));
    let mut reqs = Vec::new();
    fail_req.drain_requests(&mut reqs);
    fail_req.fail(reqs[0].id, io::Error::other("disk read error"));
    assert!(matches!(
        fail_req.poll_row_group(),
        Err(ParquetError::Io(_))
    ));
}

#[test]
fn abandoned_prefetch_and_required_requests_preserve_memory_accounting() {
    use std::io;

    use super::{PollDecode, SkipReason};
    use crate::FileDecoder;
    use crate::metadata::OpenOptions;
    use crate::reader::{ParquetReader, ReadOptions};

    let (file, _) = two_rg_file();
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();

    // Case 1: skip_row_group abandons both Prefetch and Required in-flight
    // requests and drops buffered bytes from already-completed slots.
    let mut decoder = FileDecoder::try_new(meta.clone(), ReadOptions::default()).unwrap();
    decoder.start_head_with_prefetch(&[0]).unwrap();
    let mut reqs = Vec::new();
    decoder.drain_requests(&mut reqs);
    let len0 = reqs[0].range.end - reqs[0].range.start;
    let len1 = reqs[1].range.end - reqs[1].range.start;
    let len2 = reqs[2].range.end - reqs[2].range.start;
    // Complete slot 2 so `buffered_compressed_bytes` is non-zero before skip.
    decoder
        .complete(reqs[2].id, slice_for(&file, &reqs[2].range))
        .unwrap();
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, len2);
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len0 + len1);

    assert!(decoder.skip_row_group(0));
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len0 + len1);

    // Abandoned Prefetch answered via `decline` and abandoned Required via `fail`.
    decoder.decline(reqs[0].id).unwrap();
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, len1);
    decoder.fail(reqs[1].id, io::Error::other("late failure"));
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::RowGroupSkipped {
            row_group: 0,
            reason: SkipReason::CallerSkipped
        }
    ));

    // Case 2: tighten_limit(0) abandons undrained + drained requests without error
    // and accepts `complete` on abandoned Prefetch/Required requests.
    let mut decoder = FileDecoder::try_new(meta, ReadOptions::default()).unwrap();
    decoder.start_head_with_prefetch(&[0, 1]).unwrap();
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

    use super::{PollDecode, SkipReason};
    use crate::FileDecoder;
    use crate::io::IoIntent;
    use crate::metadata::OpenOptions;
    use crate::reader::{ParquetReader, ReadOptions};

    let (file, expected) = two_rg_file();
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();

    // Plan [0, 1, 1]: abandon plan_idx=0 (RG 0) while keeping its drained
    // requests in flight, then process plan_idx=1 (first RG 1) and plan_idx=2
    // (second RG 1) with independent `plan_idx` ownership and late answers to
    // plan_idx=0's abandoned requests arriving mid-flight.
    let mut decoder =
        FileDecoder::try_new(meta, ReadOptions::new().with_row_groups([0, 1, 1])).unwrap();
    decoder.start_head_with_prefetch(&[0]).unwrap();
    assert_eq!(decoder.head.as_ref().unwrap().plan_idx(), 0);
    let mut rg0_reqs = Vec::new();
    decoder.drain_requests(&mut rg0_reqs);
    assert!(decoder.skip_row_group(0));
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::RowGroupSkipped {
            row_group: 0,
            reason: SkipReason::CallerSkipped
        }
    ));

    // Occurrence 1 (plan_idx = 1, row_group = 1): Prefetch slot 0 declined.
    decoder.start_head_with_prefetch(&[0]).unwrap();
    assert_eq!(decoder.head.as_ref().unwrap().plan_idx(), 1);
    let mut occ1_reqs = Vec::new();
    decoder.drain_requests(&mut occ1_reqs);
    assert!(
        occ1_reqs
            .iter()
            .all(|r| decoder.outstanding[&r.id].plan_idx == 1)
    );

    // Late answer to abandoned plan_idx=0 arrives while plan_idx=1 is in flight:
    // must NOT touch plan_idx=1's Fetch.
    let occ1_missing_before = match decoder.head.as_ref().unwrap() {
        super::plan::LoadingRowGroup::FetchAll(f) => f.missing,
        other => panic!("expected FetchAll, got {other:?}"),
    };
    decoder
        .complete(rg0_reqs[0].id, slice_for(&file, &rg0_reqs[0].range))
        .unwrap();
    decoder.decline(rg0_reqs[1].id).unwrap();
    decoder.fail(rg0_reqs[2].id, io::Error::other("stale"));
    match decoder.head.as_ref().unwrap() {
        super::plan::LoadingRowGroup::FetchAll(f) => {
            assert_eq!(f.missing, occ1_missing_before);
            assert_eq!(f.buffered, 0);
        }
        other => panic!("expected FetchAll, got {other:?}"),
    }

    // Decline slot 0 (Prefetch), complete slots 1 & 2, upgrade slot 0.
    decoder.decline(occ1_reqs[0].id).unwrap();
    for r in &occ1_reqs[1..] {
        decoder.complete(r.id, slice_for(&file, &r.range)).unwrap();
    }
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::NeedIo
    ));
    let mut up1 = Vec::new();
    decoder.drain_requests(&mut up1);
    assert_eq!(up1.len(), 1);
    assert_eq!(decoder.outstanding[&up1[0].id].plan_idx, 1);
    assert_eq!(up1[0].intent, IoIntent::Required);
    decoder
        .complete(up1[0].id, slice_for(&file, &up1[0].range))
        .unwrap();
    let PollDecode::Ready(rg) = decoder.poll_row_group().unwrap() else {
        panic!("expected Ready for plan_idx=1");
    };
    let got1 = as_arrow_batches(rg);
    assert_eq!(got1, vec![expected[1].clone()]);

    // Occurrence 2 (plan_idx = 2, row_group = 1): independent plan_idx=2, fail
    // slot 1 (Prefetch), upgrade and complete.
    decoder.start_head_with_prefetch(&[1]).unwrap();
    assert_eq!(decoder.head.as_ref().unwrap().plan_idx(), 2);
    let mut occ2_reqs = Vec::new();
    decoder.drain_requests(&mut occ2_reqs);
    assert!(
        occ2_reqs
            .iter()
            .all(|r| decoder.outstanding[&r.id].plan_idx == 2)
    );
    decoder.fail(occ2_reqs[1].id, io::Error::other("prefetch fail"));
    decoder
        .complete(occ2_reqs[0].id, slice_for(&file, &occ2_reqs[0].range))
        .unwrap();
    decoder
        .complete(occ2_reqs[2].id, slice_for(&file, &occ2_reqs[2].range))
        .unwrap();
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::NeedIo
    ));
    let mut up2 = Vec::new();
    decoder.drain_requests(&mut up2);
    assert_eq!(up2.len(), 1);
    assert_eq!(decoder.outstanding[&up2[0].id].plan_idx, 2);
    assert_eq!(up2[0].intent, IoIntent::Required);
    decoder
        .complete(up2[0].id, slice_for(&file, &up2[0].range))
        .unwrap();
    let PollDecode::Ready(rg) = decoder.poll_row_group().unwrap() else {
        panic!("expected Ready for plan_idx=2");
    };
    let got2 = as_arrow_batches(rg);
    assert_eq!(got2, vec![expected[1].clone()]);
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::Finished
    ));
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
}

#[test]
fn adaptive_cold_start_tier_size_and_registration_tiebreak() {
    use std::sync::atomic::{AtomicU64, Ordering};

    use arrow_array::{Int32Array, Int64Array};
    use par1_arrow::writer::{ParquetWriter, WriterProperties};
    use par1_format::metadata::{ColumnChunkMetaData, PageEncodingStats, RowGroupMetaData};
    use par1_format::types::{Encoding, PageType};
    use par1_ir::bitmap::BitBufferBuilder;
    use par1_ir::schema::DataType as IrType;
    use par1_ir::{Bitmap, IrBatch, IrColumn};

    use super::FilterMetrics;
    use super::adaptive::{AdaptiveFeedback, cold_filter_keys, rank_adaptive_filters};
    use crate::filter::compile::{CompileCtl, FilterPlan};
    use crate::filter::{
        ColumnFilter, ColumnPred, ColumnTarget, DynamicFilter, Filter, FilterOrder, ScalarValue,
    };
    use crate::metadata::OpenOptions;
    use crate::reader::ParquetReader;
    use crate::settings::Projection;

    struct DummyArrayFilter;
    impl ColumnFilter for DummyArrayFilter {
        fn filter(&self, values: &IrColumn, _: &IrType) -> par1_format::errors::Result<Bitmap> {
            let mut mask = BitBufferBuilder::new(values.len());
            mask.append_n(values.len(), true);
            Ok(mask.finish_bitmap())
        }
    }

    struct StubDyn(AtomicU64);
    impl DynamicFilter for StubDyn {
        fn generation(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }
        fn current(&self) -> Option<ColumnPred> {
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
    let mut writer =
        ParquetWriter::try_new(&mut out, schema, Some(WriterProperties::builder().build()))
            .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(out);
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();

    // Synthesize controlled RowGroupMetaData sizes & encoding_stats to verify
    // every cold-start tier, compressed-size tie-break, and registration tie-break.
    let make_chunk = |size: i64, dict: bool| -> ColumnChunkMetaData {
        let mut c = ColumnChunkMetaData::default();
        c.total_compressed_size = size;
        if dict {
            c.dictionary_page_offset = Some(4);
            c.encoding_stats = Some(vec![
                PageEncodingStats::new(PageType::DICTIONARY_PAGE, Encoding::PLAIN, 1),
                PageEncodingStats::new(PageType::DATA_PAGE, Encoding::RLE_DICTIONARY, 1),
            ]);
        } else {
            c.encoding_stats = Some(vec![PageEncodingStats::new(
                PageType::DATA_PAGE,
                Encoding::PLAIN,
                1,
            )]);
        }
        c
    };
    let mut rg_meta = RowGroupMetaData::default();
    rg_meta.columns = vec![
        make_chunk(9000, false), // 0: null_col
        make_chunk(200, true),   // 1: dict_small
        make_chunk(800, true),   // 2: dict_large
        make_chunk(300, false),  // 3: fixed_small
        make_chunk(300, false),  // 4: fixed_large (same compressed size as fixed_small)
        make_chunk(150, false),  // 5: varlen_plain (smaller size, but BYTE_ARRAY tier 3)
    ];

    let dyn_src = Arc::new(StubDyn(AtomicU64::new(0)));
    // Register in mixed order to verify complete cold-start sorting.
    let filters = vec![
        // id 0: Batch (tier 5)
        Filter::Batch {
            projection: Projection::names(["fixed_small", "varlen_plain"]),
            filter: Arc::new(|batch: &IrBatch| {
                let mut mask = BitBufferBuilder::new(batch.row_count());
                mask.append_n(batch.row_count(), true);
                Ok(mask.finish_bitmap())
            }),
        },
        // id 1: Column hook (tier 4)
        Filter::Column {
            target: ColumnTarget::Name("fixed_small".into()),
            filter: Arc::new(DummyArrayFilter),
        },
        // id 2: Variable-width PLAIN BYTE_ARRAY (tier 3, size 150)
        Filter::Pred {
            target: ColumnTarget::Name("varlen_plain".into()),
            pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"s1"))),
            null_allowed: false,
        },
        // id 3: Fixed-width PLAIN (tier 2, size 300, id 3)
        Filter::Pred {
            target: ColumnTarget::Name("fixed_large".into()),
            pred: ColumnPred::Eq(ScalarValue::Int64(200)),
            null_allowed: false,
        },
        // id 4: Fixed-width PLAIN (tier 2, size 300, id 4 -> tie-breaks after id 3)
        Filter::Pred {
            target: ColumnTarget::Name("fixed_small".into()),
            pred: ColumnPred::Eq(ScalarValue::Int32(20)),
            null_allowed: false,
        },
        // id 5: Dict-encoded (tier 1, size 800)
        Filter::Pred {
            target: ColumnTarget::Name("dict_large".into()),
            pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"x"))),
            null_allowed: false,
        },
        // id 6: Dict-encoded (tier 1, size 200 -> before id 5)
        Filter::Pred {
            target: ColumnTarget::Name("dict_small".into()),
            pred: ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(b"a"))),
            null_allowed: false,
        },
        // id 7: IsNull (tier 0, even though compressed size is 9000)
        Filter::Pred {
            target: ColumnTarget::Name("null_col".into()),
            pred: ColumnPred::IsNull,
            null_allowed: false,
        },
        // id 8: Dynamic on dict_small (tier 1, size 200, id 8 -> after id 6)
        Filter::Dynamic {
            target: ColumnTarget::Name("dict_small".into()),
            source: Arc::clone(&dyn_src) as Arc<dyn DynamicFilter>,
        },
    ];

    let ctl = CompileCtl {
        parquet_schema: meta.parquet_schema(),
        mapping: meta.leaf_mapping().mapping(),
        utf8_replace: false,
    };
    let compiled = FilterPlan::compile(&ctl, &filters, FilterOrder::Adaptive).unwrap();
    let keys = cold_filter_keys(&compiled, &rg_meta, meta.parquet_schema());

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
    use par1_arrow::writer::{ParquetWriter, WriterProperties};

    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("gate", DataType::Int32, false),
        Field::new("id", DataType::Int64, false),
        Field::new("s", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(500)
        .build();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut out, Arc::clone(&schema), Some(props)).unwrap();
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
    writer.close().unwrap();
    Bytes::from(out)
}

#[test]
fn sparse_filtered_windows_read_output_columns_once_per_batch() {
    use arrow_array::{Int64Array, StringViewArray};
    use par1_ir::column::ColumnData;

    use crate::filter::{ColumnPred, ColumnTarget, Filter, FilterOrder, ScalarValue};
    use crate::metadata::{OpenOptions, SchemaOptions};
    use crate::reader::{ParquetReader, ReadOptions};
    use crate::{FetchPolicy, Projection, PruningOptions};

    const ROWS: i64 = 20_000;
    const BATCH: usize = 128;
    let file = sparse_filter_file(ROWS);
    let config = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let meta = ParquetReader::open_metadata(&file, config).unwrap();
    let want: Vec<i64> = (0..ROWS)
        .filter(|i| i % 37 == 0 && !(2000..5000).contains(i) && i % 2 == 0)
        .collect();
    let eq = |column: &str| Filter::Pred {
        target: ColumnTarget::Name(column.into()),
        pred: ColumnPred::Eq(ScalarValue::Int32(0)),
        null_allowed: false,
    };

    for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
        for limit in [None, Some(want.len() - 3)] {
            let mut options = ReadOptions::new()
                .with_projection(Projection::names(["id", "s"]))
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
            let mut reader =
                ParquetReader::from_metadata(file.clone(), meta.clone(), options).unwrap();
            let mut convert =
                par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(reader.schema()))
                    .unwrap();
            let (mut ids, mut strings) = (Vec::new(), Vec::new());
            for batch in reader.by_ref() {
                let batch = batch.unwrap();
                assert!(batch.row_count() <= BATCH);
                let ColumnData::View { buffers, .. } = batch.column(1).unwrap().data() else {
                    panic!("expected views")
                };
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
    use par1_arrow::writer::{ParquetWriter, WriterProperties};
    use par1_ir::column::ColumnData;

    use crate::filter::{ColumnFilter, ColumnPred, ColumnTarget, Filter, FilterOrder, ScalarValue};
    use crate::metadata::{OpenOptions, SchemaOptions};
    use crate::reader::{ParquetReader, ReadOptions};
    use crate::{FetchPolicy, Projection, PruningOptions};

    struct ContainsMarker;
    impl ColumnFilter for ContainsMarker {
        fn filter(
            &self,
            column: &par1_ir::IrColumn,
            _data_type: &par1_ir::schema::DataType,
        ) -> par1_format::errors::Result<par1_ir::Bitmap> {
            let ColumnData::View { views, buffers } = column.data() else {
                panic!("expected View column");
            };
            let slice = views.as_slice().unwrap();
            let offset = column.offset();
            let len = column.len();
            let mut out = par1_ir::bitmap::BitBufferBuilder::new(len);
            for &v in &slice[offset..offset + len] {
                let vlen = v as u32 as usize;
                let hit = if vlen <= 12 {
                    let bytes = v.to_le_bytes();
                    bytes[4..4 + vlen].windows(6).any(|w| w == b"needle")
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let bo = (v >> 96) as u32 as usize;
                    buffers[bi].bytes()[bo..bo + vlen]
                        .windows(6)
                        .any(|w| w == b"needle")
                };
                out.append(hit);
            }
            Ok(out.finish_bitmap())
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
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(1000)
        .set_data_page_size_limit(1024 * 1024)
        .build();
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
    let mut writer = ParquetWriter::try_new(&mut out, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);

    let config = OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let meta = ParquetReader::open_metadata(&file, config).unwrap();

    // Case 1: Materialized FilterAndOutput (`url` via Column hook) + FilterOnly
    // (`gate == 0` creating empty windows where `url` stays Undecoded) +
    // OutputOnly (`id`, `payload`).
    let want_case1: Vec<i64> = (0..ROWS)
        .filter(|i| !(1000..2200).contains(i) && i % 2 == 0 && i % 41 == 0)
        .collect();
    assert!(want_case1.len() > 20 && want_case1.len() < BATCH);
    for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
        for batch_bytes in [64 << 20, 4096] {
            let mut reader = ParquetReader::from_metadata(
                file.clone(),
                meta.clone(),
                ReadOptions::new()
                    .with_projection(Projection::names(["url", "id", "payload"]))
                    .with_filters([
                        Filter::Pred {
                            target: ColumnTarget::Name("gate".into()),
                            pred: ColumnPred::Eq(ScalarValue::Int32(0)),
                            null_allowed: false,
                        },
                        Filter::Column {
                            target: ColumnTarget::Name("url".into()),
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
            .unwrap();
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
                    let ColumnData::View {
                        buffers: p_bufs, ..
                    } = batch.column(2).unwrap().data()
                    else {
                        panic!("expected views for payload");
                    };
                    // OutputOnly `payload` read once over all joined windows.
                    assert!(
                        p_bufs.len() <= 1,
                        "case1 {order:?}: payload had {} buffers",
                        p_bufs.len()
                    );
                    let ColumnData::View {
                        buffers: u_bufs, ..
                    } = batch.column(0).unwrap().data()
                    else {
                        panic!("expected views for url");
                    };
                    let u_buf_bytes: usize = u_bufs.iter().map(|b| b.bytes().len()).sum();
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
    let mut reader = ParquetReader::from_metadata(
        file,
        meta,
        ReadOptions::new()
            .with_projection(Projection::names(["phrase", "id", "payload"]))
            .with_filter(Filter::Pred {
                target: ColumnTarget::Name("phrase".into()),
                pred: ColumnPred::NotEq(ScalarValue::Bytes(Bytes::new())),
                null_allowed: false,
            })
            .with_fetch_policy(FetchPolicy::RowGroup)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(BATCH)
            .with_window_bytes(4096),
    )
    .unwrap();
    let mut convert =
        par1_arrow::convert::ArrowBatchConverter::try_new(Arc::clone(reader.schema())).unwrap();
    let (mut got_phrases, mut got_ids, mut got_payloads) = (Vec::new(), Vec::new(), Vec::new());
    let mut batches_seen = 0usize;
    for batch in reader.by_ref() {
        let batch = batch.unwrap();
        batches_seen += 1;
        let ColumnData::View {
            buffers: p_bufs, ..
        } = batch.column(2).unwrap().data()
        else {
            panic!("expected views for payload");
        };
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
