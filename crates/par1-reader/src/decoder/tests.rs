//! Tests of [`RowGroupDecoder`] that the file-level tests cannot reach: batches
//! cut short by a column whose 32-bit offsets would overflow.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, LargeBinaryArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::metadata::{MetadataOptions, read_footer};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::prelude::*;

use super::{DecodeColumn, RowGroupDecoder};
use crate::column::tests::{TestChunk, byte_limited_reader};
use crate::column::{ChunkMeta, ChunkOptions, ColumnChunkDecoder};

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
            let columns: Vec<DecodeColumn> = chunks
                .iter()
                .zip(schema.fields())
                .map(|(chunk, field)| {
                    DecodeColumn::flat(0, Arc::clone(&chunk.column), field.data_type().clone())
                })
                .collect();
            let readers: Vec<ColumnChunkDecoder> = chunks
                .iter()
                .zip(&columns)
                .zip(limits)
                .map(|((chunk, column), limit)| match limit {
                    usize::MAX => ColumnChunkDecoder::try_new(
                        chunk.data.clone(),
                        &chunk.column,
                        &chunk.meta,
                        &column.data_type,
                        &ChunkOptions::default(),
                    )
                    .unwrap(),
                    limit => byte_limited_reader(chunk, &column.data_type, limit),
                })
                .collect();
            let task = RowGroupDecoder::with_readers(
                range.clone(),
                Arc::clone(&schema),
                columns.into(),
                readers,
                batch_size,
            );
            let batches: Vec<RecordBatch> = task.map(Result::unwrap).collect();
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

/// A 2-row-group, 3-column (`id`, `a`, `b`) Parquet file for `FileDecoder`
/// request/prefetch tests, plus the full decoded batches.
fn two_rg_file() -> (Bytes, Vec<RecordBatch>) {
    use arrow_array::Int64Array;
    use par1_writer::{ParquetWriter, WriterProperties};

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

fn slice_for(file: &Bytes, range: &std::ops::Range<u64>) -> Bytes {
    file.slice(range.start as usize..range.end as usize)
}

#[test]
fn declined_prefetch_recovers_via_single_required_upgrade_and_sync_dispatcher() {
    use super::PollDecode;
    use crate::io::{IoBudget, IoHints, IoIntent, SyncDispatcher};
    use crate::metadata::{OpenConfig, ReaderMetadata};
    use crate::reader::FileDecoderBuilder;

    let (file, expected) = two_rg_file();
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();

    // 1. Manual protocol: decline slot 0 (Prefetch), verify no immediate re-issue,
    //    complete slots 1 & 2, verify single fresh Required upgrade on poll.
    let mut decoder = FileDecoderBuilder::new(meta.clone()).build().unwrap();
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
    let got: Vec<RecordBatch> = rg.map(Result::unwrap).collect();
    assert_eq!(got, vec![expected[0].clone()]);

    // 2. Real SyncDispatcher + IoScheduler with `max_buffered_bytes = 0`
    //    (declines every prefetch): must recover on round 2 without hitting
    //    `idle_rounds >= 2`.
    let mut decoder = FileDecoderBuilder::new(meta).build().unwrap();
    decoder.start_head_with_prefetch(&[0, 1, 2]).unwrap();
    let mut dispatcher = SyncDispatcher::new(
        IoHints::LOCAL,
        IoBudget {
            max_buffered_bytes: 0,
            ..IoBudget::default()
        },
    );
    let mut batches = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            PollDecode::Ready(b) => {
                dispatcher.progressed();
                batches.push(b);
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
    use crate::io::IoIntent;
    use crate::metadata::{OpenConfig, ReaderMetadata};
    use crate::reader::FileDecoderBuilder;

    let (file, expected) = two_rg_file();
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();

    // 1. Failed Prefetch counts as declined: no error, no immediate re-issue,
    //    upgrades to fresh Required on next poll, and completes without error.
    let mut decoder = FileDecoderBuilder::new(meta.clone()).build().unwrap();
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
    let got: Vec<RecordBatch> = rg.map(Result::unwrap).collect();
    assert_eq!(got, vec![expected[0].clone()]);

    // 2. Declined Required still fails the read immediately and on next poll.
    let mut dec_req = FileDecoderBuilder::new(meta.clone()).build().unwrap();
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
    let mut fail_req = FileDecoderBuilder::new(meta).build().unwrap();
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
    use crate::metadata::{OpenConfig, ReaderMetadata};
    use crate::reader::FileDecoderBuilder;

    let (file, _) = two_rg_file();
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();

    // Case 1: skip_row_group abandons both Prefetch and Required in-flight
    // requests and drops buffered bytes from already-completed slots.
    let mut decoder = FileDecoderBuilder::new(meta.clone()).build().unwrap();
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
    let mut decoder = FileDecoderBuilder::new(meta).build().unwrap();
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
    use crate::io::IoIntent;
    use crate::metadata::{OpenConfig, ReaderMetadata};
    use crate::reader::FileDecoderBuilder;

    let (file, expected) = two_rg_file();
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();

    // Plan [0, 1, 1]: abandon plan_idx=0 (RG 0) while keeping its drained
    // requests in flight, then process plan_idx=1 (first RG 1) and plan_idx=2
    // (second RG 1) with independent `plan_idx` ownership and late answers to
    // plan_idx=0's abandoned requests arriving mid-flight.
    let mut decoder = FileDecoderBuilder::new(meta)
        .with_row_groups([0, 1, 1])
        .build()
        .unwrap();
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
        super::plan::HeadState::FetchAll(f) => f.missing,
        other => panic!("expected FetchAll, got {other:?}"),
    };
    decoder
        .complete(rg0_reqs[0].id, slice_for(&file, &rg0_reqs[0].range))
        .unwrap();
    decoder.decline(rg0_reqs[1].id).unwrap();
    decoder.fail(rg0_reqs[2].id, io::Error::other("stale"));
    match decoder.head.as_ref().unwrap() {
        super::plan::HeadState::FetchAll(f) => {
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
    let got1: Vec<RecordBatch> = rg.map(Result::unwrap).collect();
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
    let got2: Vec<RecordBatch> = rg.map(Result::unwrap).collect();
    assert_eq!(got2, vec![expected[1].clone()]);
    assert!(matches!(
        decoder.poll_row_group().unwrap(),
        PollDecode::Finished
    ));
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
}
