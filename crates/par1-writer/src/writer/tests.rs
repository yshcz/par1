use std::collections::VecDeque;
use std::future::{Future, ready};
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use par1_format::types::{Encoding, PageType};
use par1_ir::buffer::IrBuf;
use par1_ir::schema::{IrField, IrSchema, IrType};
use par1_ir::{IrBatch, IrColumn};
use parquet::file::reader::{FileReader, SerializedFileReader};

use crate::io::{AsyncWriteSink, WriteFuture};
use crate::leaf::compute_leaves;
use crate::options::{BloomFilterOptions, BloomFilterPosition, ColumnOptions, DataPageVersion};
use crate::{AsyncParquetWriter, ParquetWriter, WriteOptions};

fn block_ready<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("future unexpectedly returned Pending"),
    }
}

fn sample_schema() -> Arc<IrSchema> {
    Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("score", IrType::Int32, false),
    ]))
}

fn sample_batch(schema: &Arc<IrSchema>, start: i64, len: usize) -> IrBatch {
    let ids: Vec<i64> = (0..len).map(|i| start + i as i64).collect();
    let scores: Vec<i32> = (0..len).map(|i| ((start + i as i64) * 7) as i32).collect();
    let c0 = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, len, None).unwrap();
    let c1 = IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(scores), 0, len, None).unwrap();

    IrBatch::try_new(Arc::clone(schema), vec![c0, c1], len).unwrap()
}

#[derive(Default)]
struct RecordingSink {
    bytes: Vec<u8>,
    writes: Vec<Bytes>,
    flushes: usize,
    completed: bool,
    aborted: bool,
    fail_after_writes: Option<usize>,
    fail_on_complete: bool,
    fail_on_abort: bool,
}

impl AsyncWriteSink for RecordingSink {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        if let Some(limit) = self.fail_after_writes
            && self.writes.len() >= limit
        {
            return Box::pin(ready(Err(io::Error::other("injected write error"))));
        }
        self.bytes.extend_from_slice(&buf);
        self.writes.push(buf);
        Box::pin(ready(Ok(())))
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        self.flushes += 1;
        Box::pin(ready(Ok(())))
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        if self.fail_on_complete {
            return Box::pin(ready(Err(io::Error::other("injected complete error"))));
        }
        self.completed = true;
        Box::pin(ready(Ok(())))
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        self.aborted = true;
        if self.fail_on_abort {
            return Box::pin(ready(Err(io::Error::other("injected abort error"))));
        }
        Box::pin(ready(Ok(())))
    }
}

#[test]
fn sync_and_async_are_byte_identical_and_decouple_data_page_version() {
    let schema = sample_schema();
    let b1 = sample_batch(&schema, 0, 120);
    let b2 = sample_batch(&schema, 120, 130);

    for page_version in [DataPageVersion::V1, DataPageVersion::V2] {
        for bf_pos in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End] {
            let options = WriteOptions::new()
                .with_data_page_version(page_version)
                .with_max_row_group_rows(Some(80))
                .with_dictionary(false)
                .with_bloom_filter_position(bf_pos)
                .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.05)))
                .with_column(
                    "score",
                    ColumnOptions::new().with_encoding(Encoding::DELTA_BINARY_PACKED),
                )
                .with_metadata("k1", Some("v1".to_string()));

            let mut sync_w =
                ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options.clone())
                    .unwrap();
            sync_w.write(&b1).unwrap();
            sync_w.flush().unwrap();
            sync_w.write(&b2).unwrap();
            sync_w.append_metadata("k2", Some("v2".to_string()));
            let (sync_meta, sync_bytes) = sync_w.finish_into_inner().unwrap();

            let mut async_w = AsyncParquetWriter::try_new_with(
                RecordingSink::default(),
                Arc::clone(&schema),
                options,
            )
            .unwrap();
            block_ready(async_w.write(&b1)).unwrap();
            block_ready(async_w.flush()).unwrap();
            block_ready(async_w.write(&b2)).unwrap();
            async_w.append_metadata("k2", Some("v2".to_string()));
            let (async_meta, sink) = block_ready(async_w.finish_into_inner()).unwrap();

            assert!(sink.completed);
            assert!(!sink.aborted);
            assert_eq!(sink.flushes, 1);
            assert_eq!(sink.bytes, sync_bytes);
            assert_eq!(async_meta.footer().properties().num_rows(), 250);
            assert_eq!(sync_meta.footer().properties().num_rows(), 250);
            assert_eq!(async_meta.footer().num_row_groups(), 4);

            // Per parquet.thrift, FileMetaData.version is always 1.
            assert_eq!(async_meta.footer().properties().version(), 1);

            // DataPageVersion::V2 does NOT silently switch fallback encoding away from PLAIN.
            let id_col = async_meta.footer().row_groups()[0].column(0);
            let stats = id_col.encoding_stats().unwrap();
            let expected_page = match page_version {
                DataPageVersion::V1 => PageType::DATA_PAGE,
                DataPageVersion::V2 => PageType::DATA_PAGE_V2,
            };
            assert!(
                stats
                    .iter()
                    .any(|s| s.page_type() == expected_page && s.encoding() == Encoding::PLAIN),
                "expected {expected_page:?} + PLAIN for id column, got {stats:?}"
            );

            // Explicitly configured DELTA_BINARY_PACKED on `score` is respected for both V1 and V2.
            let score_col = async_meta.footer().row_groups()[0].column(1);
            let score_stats = score_col.encoding_stats().unwrap();
            assert!(score_stats.iter().any(|s| {
                s.page_type() == expected_page && s.encoding() == Encoding::DELTA_BINARY_PACKED
            }));

            // Verify readable by reference `parquet` crate.
            let reader = SerializedFileReader::new(Bytes::from(sync_bytes)).unwrap();
            assert_eq!(reader.metadata().file_metadata().version(), 1);
            assert_eq!(reader.metadata().file_metadata().num_rows(), 250);
        }
    }
}

#[test]
fn parallel_assembly_works_without_allocating_internal_encoders() {
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 64);
    let options = WriteOptions::new().with_dictionary(false);

    // Reference sequential write.
    let mut seq =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options.clone()).unwrap();
    seq.write(&batch).unwrap();
    seq.flush_row_group().unwrap();
    seq.write(&batch).unwrap();
    let (_, expected) = seq.finish_into_inner().unwrap();

    // Sync unified parallel write (`write_row_group` + scoped `begin_row_group`).
    let mut sync_w =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options.clone()).unwrap();
    assert_eq!(sync_w.metrics().memory_bytes, 0);
    let mut encoders = sync_w.column_encoders().unwrap();
    let leaves = compute_leaves(&schema, &batch).unwrap();

    let mut chunks: Vec<_> = encoders
        .iter_mut()
        .zip(&leaves)
        .map(|(e, l)| {
            e.write(l).unwrap();
            e.finish_chunk().unwrap()
        })
        .collect();
    sync_w.write_row_group(&mut chunks).unwrap();
    for (e, c) in encoders.iter_mut().zip(chunks) {
        e.recycle(c);
    }

    {
        let mut rg = sync_w.begin_row_group().unwrap();
        for (e, l) in encoders.iter_mut().zip(&leaves) {
            e.write(l).unwrap();
            let mut chunk = e.finish_chunk().unwrap();
            rg.append(&mut chunk).unwrap();
            e.recycle(chunk);
        }
        rg.finish().unwrap();
    }
    assert_eq!(sync_w.metrics().memory_bytes, 0);
    let (_, sync_out) = sync_w.finish_into_inner().unwrap();
    assert_eq!(sync_out, expected);

    // Async unified parallel write (`write_row_group` + scoped `begin_row_group`).
    let mut async_w =
        AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options).unwrap();
    let mut async_enc = async_w.column_encoders().unwrap();
    let mut chunks: Vec<_> = async_enc
        .iter_mut()
        .zip(&leaves)
        .map(|(e, l)| {
            e.write(l).unwrap();
            e.finish_chunk().unwrap()
        })
        .collect();
    block_ready(async_w.write_row_group(&mut chunks)).unwrap();
    for (e, c) in async_enc.iter_mut().zip(chunks) {
        e.recycle(c);
    }
    {
        let mut rg = async_w.begin_row_group().unwrap();
        for (e, l) in async_enc.iter_mut().zip(&leaves) {
            e.write(l).unwrap();
            let mut chunk = e.finish_chunk().unwrap();
            block_ready(rg.append(&mut chunk)).unwrap();
            e.recycle(chunk);
        }
        block_ready(rg.finish()).unwrap();
    }
    assert_eq!(async_w.metrics().memory_bytes, 0);
    let (_, async_out) = block_ready(async_w.finish_into_inner()).unwrap();
    assert_eq!(async_out, expected);
}

#[test]
fn mixing_buffered_rows_and_pre_encoded_chunks_requires_flush_row_group() {
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 10);
    let leaves = compute_leaves(&schema, &batch).unwrap();

    let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    w.write(&batch).unwrap();
    assert_eq!(w.metrics().buffered_rows, 10);
    assert!(matches!(
        (w.begin_row_group()).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
    ));
    assert!(matches!(
        (w.write_row_group(&mut [])).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
    ));
    // Writer remains open and usable.
    w.flush_row_group().unwrap();
    let mut encoders = w.column_encoders().unwrap();
    let mut chunks: Vec<_> = encoders
        .iter_mut()
        .zip(&leaves)
        .map(|(e, l)| {
            e.write(l).unwrap();
            e.finish_chunk().unwrap()
        })
        .collect();
    w.write_row_group(&mut chunks).unwrap();
    let meta = w.finish().unwrap();
    assert_eq!(meta.footer().num_row_groups(), 2);
    assert_eq!(meta.footer().properties().num_rows(), 20);
}

#[test]
fn row_group_guard_drop_rolls_back_when_empty_and_fails_when_partial() {
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 8);
    let leaves = compute_leaves(&schema, &batch).unwrap();

    // Sync: empty drop rolls back.
    let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    {
        let _rg = w.begin_row_group().unwrap();
    }
    w.write(&batch).unwrap();
    let meta = w.finish().unwrap();
    assert_eq!(meta.footer().properties().num_rows(), 8);

    // Sync: partial drop poisons writer.
    let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    let mut enc = w.column_encoders().unwrap();
    enc[0].write(&leaves[0]).unwrap();
    let mut c0 = enc[0].finish_chunk().unwrap();
    {
        let mut rg = w.begin_row_group().unwrap();
        rg.append(&mut c0).unwrap();
    }
    assert!(w.write(&batch).is_err());
    assert!(w.finish().is_err());

    // Async: empty drop rolls back, partial drop poisons writer.
    let mut aw = AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    {
        let _rg = aw.begin_row_group().unwrap();
    }
    block_ready(aw.write(&batch)).unwrap();
    let meta = block_ready(aw.finish()).unwrap();
    assert_eq!(meta.footer().properties().num_rows(), 8);

    let mut aw =
        AsyncParquetWriter::try_new(RecordingSink::default(), Arc::clone(&schema)).unwrap();
    let mut enc = aw.column_encoders().unwrap();
    enc[0].write(&leaves[0]).unwrap();
    let mut c0 = enc[0].finish_chunk().unwrap();
    {
        let mut rg = aw.begin_row_group().unwrap();
        block_ready(rg.append(&mut c0)).unwrap();
    }
    assert!(block_ready(aw.write(&batch)).is_err());
    // Abort still works after failure.
    block_ready(aw.abort()).unwrap();
}

#[test]
fn async_referred_plain_page_is_zero_copy() {
    let schema = Arc::new(IrSchema::new(vec![IrField::new("v", IrType::Int64, false)]));
    let len = 20_000;
    let raw: Vec<u8> = (0..len as i64).flat_map(i64::to_le_bytes).collect();
    let shared = IrBuf::from_vec(raw);
    let orig_start = shared.bytes().as_ptr() as usize;
    let orig_end = orig_start + shared.len();

    let col = IrColumn::from_fixed(&IrType::Int64, shared.into_raw(), 0, len, None).unwrap();
    let batch = IrBatch::try_new(Arc::clone(&schema), vec![col], len).unwrap();

    let options = WriteOptions::new().with_dictionary(false);
    let mut w =
        AsyncParquetWriter::try_new_with(RecordingSink::default(), schema, options).unwrap();
    block_ready(w.write(&batch)).unwrap();
    let (_, sink) = block_ready(w.finish_into_inner()).unwrap();

    let found_zero_copy = sink.writes.iter().any(|buf| {
        let p = buf.as_ptr() as usize;
        p >= orig_start && p + buf.len() <= orig_end && buf.len() >= 32 << 10
    });
    assert!(
        found_zero_copy,
        "expected zero-copy Bytes slice from IrBuf<u8>"
    );
}

#[test]
fn async_abort_and_best_effort_abort_on_finish_error_preserve_original_error() {
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 16);

    // Explicit abort on open writer via `&mut dyn AsyncWriteSink`.
    let mut sink = RecordingSink::default();
    {
        let dyn_sink: &mut dyn AsyncWriteSink = &mut sink;
        let mut w = AsyncParquetWriter::try_new(dyn_sink, Arc::clone(&schema)).unwrap();
        block_ready(w.write(&batch)).unwrap();
        block_ready(w.abort()).unwrap();
    }
    assert!(sink.aborted);
    assert!(!sink.completed);

    // Failing `finish` attempts best-effort abort and preserves the original complete error
    // even when `abort()` itself fails.
    let mut sink = RecordingSink {
        fail_on_complete: true,
        fail_on_abort: true,
        ..Default::default()
    };
    let err = {
        let mut w = AsyncParquetWriter::try_new(&mut sink, Arc::clone(&schema)).unwrap();
        block_ready(w.write(&batch)).unwrap();
        block_ready(w.finish()).unwrap_err()
    };
    assert!(sink.aborted);
    assert!(!sink.completed);
    assert!(
        err.to_string().contains("injected complete error"),
        "unexpected error: {err}"
    );
}

#[test]
fn async_cancelled_write_poisons_writer_and_allows_abort() {
    struct GateSlot {
        done: bool,
        waker: Option<Waker>,
    }
    struct PendingWrite(Arc<Mutex<GateSlot>>);
    impl Future for PendingWrite {
        type Output = io::Result<()>;
        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut slot = self.0.lock().unwrap();
            if slot.done {
                return Poll::Ready(Ok(()));
            }
            slot.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
    #[derive(Default)]
    struct GatedSink {
        pending: VecDeque<Arc<Mutex<GateSlot>>>,
        writes: AtomicUsize,
        aborted: Arc<AtomicBool>,
    }
    impl AsyncWriteSink for GatedSink {
        fn write(&mut self, _buf: Bytes) -> WriteFuture<'_, ()> {
            self.writes.fetch_add(1, Ordering::Relaxed);
            let slot = Arc::new(Mutex::new(GateSlot {
                done: false,
                waker: None,
            }));
            self.pending.push_back(Arc::clone(&slot));
            Box::pin(PendingWrite(slot))
        }
        fn complete(&mut self) -> WriteFuture<'_, ()> {
            Box::pin(ready(Ok(())))
        }
        fn abort(&mut self) -> WriteFuture<'_, ()> {
            self.aborted.store(true, Ordering::Relaxed);
            Box::pin(ready(Ok(())))
        }
    }

    let aborted = Arc::new(AtomicBool::new(false));
    let sink = GatedSink {
        aborted: Arc::clone(&aborted),
        ..Default::default()
    };
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 100);
    let options = WriteOptions::new().with_max_row_group_rows(Some(50));
    let mut w = AsyncParquetWriter::try_new_with(sink, Arc::clone(&schema), options).unwrap();

    // Poll once until Pending, then drop the future (simulating `select!` cancellation).
    {
        let mut fut = std::pin::pin!(w.write(&batch));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    }

    // Subsequent write or finish must fail rather than committing corrupt offsets.
    assert!(block_ready(w.write(&batch)).is_err());
    // Explicit abort still cleans up.
    block_ready(w.abort()).unwrap();
    assert!(aborted.load(Ordering::Relaxed));
}

#[test]
fn invalid_options_rejected_before_writing_bytes() {
    let schema = sample_schema();
    let bad = WriteOptions::new().with_max_row_group_rows(Some(0));
    let mut out = Vec::new();
    let err = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), bad.clone()).unwrap_err();
    assert!(matches!(
        err.kind(),
        par1_format::errors::ParquetErrorKind::InvalidInput(_)
    ));
    assert!(out.is_empty());

    let mut async_out = Vec::new();
    let err = AsyncParquetWriter::try_new_with(&mut async_out, schema, bad).unwrap_err();
    assert!(matches!(
        err.kind(),
        par1_format::errors::ParquetErrorKind::InvalidInput(_)
    ));
    assert!(async_out.is_empty());
}

#[test]
fn short_row_groups_and_footer_release_unused_gather_capacity() {
    let schema = sample_schema();
    let mut writer =
        AsyncParquetWriter::try_new(RecordingSink::default(), Arc::clone(&schema)).unwrap();
    block_ready(writer.write(&sample_batch(&schema, 0, 1))).unwrap();
    let (_, sink) = block_ready(writer.finish_into_inner()).unwrap();
    assert!(sink.writes.len() >= 2);
    for bytes in sink.writes {
        // Converting uniquely owned Bytes back into a Vec recovers its allocation.
        let buf = Vec::<u8>::from(bytes);
        assert!(buf.capacity() <= 2 * buf.len());
    }
}

#[test]
fn async_writer_futures_are_send() {
    fn assert_send<F: Future + Send>(_: &F) {}

    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 4);
    let sink: Box<dyn AsyncWriteSink> = Box::new(Vec::new());
    let mut w = AsyncParquetWriter::try_new(sink, schema).unwrap();
    {
        let f = w.write(&batch);
        assert_send(&f);
    }
    {
        let f = w.flush_row_group();
        assert_send(&f);
    }
    {
        let f = w.flush();
        assert_send(&f);
    }
    let f = w.finish_into_inner();
    assert_send(&f);
}

#[test]
fn decide_split_caps_take_when_average_row_size_is_zero() {
    use super::{EncoderState, SplitDecision};

    let make_state = |buffered_rows, max_row_group_bytes| EncoderState {
        schema: sample_schema(),
        options: WriteOptions::new(),
        encoders: None,
        buffered_rows,
        max_row_group_rows: None,
        max_row_group_bytes: Some(max_row_group_bytes),
        geospatial: None,
    };

    assert!(matches!(
        make_state(4, 100).decide_split(10_000),
        SplitDecision::Take(4)
    ));
    assert!(matches!(
        make_state(50, 10).decide_split(10_000),
        SplitDecision::Take(10)
    ));
    assert!(matches!(
        make_state(50, 1).decide_split(10_000),
        SplitDecision::Take(1)
    ));
    assert!(matches!(
        make_state(4, 100).decide_split(2),
        SplitDecision::Take(2)
    ));
    assert!(matches!(
        make_state(4, 0).decide_split(10),
        SplitDecision::FlushFirst
    ));
}

#[test]
fn returned_file_metadata_matches_decoded_footer_and_page_indexes() {
    use par1_format::metadata::{MetadataOptions, decode_footer, decode_page_indexes};

    let schema = sample_schema();
    let b1 = sample_batch(&schema, 0, 90);
    let b2 = sample_batch(&schema, 90, 90);

    let configs = [
        // Both column and offset indexes on all columns.
        WriteOptions::new()
            .with_max_row_group_rows(Some(60))
            .with_data_page_rows(30)
            .with_statistics(crate::StatisticsLevel::Page)
            .with_offset_index(true),
        // Offset index only (chunk-level statistics disables column index).
        WriteOptions::new()
            .with_max_row_group_rows(Some(60))
            .with_data_page_rows(30)
            .with_statistics(crate::StatisticsLevel::Chunk)
            .with_offset_index(true),
        // Partial leaf indexes: column 0 page stats, column 1 chunk stats.
        WriteOptions::new()
            .with_max_row_group_rows(Some(60))
            .with_data_page_rows(30)
            .with_statistics(crate::StatisticsLevel::Chunk)
            .with_column(
                "id",
                ColumnOptions::new().with_statistics(crate::StatisticsLevel::Page),
            )
            .with_offset_index(true),
        // Neither column nor offset index.
        WriteOptions::new()
            .with_max_row_group_rows(Some(60))
            .with_data_page_rows(30)
            .with_statistics(crate::StatisticsLevel::None)
            .with_offset_index(false),
    ];

    for (idx, options) in configs.into_iter().enumerate() {
        let mut sync_w =
            ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options.clone()).unwrap();
        sync_w.write(&b1).unwrap();
        sync_w.write(&b2).unwrap();
        let (sync_meta, sync_bytes) = sync_w.finish_into_inner().unwrap();

        let mut async_w =
            AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options).unwrap();
        block_ready(async_w.write(&b1)).unwrap();
        block_ready(async_w.write(&b2)).unwrap();
        let (async_meta, async_bytes) = block_ready(async_w.finish_into_inner()).unwrap();

        assert_eq!(sync_bytes, async_bytes, "config {idx}: bytes");
        let decoded_footer = decode_footer(&sync_bytes, &MetadataOptions::new()).unwrap();
        let decoded_indexes = decode_page_indexes(&decoded_footer, &sync_bytes, 0).unwrap();

        for (label, meta) in [("sync", &sync_meta), ("async", &async_meta)] {
            assert_eq!(
                meta.footer().properties(),
                decoded_footer.properties(),
                "config {idx} ({label}): properties"
            );
            assert_eq!(
                meta.footer().schema(),
                decoded_footer.schema(),
                "config {idx} ({label}): schema"
            );
            assert_eq!(
                meta.footer().row_groups(),
                decoded_footer.row_groups(),
                "config {idx} ({label}): row_groups"
            );
            assert_eq!(
                meta.page_indexes(),
                &decoded_indexes,
                "config {idx} ({label}): page_indexes"
            );
        }
    }
}

#[test]
fn uuid_never_truncates_statistics_or_column_index() {
    use par1_format::metadata::{MetadataOptions, decode_footer, decode_page_indexes};
    use par1_format::page_header::{PageHeaderOptions, decode_page_header};
    use par1_format::types::LogicalType;
    use par1_ir::buffer::RawBuf;

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("u", IrType::Uuid, false),
        IrField::new("f80", IrType::FixedSizeBinary(80), false),
    ]));
    let u0 = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0x01,
    ];
    let u1 = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xfe,
    ];
    let mut u_bytes = Vec::with_capacity(32);
    u_bytes.extend_from_slice(&u0);
    u_bytes.extend_from_slice(&u1);

    let mut f0 = [0x10u8; 80];
    f0[79] = 0x01;
    let mut f1 = [0x10u8; 80];
    f1[79] = 0xFE;
    let mut f_bytes = Vec::with_capacity(160);
    f_bytes.extend_from_slice(&f0);
    f_bytes.extend_from_slice(&f1);

    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_fixed(&IrType::Uuid, RawBuf::from_vec(u_bytes), 0, 2, None).unwrap(),
            IrColumn::from_fixed(
                &IrType::FixedSizeBinary(80),
                RawBuf::from_vec(f_bytes),
                0,
                2,
                None,
            )
            .unwrap(),
        ],
        2,
    )
    .unwrap();

    let opts = WriteOptions::new()
        .with_dictionary(false)
        .with_statistics(crate::StatisticsLevel::Page)
        .with_page_header_statistics(true)
        .with_statistics_truncate_length(Some(8))
        .with_column_index_truncate_length(Some(8));

    let mut writer = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
    writer.write(&batch).unwrap();
    let (_, bytes) = writer.finish_into_inner().unwrap();

    let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
    let indexes = decode_page_indexes(&footer, &bytes, 0).unwrap();

    // UUID column (leaf 0): LogicalType::Uuid keeps exact 16-byte bounds in
    // row-group Statistics, ColumnIndex, and page-header Statistics.
    assert_eq!(
        footer.schema().column(0).logical_type(),
        Some(&LogicalType::Uuid)
    );
    let u_chunk = footer.row_group(0).column(0);
    let u_stats = u_chunk.statistics().expect("uuid statistics");
    assert_eq!(u_stats.min_bytes(), Some(u0.as_slice()));
    assert_eq!(u_stats.max_bytes(), Some(u1.as_slice()));
    assert_eq!(u_stats.raw_min_is_exact(), Some(true));
    assert_eq!(u_stats.raw_max_is_exact(), Some(true));

    let u_ci = indexes.column_index(0, 0).expect("uuid column index");
    assert_eq!(u_ci.min_value(0), Some(u0.as_slice()));
    assert_eq!(u_ci.max_value(0), Some(u1.as_slice()));

    let data_off = usize::try_from(u_chunk.data_page_offset()).unwrap();
    let (hdr, _) = decode_page_header(
        &bytes[data_off..],
        &PageHeaderOptions::new().with_statistics(true),
    )
    .unwrap();
    let page_stats = hdr.statistics().expect("uuid page header stats");
    assert_eq!(page_stats.min_value(), Some(u0.as_slice()));
    assert_eq!(page_stats.max_value(), Some(u1.as_slice()));

    // Plain FixedSizeBinary(80) (leaf 1): truncated to 8 bytes with inexact flags.
    let f_stats = footer
        .row_group(0)
        .column(1)
        .statistics()
        .expect("f80 statistics");
    assert_eq!(f_stats.min_bytes().map(<[u8]>::len), Some(8));
    assert_eq!(f_stats.max_bytes().map(<[u8]>::len), Some(8));
    assert_eq!(f_stats.raw_min_is_exact(), Some(false));
    assert_eq!(f_stats.raw_max_is_exact(), Some(false));
    let f_ci = indexes.column_index(0, 1).expect("f80 column index");
    assert_eq!(f_ci.min_value(0).map(<[u8]>::len), Some(8));
    assert_eq!(f_ci.max_value(0).map(<[u8]>::len), Some(8));
}

#[test]
fn zero_column_batches_preserve_num_rows_in_sync_and_async_writers() {
    use par1_format::metadata::{MetadataOptions, decode_footer};

    let schema = Arc::new(IrSchema::new(vec![]));
    let empty_batch = |rows: usize| IrBatch::try_new(Arc::clone(&schema), vec![], rows).unwrap();

    let run_both = |batches: &[usize], opts: WriteOptions, expected_rgs: &[i64]| {
        let mut sync_w =
            ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts.clone()).unwrap();
        let mut async_w =
            AsyncParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();

        for &rows in batches {
            let b = empty_batch(rows);
            sync_w.write(&b).unwrap();
            block_ready(async_w.write(&b)).unwrap();
        }

        let (sync_meta, sync_bytes) = sync_w.finish_into_inner().unwrap();
        let (async_meta, async_bytes) = block_ready(async_w.finish_into_inner()).unwrap();

        assert_eq!(sync_bytes, async_bytes);
        let expected_total: i64 = expected_rgs.iter().sum();
        assert_eq!(sync_meta.num_rows(), expected_total);
        assert_eq!(async_meta.num_rows(), expected_total);

        let footer = decode_footer(&sync_bytes, &MetadataOptions::new()).unwrap();
        assert_eq!(footer.properties().num_rows(), expected_total);
        let rg_rows: Vec<i64> = footer.row_groups().iter().map(|rg| rg.num_rows()).collect();
        assert_eq!(rg_rows, expected_rgs);
    };

    // Single 10-row batch (buffered path).
    run_both(&[10], WriteOptions::default(), &[10]);

    // Multi-batch with max_row_group_rows (exercises both streamed and buffered paths).
    run_both(
        &[6, 4],
        WriteOptions::new().with_max_row_group_rows(Some(4)),
        &[4, 4, 2],
    );

    // Exact single-batch streaming path.
    run_both(
        &[10],
        WriteOptions::new().with_max_row_group_rows(Some(10)),
        &[10],
    );

    // Byte-budget splitting with 0-byte rows.
    run_both(
        &[10],
        WriteOptions::new().with_max_row_group_bytes(Some(1024)),
        &[10],
    );

    // Zero-row batch emits no row groups.
    run_both(&[0], WriteOptions::default(), &[]);

    // Explicit flush_row_group() mid-stream and empty flushes (sync and async).
    let mut sync_w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    let mut async_w = AsyncParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();

    sync_w.flush_row_group().unwrap();
    block_ready(async_w.flush_row_group()).unwrap();
    assert!(sync_w.row_groups().is_empty());

    sync_w.write_leaves(3, &[]).unwrap();
    block_ready(async_w.write_leaves(3, &[])).unwrap();
    assert_eq!(sync_w.metrics().buffered_rows, 3);
    assert_eq!(sync_w.metrics().rows_written, 0);

    sync_w.flush_row_group().unwrap();
    block_ready(async_w.flush_row_group()).unwrap();
    assert_eq!(sync_w.metrics().buffered_rows, 0);
    assert_eq!(sync_w.metrics().rows_written, 3);
    assert_eq!(async_w.metrics().rows_written, 3);

    // Second empty flush does not create a 0-row group.
    sync_w.flush_row_group().unwrap();
    block_ready(async_w.flush_row_group()).unwrap();
    assert_eq!(sync_w.row_groups().len(), 1);

    sync_w.write(&empty_batch(0)).unwrap();
    block_ready(async_w.write(&empty_batch(0))).unwrap();
    sync_w.write(&empty_batch(7)).unwrap();
    block_ready(async_w.write(&empty_batch(7))).unwrap();

    let (sync_meta, sync_bytes) = sync_w.finish_into_inner().unwrap();
    let (async_meta, async_bytes) = block_ready(async_w.finish_into_inner()).unwrap();
    assert_eq!(sync_bytes, async_bytes);
    assert_eq!(sync_meta.num_rows(), 10);
    assert_eq!(async_meta.num_rows(), 10);
    let rg_rows: Vec<i64> = sync_meta
        .row_groups()
        .iter()
        .map(|rg| rg.num_rows())
        .collect();
    assert_eq!(rg_rows, vec![3, 7]);
}
