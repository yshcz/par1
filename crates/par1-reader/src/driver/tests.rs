use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::ops::Range;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_arrow::writer::{ParquetWriter as ArrowWriter, StatisticsLevel, WriteOptions};

use super::{AsyncParquetReader, ParquetReader};
use crate::file::{ParquetFile, ParquetFooter};
use crate::filter::{ColumnSelector, ScalarValue, ScanFilter, ValuePredicate};
use crate::io::{AsyncReadAt, IoFuture, IoHints, ReadAt};
use crate::scan::ScanOptions;
use crate::settings::{
    Columns, FooterMode, FooterOptions, OpenOptions, PageIndexPolicy, Rows, SchemaOptions,
};

fn make_two_rg_parquet() -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let options = WriteOptions::new()
        .with_max_row_group_rows(Some(10))
        .with_statistics(StatisticsLevel::Page);
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new_with(&mut buf, Arc::clone(&schema), options).unwrap();
    for start in [0i64, 100] {
        let ids: Int64Array = (start..start + 10).collect();
        let names: StringArray = (start..start + 10)
            .map(|i| (i % 3 != 0).then(|| format!("row-{i}")))
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(names)])
            .unwrap();
        writer.write(&batch).unwrap();
    }
    writer.finish().unwrap();
    Bytes::from(buf)
}

#[derive(Default)]
struct Counters {
    size_calls: AtomicUsize,
    suffix_calls: AtomicUsize,
    read_calls: AtomicUsize,
    suffix_lens: Mutex<Vec<u64>>,
    ranges: Mutex<Vec<Range<u64>>>,
}

#[derive(Clone)]
struct RecordingAsyncSource {
    data: Bytes,
    hints: IoHints,
    allow_suffix: bool,
    fail_reads: bool,
    counters: Arc<Counters>,
}

impl RecordingAsyncSource {
    fn new(data: Bytes, allow_suffix: bool) -> Self {
        Self {
            data,
            hints: IoHints::REMOTE,
            allow_suffix,
            fail_reads: false,
            counters: Arc::new(Counters::default()),
        }
    }

    fn with_hints(mut self, hints: IoHints) -> Self {
        self.hints = hints;
        self
    }

    fn with_fail_reads(mut self, fail_reads: bool) -> Self {
        self.fail_reads = fail_reads;
        self
    }
}

impl AsyncReadAt for RecordingAsyncSource {
    fn size(&self) -> IoFuture<u64> {
        self.counters.size_calls.fetch_add(1, Ordering::Relaxed);
        let len = self.data.len() as u64;
        Box::pin(std::future::ready(Ok(len)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        self.counters.read_calls.fetch_add(1, Ordering::Relaxed);
        self.counters.ranges.lock().unwrap().push(range.clone());
        if self.fail_reads {
            return Box::pin(std::future::ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "injected read error",
            ))));
        }
        let res = ReadAt::read_at(&self.data, range);
        Box::pin(std::future::ready(res))
    }

    fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
        if !self.allow_suffix {
            return None;
        }
        self.counters.suffix_calls.fetch_add(1, Ordering::Relaxed);
        self.counters.suffix_lens.lock().unwrap().push(len);
        let size = self.data.len() as u64;
        let start = size.saturating_sub(len);
        let res = ReadAt::read_at(&self.data, start..size).map(|tail| (size, tail));
        Some(Box::pin(std::future::ready(res)))
    }

    fn hints(&self) -> IoHints {
        self.hints
    }
}

/// Polls an immediately-completing future (no timer/executor needed).
fn block_ready<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("future unexpectedly returned Pending"),
    }
}

/// Future resolved manually by a test to drive pending/cancellation paths.
struct GateSlot {
    result: Option<io::Result<Bytes>>,
    waker: Option<Waker>,
}

struct GateFuture(Arc<Mutex<GateSlot>>);

impl Future for GateFuture {
    type Output = io::Result<Bytes>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut slot = self.0.lock().unwrap();
        if let Some(res) = slot.result.take() {
            return Poll::Ready(res);
        }
        slot.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

type PendingRead = (Range<u64>, Arc<Mutex<GateSlot>>);

#[derive(Clone)]
struct GatedAsyncSource {
    data: Bytes,
    pending: Arc<Mutex<VecDeque<PendingRead>>>,
    launched: Arc<AtomicUsize>,
}

impl GatedAsyncSource {
    fn new(data: Bytes) -> Self {
        Self {
            data,
            pending: Arc::new(Mutex::new(VecDeque::new())),
            launched: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn release_one(&self) -> bool {
        let Some((range, slot)) = self.pending.lock().unwrap().pop_front() else {
            return false;
        };
        let bytes = ReadAt::read_at(&self.data, range);
        let waker = {
            let mut guard = slot.lock().unwrap();
            guard.result = Some(bytes);
            guard.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
        true
    }
}

impl AsyncReadAt for GatedAsyncSource {
    fn size(&self) -> IoFuture<u64> {
        Box::pin(std::future::ready(Ok(self.data.len() as u64)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        self.launched.fetch_add(1, Ordering::Relaxed);
        let slot = Arc::new(Mutex::new(GateSlot {
            result: None,
            waker: None,
        }));
        self.pending
            .lock()
            .unwrap()
            .push_back((range, Arc::clone(&slot)));
        Box::pin(GateFuture(slot))
    }

    fn hints(&self) -> IoHints {
        IoHints::REMOTE.with_coalesce_gap(0).with_concurrency(4)
    }
}

fn collect_ids(batch: &par1_ir::IrBatch) -> Vec<i64> {
    let col = batch.column(0).unwrap();
    col.as_scalar_slice::<i64>()
        .expect("expected INT64 column 0")
        .to_vec()
}

#[test]
fn async_open_metadata_uses_suffix_size_and_file_size_paths() {
    let data = make_two_rg_parquet();
    let file_size = data.len() as u64;

    // 1. Suffix supported, file_size unknown: single suffix request, 0 size/read_at.
    let src_suffix = RecordingAsyncSource::new(data.clone(), true);
    let meta = block_ready(ParquetFile::open_async(
        &src_suffix,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    ))
    .unwrap();
    assert_eq!(meta.file_size(), file_size);
    assert!(meta.page_index().is_some());
    assert_eq!(src_suffix.counters.suffix_calls.load(Ordering::Relaxed), 1);
    assert_eq!(src_suffix.counters.size_calls.load(Ordering::Relaxed), 0);
    assert_eq!(src_suffix.counters.read_calls.load(Ordering::Relaxed), 0);

    // 2. Suffix supported with tiny footer_size_hint (< 8): clamps suffix read to 8
    //    and fetches remaining footer + page index through AsyncDispatcher.
    let src_tiny = RecordingAsyncSource::new(data.clone(), true);
    let meta_tiny = block_ready(ParquetFile::open_async(
        &src_tiny,
        OpenOptions::new()
            .with_footer_size_hint(4)
            .with_page_index(PageIndexPolicy::Required),
    ))
    .unwrap();
    assert_eq!(meta_tiny.file_size(), file_size);
    assert!(meta_tiny.page_index().is_some());
    assert_eq!(
        src_tiny.counters.suffix_lens.lock().unwrap().as_slice(),
        &[8]
    );
    assert_eq!(src_tiny.counters.size_calls.load(Ordering::Relaxed), 0);
    assert!(src_tiny.counters.read_calls.load(Ordering::Relaxed) >= 1);

    // 3. Suffix unsupported, file_size unknown: falls back to size() + read_at().
    let src_no_suffix = RecordingAsyncSource::new(data.clone(), false);
    let meta_no_suffix = block_ready(ParquetFile::open_async(
        &src_no_suffix,
        OpenOptions::default(),
    ))
    .unwrap();
    assert_eq!(meta_no_suffix.file_size(), file_size);
    assert_eq!(
        src_no_suffix.counters.suffix_calls.load(Ordering::Relaxed),
        0
    );
    assert_eq!(src_no_suffix.counters.size_calls.load(Ordering::Relaxed), 1);
    assert_eq!(src_no_suffix.counters.read_calls.load(Ordering::Relaxed), 1);

    // 4. Known file_size skips both read_suffix() and size().
    let src_known = RecordingAsyncSource::new(data.clone(), true);
    let meta_known = block_ready(ParquetFile::open_async(
        &src_known,
        OpenOptions::new().with_file_size(file_size),
    ))
    .unwrap();
    assert_eq!(meta_known.file_size(), file_size);
    assert_eq!(src_known.counters.suffix_calls.load(Ordering::Relaxed), 0);
    assert_eq!(src_known.counters.size_calls.load(Ordering::Relaxed), 0);
    assert_eq!(src_known.counters.read_calls.load(Ordering::Relaxed), 1);

    // 5. Trait object references (`&dyn ReadAt` / `&dyn AsyncReadAt`).
    let sync_dyn: &dyn ReadAt = &data;
    let sync_meta = ParquetFile::open(sync_dyn, OpenOptions::default()).unwrap();
    let async_dyn: &dyn AsyncReadAt = &src_suffix;
    let async_meta =
        block_ready(ParquetFile::open_async(async_dyn, OpenOptions::default())).unwrap();
    assert_eq!(sync_meta.file_size(), async_meta.file_size());
    assert_eq!(sync_meta.schema(), async_meta.schema());

    // 6. `ParquetFooter::open_async` across suffix, tiny-hint, no-suffix, known size,
    //    and trait objects, followed by zero-I/O `ParquetFile::from_footer`.
    let f_src_suffix = RecordingAsyncSource::new(data.clone(), true);
    let f_suffix = block_ready(ParquetFooter::open_async(
        &f_src_suffix,
        FooterOptions::new().with_footer_mode(FooterMode::Lazy),
    ))
    .unwrap();
    assert_eq!(f_suffix.file_size(), file_size);
    assert!(f_suffix.is_lazy());
    assert_eq!(f_suffix.decoded_chunk_count(), Some(0));
    assert_eq!(
        f_src_suffix.counters.suffix_calls.load(Ordering::Relaxed),
        1
    );
    assert_eq!(f_src_suffix.counters.size_calls.load(Ordering::Relaxed), 0);
    assert_eq!(f_src_suffix.counters.read_calls.load(Ordering::Relaxed), 0);

    let f_src_no_suffix = RecordingAsyncSource::new(data.clone(), false);
    let f_no_suffix = block_ready(ParquetFooter::open_async(
        &f_src_no_suffix,
        FooterOptions::new().with_footer_size_hint(4),
    ))
    .unwrap();
    assert_eq!(f_no_suffix.file_size(), file_size);
    assert!(!f_no_suffix.is_lazy());
    assert_eq!(
        f_src_no_suffix
            .counters
            .suffix_calls
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        f_src_no_suffix.counters.size_calls.load(Ordering::Relaxed),
        1
    );
    assert!(f_src_no_suffix.counters.read_calls.load(Ordering::Relaxed) >= 1);

    let f_dyn_sync = ParquetFooter::open(sync_dyn, FooterOptions::default()).unwrap();
    let f_dyn_async = block_ready(ParquetFooter::open_async(
        async_dyn,
        FooterOptions::default(),
    ))
    .unwrap();
    assert_eq!(f_dyn_sync.file_size(), f_dyn_async.file_size());
    assert_eq!(f_dyn_sync.num_rows(), f_dyn_async.num_rows());

    let f_src_known = RecordingAsyncSource::new(data, true);
    let f_known = block_ready(ParquetFooter::open_async(
        &f_src_known,
        FooterOptions::new().with_file_size(file_size),
    ))
    .unwrap();
    assert_eq!(f_src_known.counters.suffix_calls.load(Ordering::Relaxed), 0);
    assert_eq!(f_src_known.counters.size_calls.load(Ordering::Relaxed), 0);
    assert_eq!(f_src_known.counters.read_calls.load(Ordering::Relaxed), 1);
    let promoted = ParquetFile::from_footer(f_known, SchemaOptions::default()).unwrap();
    assert_eq!(promoted.schema(), sync_meta.schema());
    assert_eq!(promoted.num_rows(), sync_meta.num_rows());
}

#[test]
fn async_reader_matches_sync_across_open_open_with_and_from_metadata() {
    let data = make_two_rg_parquet();

    // open()
    let sync_all: Vec<i64> = ParquetReader::open(data.clone())
        .unwrap()
        .flat_map(|b| collect_ids(&b.unwrap()))
        .collect();
    let mut async_reader = block_ready(AsyncParquetReader::open(RecordingAsyncSource::new(
        data.clone(),
        true,
    )))
    .unwrap();
    let mut async_all = Vec::new();
    while let Some(batch) = block_ready(async_reader.next_batch()).unwrap() {
        async_all.extend(collect_ids(&batch));
    }
    assert_eq!(async_all, sync_all);
    assert_eq!(async_all.len(), 20);
    assert!(block_ready(async_reader.next_batch()).unwrap().is_none());

    // open_with() respects custom io_hints during footer open as well.
    let custom_hints = IoHints::REMOTE.with_footer_prefetch(32);
    let opts = ScanOptions::new()
        .with_columns(Columns::names(["id"]))
        .with_filter(ScanFilter::expr(crate::filter::ColumnPredicate::new(
            ColumnSelector::Name("id".into()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int64(103), true)),
                upper: Some((ScalarValue::Int64(107), false)),
            },
        )))
        .with_batch_size(2)
        .with_io_hints(custom_hints);
    let src = RecordingAsyncSource::new(data.clone(), true);
    let mut filtered =
        block_ready(AsyncParquetReader::open_with(src.clone(), opts.clone())).unwrap();
    assert_eq!(src.counters.suffix_lens.lock().unwrap().as_slice(), &[32]);
    let mut got = Vec::new();
    while let Some(batch) = block_ready(filtered.next_batch()).unwrap() {
        assert_eq!(batch.num_columns(), 1);
        got.extend(collect_ids(&batch));
    }
    assert_eq!(got, vec![103, 104, 105, 106]);

    // Sync open_with() matches identically.
    let sync_got: Vec<i64> = ParquetReader::open_with(data.clone(), opts)
        .unwrap()
        .flat_map(|b| collect_ids(&b.unwrap()))
        .collect();
    assert_eq!(sync_got, got);

    // Cached ParquetFile reused across row groups without extra metadata I/O.
    let shared = Arc::new(RecordingAsyncSource::new(data, true));
    let meta = block_ready(ParquetFile::open_async(
        &shared,
        OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true)),
    ))
    .unwrap();
    let suffix_after_open = shared.counters.suffix_calls.load(Ordering::Relaxed);
    let mut r1 = meta
        .scan(ScanOptions::new().with_rows(Rows::row_group(1)))
        .unwrap()
        .into_async_reader(Arc::clone(&shared));
    let mut rg1_ids = Vec::new();
    while let Some(batch) = block_ready(r1.next_batch()).unwrap() {
        rg1_ids.extend(collect_ids(&batch));
    }
    assert_eq!(rg1_ids, (100..110).collect::<Vec<_>>());
    assert_eq!(
        shared.counters.suffix_calls.load(Ordering::Relaxed),
        suffix_after_open
    );
    assert_eq!(r1.metrics().rows_emitted, 10);
    let _inner: Arc<RecordingAsyncSource> = r1.into_inner();
}

#[test]
fn async_reader_ends_after_required_error() {
    let data = make_two_rg_parquet();
    let ok_src = RecordingAsyncSource::new(data.clone(), true);
    let meta = block_ready(ParquetFile::open_async(&ok_src, OpenOptions::default())).unwrap();
    let bad_src = RecordingAsyncSource::new(data, true)
        .with_hints(IoHints::REMOTE.with_coalesce_gap(0))
        .with_fail_reads(true);
    let mut reader = meta
        .scan(ScanOptions::default())
        .unwrap()
        .into_async_reader(bad_src);
    let err = block_ready(reader.next_batch()).unwrap_err();
    assert!(matches!(
        err.kind(),
        par1_format::errors::ParquetErrorKind::Io(_)
    ));
    // Subsequent calls return Ok(None) cleanly.
    assert!(block_ready(reader.next_batch()).unwrap().is_none());
}

#[test]
fn async_reader_next_batch_is_cancellation_safe() {
    let data = make_two_rg_parquet();
    let meta = ParquetFile::open(&data, OpenOptions::default()).unwrap();
    let gated = GatedAsyncSource::new(data);
    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_rows(Rows::row_group(0)),
        )
        .unwrap()
        .into_async_reader(gated.clone());
    let mut cx = Context::from_waker(Waker::noop());

    // Poll once -> Pending, then drop the future mid-flight.
    {
        let mut fut = pin!(reader.next_batch());
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    }
    let launched_before_drop = gated.launched.load(Ordering::Relaxed);
    assert!(launched_before_drop >= 1);

    // Resolve all pending fetches and drive a fresh `next_batch()` future to
    // completion without re-issuing the already-launched read.
    let mut got = Vec::new();
    loop {
        while gated.release_one() {}
        let mut fut = pin!(reader.next_batch());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(Ok(Some(batch))) => got.extend(collect_ids(&batch)),
            Poll::Ready(Ok(None)) => break,
            Poll::Ready(Err(e)) => panic!("unexpected error: {e}"),
            Poll::Pending => assert!(gated.release_one(), "stalled with no pending fetches"),
        }
    }
    assert_eq!(got, (0..10).collect::<Vec<_>>());
    assert_eq!(gated.launched.load(Ordering::Relaxed), launched_before_drop);
}

#[test]
fn async_reader_futures_are_send() {
    fn assert_send<F: Future + Send>(_: &F) {}

    let data = make_two_rg_parquet();
    let src = RecordingAsyncSource::new(data, true);
    {
        let f_meta = ParquetFile::open_async(&src, OpenOptions::default());
        assert_send(&f_meta);
    }
    {
        let f_footer = ParquetFooter::open_async(&src, FooterOptions::default());
        assert_send(&f_footer);
    }
    let f_open = AsyncParquetReader::open(src.clone());
    assert_send(&f_open);
    let f_open_with = AsyncParquetReader::open_with(src, ScanOptions::default());
    assert_send(&f_open_with);
    let mut reader = block_ready(f_open).unwrap();
    let f_next = reader.next_batch();
    assert_send(&f_next);
}

#[test]
fn pull_driven_blocking_and_async_readers_match_batches_and_metrics() {
    use crate::scan::ScanPoll;

    let data = make_two_rg_parquet();
    let meta = ParquetFile::open(&data, OpenOptions::default()).unwrap();
    let opts = ScanOptions::new()
        .with_columns(Columns::names(["id", "name"]))
        .with_filter(ScanFilter::expr(crate::filter::ColumnPredicate::new(
            ColumnSelector::Name("id".into()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int64(4), true)),
                upper: Some((ScalarValue::Int64(106), false)),
            },
        )))
        .with_offset(1)
        .with_limit(9)
        .with_batch_size(3);

    // 1. Direct pull-driven `ParquetScan` via `poll_batch_into`.
    let mut direct = meta.scan(opts.clone()).unwrap();
    let mut direct_ids = Vec::new();
    let mut slot = None;
    let mut reqs = Vec::new();
    loop {
        match direct.poll_batch_into(&mut slot).unwrap() {
            ScanPoll::Ready(()) => {
                let batch = slot.as_ref().unwrap();
                direct_ids.extend(collect_ids(batch));
            }
            ScanPoll::NeedIo => {
                direct.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    let bytes = ReadAt::read_at(&data, req.range).unwrap();
                    direct.complete(req.id, bytes).unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    let direct_metrics = direct.metrics();

    // 2. Sync reader attached via `into_reader` + `next_batch_into`.
    let mut blocking = meta.scan(opts.clone()).unwrap().into_reader(data.clone());
    let mut blocking_ids = Vec::new();
    let mut b_slot = None;
    while blocking.next_batch_into(&mut b_slot).unwrap() {
        blocking_ids.extend(collect_ids(b_slot.as_ref().unwrap()));
    }
    let blocking_metrics = blocking.metrics();

    // 3. Async reader attached via `into_async_reader` + `next_batch_into`.
    let mut async_reader = meta
        .scan(opts)
        .unwrap()
        .into_async_reader(RecordingAsyncSource::new(data, true));
    let mut async_ids = Vec::new();
    let mut a_slot = None;
    while block_ready(async_reader.next_batch_into(&mut a_slot)).unwrap() {
        async_ids.extend(collect_ids(a_slot.as_ref().unwrap()));
    }
    let async_metrics = async_reader.metrics();

    let expected: Vec<i64> = (4..10).chain(100..106).skip(1).take(9).collect();
    assert_eq!(direct_ids, expected);
    assert_eq!(blocking_ids, expected);
    assert_eq!(async_ids, expected);
    assert_eq!(blocking_metrics.rows_emitted, direct_metrics.rows_emitted);
    assert_eq!(blocking_metrics.rows_decoded, direct_metrics.rows_decoded);
    assert_eq!(
        blocking_metrics.row_groups_read,
        direct_metrics.row_groups_read
    );
    assert_eq!(async_metrics.rows_emitted, direct_metrics.rows_emitted);
    assert_eq!(async_metrics.rows_decoded, direct_metrics.rows_decoded);
    assert_eq!(
        async_metrics.row_groups_read,
        direct_metrics.row_groups_read
    );
}

#[test]
fn driver_attach_guard_rejects_unanswered_drained_requests_and_allows_undrained() {
    use par1_format::errors::ParquetErrorKind;

    use crate::scan::ScanPoll;

    let data = make_two_rg_parquet();
    let meta = ParquetFile::open(&data, OpenOptions::default()).unwrap();
    let opts = ScanOptions::new().with_columns(Columns::names(["id"]));
    let expected: Vec<i64> = (0..10).chain(100..110).collect();

    // 1. Queued but undrained requests attach cleanly to both blocking & async drivers.
    let mut undrained_b = meta.scan(opts.clone()).unwrap();
    assert!(matches!(
        undrained_b.poll_batch().unwrap(),
        ScanPoll::NeedIo
    ));
    let blocking_ids: Vec<i64> = undrained_b
        .into_reader(data.clone())
        .flat_map(|b| collect_ids(&b.unwrap()))
        .collect();
    assert_eq!(blocking_ids, expected);

    let mut undrained_a = meta.scan(opts.clone()).unwrap();
    assert!(matches!(
        undrained_a.poll_batch().unwrap(),
        ScanPoll::NeedIo
    ));
    let mut async_r = undrained_a.into_async_reader(RecordingAsyncSource::new(data.clone(), true));
    let mut async_ids = Vec::new();
    while let Some(b) = block_ready(async_r.next_batch()).unwrap() {
        async_ids.extend(collect_ids(&b));
    }
    assert_eq!(async_ids, expected);

    // 2. Drained and unanswered requests fail cleanly on first poll (blocking Iterator + next_batch_into).
    let mut drained_b1 = meta.scan(opts.clone()).unwrap();
    assert!(matches!(drained_b1.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut leaked = Vec::new();
    drained_b1.drain_requests(&mut leaked);
    assert!(!leaked.is_empty());
    let mut attached_b1 = drained_b1.into_reader(data.clone());
    let err = attached_b1.next().expect("expected error").unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert!(attached_b1.next().is_none());

    let mut drained_b2 = meta.scan(opts.clone()).unwrap();
    assert!(matches!(drained_b2.poll_batch().unwrap(), ScanPoll::NeedIo));
    leaked.clear();
    drained_b2.drain_requests(&mut leaked);
    let mut attached_b2 = drained_b2.into_reader(data.clone());
    let mut slot = None;
    let err = attached_b2.next_batch_into(&mut slot).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert!(!attached_b2.next_batch_into(&mut slot).unwrap());
    assert!(slot.is_none());

    // 3. Drained and unanswered requests fail cleanly on first poll (async next_batch + next_batch_into).
    let mut drained_a1 = meta.scan(opts.clone()).unwrap();
    assert!(matches!(drained_a1.poll_batch().unwrap(), ScanPoll::NeedIo));
    leaked.clear();
    drained_a1.drain_requests(&mut leaked);
    let mut attached_a1 =
        drained_a1.into_async_reader(RecordingAsyncSource::new(data.clone(), true));
    let err = block_ready(attached_a1.next_batch()).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert!(block_ready(attached_a1.next_batch()).unwrap().is_none());

    let mut drained_a2 = meta.scan(opts).unwrap();
    assert!(matches!(drained_a2.poll_batch().unwrap(), ScanPoll::NeedIo));
    leaked.clear();
    drained_a2.drain_requests(&mut leaked);
    let mut attached_a2 = drained_a2.into_async_reader(RecordingAsyncSource::new(data, true));
    let mut a_slot = None;
    let err = block_ready(attached_a2.next_batch_into(&mut a_slot)).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert!(!block_ready(attached_a2.next_batch_into(&mut a_slot)).unwrap());
    assert!(a_slot.is_none());
}

#[test]
fn async_reader_next_batch_into_is_cancellation_safe() {
    let data = make_two_rg_parquet();
    let meta = ParquetFile::open(&data, OpenOptions::default()).unwrap();
    let gated = GatedAsyncSource::new(data);
    let mut reader = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_batch_size(4)
                .with_rows(Rows::row_group(0)),
        )
        .unwrap()
        .into_async_reader(gated.clone());
    let mut cx = Context::from_waker(Waker::noop());
    let mut slot = None;

    {
        let mut fut = pin!(reader.next_batch_into(&mut slot));
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    }
    let launched_before_drop = gated.launched.load(Ordering::Relaxed);
    assert!(launched_before_drop >= 1);

    let mut got = Vec::new();
    loop {
        while gated.release_one() {}
        let polled = {
            let mut fut = pin!(reader.next_batch_into(&mut slot));
            fut.as_mut().poll(&mut cx)
        };
        match polled {
            Poll::Ready(Ok(true)) => got.extend(collect_ids(slot.as_ref().unwrap())),
            Poll::Ready(Ok(false)) => break,
            Poll::Ready(Err(e)) => panic!("unexpected error: {e}"),
            Poll::Pending => assert!(gated.release_one(), "stalled with no pending fetches"),
        }
    }
    assert!(slot.is_none());
    assert_eq!(got, (0..10).collect::<Vec<_>>());
    assert_eq!(gated.launched.load(Ordering::Relaxed), launched_before_drop);
}

#[test]
fn pull_driven_out_of_order_completion_and_independent_worker_reader() {
    use crate::scan::ScanPoll;

    let data = make_two_rg_parquet();
    let meta = ParquetFile::open(&data, OpenOptions::default()).unwrap();
    let mut rg0_reader = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_group(0))
                .with_batch_size(4),
        )
        .unwrap();
    let mut rg1_reader = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_group(1))
                .with_batch_size(4),
        )
        .unwrap();
    // Both readers retain shared file metadata after the original ParquetFile is dropped.
    drop(meta);

    let data_worker = data.clone();
    let worker = std::thread::spawn(move || {
        let mut reqs = Vec::new();
        let mut ids = Vec::new();
        loop {
            match rg1_reader.poll_batch().unwrap() {
                ScanPoll::Ready(b) => ids.extend(collect_ids(&b)),
                ScanPoll::NeedIo => {
                    rg1_reader.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs).into_iter().rev() {
                        let slice = ReadAt::read_at(&data_worker, req.range).unwrap();
                        rg1_reader.complete(req.id, slice).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::Finished => break,
            }
        }
        ids
    });

    // Deliver all responses in reverse order on the main thread too.
    let mut reqs = Vec::new();
    let mut ids = Vec::new();
    loop {
        match rg0_reader.poll_batch().unwrap() {
            ScanPoll::Ready(b) => ids.extend(collect_ids(&b)),
            ScanPoll::NeedIo => {
                rg0_reader.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs).into_iter().rev() {
                    let slice = ReadAt::read_at(&data, req.range).unwrap();
                    rg0_reader.complete(req.id, slice).unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(ids, (0..10).collect::<Vec<_>>());
    assert_eq!(worker.join().unwrap(), (100..110).collect::<Vec<_>>());
}

#[test]
fn sync_dispatcher_recovers_when_budget_declines_all_prefetches() {
    use super::dispatch::SyncDispatcher;
    use crate::io::IoBudget;
    use crate::scan::ScanPoll;
    use crate::settings::{FetchPolicy, PruningOptions};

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
    let mut writer = ArrowWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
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
    let file = Bytes::from(out);

    let meta = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let read_options = ScanOptions::new()
        .with_fetch_policy(FetchPolicy::FilterFirst)
        .with_pruning(PruningOptions::DECODE_ONLY)
        .with_io_hints(IoHints::LOCAL)
        .with_batch_size(10)
        .with_window_bytes(10 * 1024)
        .with_prefetch_bytes(1024 * 1024)
        .with_columns(Columns::names(["id", "a", "b"]))
        .with_filter(ScanFilter::expr(crate::filter::ColumnPredicate::new(
            ColumnSelector::Name("id".into()),
            ValuePredicate::NotEq(ScalarValue::Int64(-1)),
        )));

    let mut decoder = meta.scan(read_options).unwrap();
    let mut dispatcher =
        SyncDispatcher::new(IoHints::LOCAL, IoBudget::new().with_max_buffered_bytes(0));
    let mut batches = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                dispatcher.progressed();
                batches.push(par1_arrow::convert::batch_to_arrow(b).unwrap());
            }
            ScanPoll::RowGroupSkipped { .. } => dispatcher.progressed(),
            ScanPoll::NeedIo => dispatcher.round(&file, &mut decoder).unwrap(),
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        batches,
        vec![
            expected[0].slice(0, 10),
            expected[0].slice(10, 10),
            expected[1].slice(0, 10),
            expected[1].slice(10, 10),
        ]
    );
    assert_eq!(decoder.memory_usage().in_flight_request_bytes, 0);
    assert_eq!(decoder.memory_usage().buffered_compressed_bytes, 0);
}

#[test]
fn open_and_footer_options_io_hints_override_source_hints() {
    use crate::file::ParquetFooter;
    use crate::metadata::MetadataLoader;
    use crate::settings::FooterOptions;

    #[derive(Clone)]
    struct RecordingSyncSource {
        data: Bytes,
        hints: IoHints,
        ranges: Arc<Mutex<Vec<Range<u64>>>>,
    }

    impl ReadAt for RecordingSyncSource {
        fn size(&self) -> io::Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
            self.ranges.lock().unwrap().push(range.clone());
            ReadAt::read_at(&self.data, range)
        }

        fn hints(&self) -> IoHints {
            self.hints
        }
    }

    let data = make_two_rg_parquet();
    let custom = IoHints::REMOTE.with_footer_prefetch(16).with_max_fetch(64);

    // Sync ParquetFile::open honors OpenOptions::with_io_hints over source.hints().
    let sync_src = RecordingSyncSource {
        data: data.clone(),
        hints: IoHints::LOCAL,
        ranges: Arc::new(Mutex::new(Vec::new())),
    };
    let file = ParquetFile::open(&sync_src, OpenOptions::new().with_io_hints(custom)).unwrap();
    assert_eq!(file.num_row_groups(), 2);
    let sync_lens: Vec<u64> = sync_src
        .ranges
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.end - r.start)
        .collect();
    assert_eq!(sync_lens.first().copied(), Some(16));
    assert!(sync_lens.iter().all(|&n| n <= 64), "{sync_lens:?}");

    // Sync ParquetFooter::open honors FooterOptions::with_io_hints identically.
    let sync_footer_src = RecordingSyncSource {
        data: data.clone(),
        hints: IoHints::LOCAL,
        ranges: Arc::new(Mutex::new(Vec::new())),
    };
    let footer =
        ParquetFooter::open(&sync_footer_src, FooterOptions::new().with_io_hints(custom)).unwrap();
    assert_eq!(footer.num_row_groups(), 2);
    let footer_lens: Vec<u64> = sync_footer_src
        .ranges
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.end - r.start)
        .collect();
    assert_eq!(footer_lens, sync_lens);

    // Async ParquetFile::open_async and ParquetFooter::open_async honor with_io_hints.
    let async_src = RecordingAsyncSource::new(data.clone(), false).with_hints(IoHints::LOCAL);
    let async_file = block_ready(ParquetFile::open_async(
        &async_src,
        OpenOptions::new().with_io_hints(custom),
    ))
    .unwrap();
    assert_eq!(async_file.num_row_groups(), 2);
    let async_lens: Vec<u64> = async_src
        .counters
        .ranges
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.end - r.start)
        .collect();
    assert_eq!(async_lens, sync_lens);

    let async_footer_src =
        RecordingAsyncSource::new(data.clone(), false).with_hints(IoHints::LOCAL);
    let async_footer = block_ready(ParquetFooter::open_async(
        &async_footer_src,
        FooterOptions::new().with_io_hints(custom),
    ))
    .unwrap();
    assert_eq!(async_footer.num_row_groups(), 2);
    let async_footer_lens: Vec<u64> = async_footer_src
        .counters
        .ranges
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.end - r.start)
        .collect();
    assert_eq!(async_footer_lens, sync_lens);

    // MetadataLoader uses io_hints.footer_prefetch() when footer_size_hint is unset.
    let mut loader =
        MetadataLoader::new(data.len() as u64, OpenOptions::new().with_io_hints(custom));
    let mut reqs = Vec::new();
    loader.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].range.end - reqs[0].range.start, 16);
}

#[test]
fn async_reader_declined_tail_prefetches_with_in_flight_coalesced_fetches() {
    use arrow_array::{FixedSizeBinaryArray, Int32Array};
    use par1_ir::IrData;

    use crate::filter::col;
    use crate::settings::FetchPolicy;

    // 16 pages x 256 rows = 4,096 rows:
    // - `k`: 1 on row 0 of pages 0, 2..16; page 1 has 2 on row 0 so ColumnIndex
    //   min/max 0..2 keeps the filter window contiguous while k == 1 matches 15 rows.
    // - `a`: ~2 KiB/page; pages 1..16 create a ~31 KiB gap between a[0] and big[0].
    // - `big`: FixedSizeBinary(1024) (~256 KiB/page); a[0] and big[0] coalesce under
    //   IoHints::REMOTE into a ~295 KiB read exceeding prefetch_bytes (285 KiB).
    // - `c`: ~2 KiB/page placed after `big` so tail prefetches fall outside a[0]..big[0].
    let n_pages = 16usize;
    let rows_per_page = 256usize;
    let n_rows = n_pages * rows_per_page;
    let mut k = Vec::with_capacity(n_rows);
    let mut a = Vec::with_capacity(n_rows);
    let mut big_vals: Vec<[u8; 1024]> = Vec::with_capacity(n_rows);
    let mut c = Vec::with_capacity(n_rows);
    for p in 0..n_pages {
        for r in 0..rows_per_page {
            let row_idx = p * rows_per_page + r;
            k.push(if p == 1 {
                if r == 0 { 2i32 } else { 0i32 }
            } else {
                i32::from(r == 0)
            });
            a.push(row_idx as i64);
            let mut buf = [0u8; 1024];
            buf[0..8].copy_from_slice(&(row_idx as u64).to_le_bytes());
            big_vals.push(buf);
            c.push((row_idx as i64) * 3);
        }
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("a", DataType::Int64, false),
        Field::new("big", DataType::FixedSizeBinary(1024), false),
        Field::new("c", DataType::Int64, false),
    ]));
    let big_arr = FixedSizeBinaryArray::try_from_iter(big_vals.iter().map(|b| &b[..])).unwrap();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(k)),
            Arc::new(Int64Array::from(a)),
            Arc::new(big_arr),
            Arc::new(Int64Array::from(c)),
        ],
    )
    .unwrap();
    let write_opts = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(rows_per_page)
        .with_offset_index(true);
    let mut raw = Vec::new();
    let mut writer = ArrowWriter::try_new_with(&mut raw, schema, write_opts).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let data = Bytes::from(raw);

    let extract_rows = |batches: &[par1_ir::IrBatch]| -> Vec<(i64, u64, i64)> {
        let mut out = Vec::new();
        for b in batches {
            let a_vals = b.column(0).unwrap().as_scalar_slice::<i64>().unwrap();
            let c_vals = b.column(2).unwrap().as_scalar_slice::<i64>().unwrap();
            let IrData::Fixed {
                width,
                values,
                offset,
                len,
                ..
            } = b.column(1).unwrap().data()
            else {
                panic!("expected FixedSizeBinary column");
            };
            let w = *width as usize;
            assert_eq!(w, 1024);
            assert_eq!(*len, a_vals.len());
            let bytes = values.as_bytes();
            for i in 0..*len {
                let start = (*offset + i) * w;
                let head = u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
                out.push((a_vals[i], head, c_vals[i]));
            }
        }
        out
    };

    struct RemoteSync(Bytes);
    impl ReadAt for RemoteSync {
        fn size(&self) -> io::Result<u64> {
            Ok(self.0.len() as u64)
        }
        fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
            ReadAt::read_at(&self.0, range)
        }
        fn hints(&self) -> IoHints {
            IoHints::REMOTE
        }
    }

    struct PendingPollsFuture<T> {
        remaining: usize,
        val: Option<T>,
    }
    impl<T: Unpin> Future for PendingPollsFuture<T> {
        type Output = T;
        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
            if self.remaining > 0 {
                self.remaining -= 1;
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(self.val.take().expect("polled after ready"))
            }
        }
    }

    #[derive(Clone)]
    struct DelayedRemoteAsync {
        data: Bytes,
        pending_polls: usize,
        max_fetch_len: Arc<AtomicUsize>,
    }
    impl AsyncReadAt for DelayedRemoteAsync {
        fn size(&self) -> IoFuture<u64> {
            let len = self.data.len() as u64;
            Box::pin(std::future::ready(Ok(len)))
        }
        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            let len = (range.end - range.start) as usize;
            self.max_fetch_len.fetch_max(len, Ordering::Relaxed);
            let res = ReadAt::read_at(&self.data, range);
            Box::pin(PendingPollsFuture {
                remaining: self.pending_polls,
                val: Some(res),
            })
        }
        fn hints(&self) -> IoHints {
            IoHints::REMOTE
        }
    }

    #[derive(Clone)]
    struct GatedRemoteAsync {
        data: Bytes,
        pending: Arc<Mutex<VecDeque<PendingRead>>>,
        max_fetch_len: Arc<AtomicUsize>,
    }
    impl GatedRemoteAsync {
        fn new(data: Bytes) -> Self {
            Self {
                data,
                pending: Arc::new(Mutex::new(VecDeque::new())),
                max_fetch_len: Arc::new(AtomicUsize::new(0)),
            }
        }
        fn release_back(&self) -> bool {
            let Some((range, slot)) = self.pending.lock().unwrap().pop_back() else {
                return false;
            };
            let bytes = ReadAt::read_at(&self.data, range);
            let waker = {
                let mut guard = slot.lock().unwrap();
                guard.result = Some(bytes);
                guard.waker.take()
            };
            if let Some(w) = waker {
                w.wake();
            }
            true
        }
    }
    impl AsyncReadAt for GatedRemoteAsync {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(std::future::ready(Ok(self.data.len() as u64)))
        }
        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            let len = (range.end - range.start) as usize;
            self.max_fetch_len.fetch_max(len, Ordering::Relaxed);
            let slot = Arc::new(Mutex::new(GateSlot {
                result: None,
                waker: None,
            }));
            self.pending
                .lock()
                .unwrap()
                .push_back((range, Arc::clone(&slot)));
            Box::pin(GateFuture(slot))
        }
        fn hints(&self) -> IoHints {
            IoHints::REMOTE
        }
    }

    fn poll_until_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        loop {
            if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
                return out;
            }
        }
    }

    let prefetch_budget: u64 = 285 * 1024;
    let expected: Vec<(i64, u64, i64)> = (0..n_pages)
        .filter(|&p| p != 1)
        .map(|p| {
            let r = (p * rows_per_page) as i64;
            (r, r as u64, r * 3)
        })
        .collect();
    assert_eq!(expected.len(), 15);

    for policy in [FetchPolicy::Adaptive, FetchPolicy::FilterFirst] {
        let options = ScanOptions::new()
            .with_columns(Columns::names(["a", "big", "c"]))
            .with_filter(col("k").eq(1i32))
            .with_fetch_policy(policy)
            .with_prefetch_bytes(prefetch_budget);

        // Baseline: sync ParquetReader under IoHints::REMOTE.
        let sync_src = RemoteSync(data.clone());
        let file = ParquetFile::open(&sync_src, OpenOptions::default()).unwrap();
        let sync_batches: Vec<_> = file
            .scan(options.clone())
            .unwrap()
            .into_reader(&sync_src)
            .map(Result::unwrap)
            .collect();
        assert_eq!(extract_rows(&sync_batches), expected, "{policy:?} sync");

        // 1) AsyncParquetReader::next_batch with PendingPolls(3).
        let src = DelayedRemoteAsync {
            data: data.clone(),
            pending_polls: 3,
            max_fetch_len: Arc::new(AtomicUsize::new(0)),
        };
        let async_batches = poll_until_ready(async {
            let mut reader = AsyncParquetReader::open_with(src.clone(), options.clone())
                .await
                .unwrap();
            let mut out = Vec::new();
            while let Some(b) = reader.next_batch().await.unwrap() {
                out.push(b);
            }
            out
        });
        assert!(
            src.max_fetch_len.load(Ordering::Relaxed) as u64 > prefetch_budget,
            "{policy:?} expected coalesced fetch > prefetch_budget"
        );
        assert_eq!(
            extract_rows(&async_batches),
            expected,
            "{policy:?} async next_batch PendingPolls(3)"
        );

        // 2) AsyncParquetReader::next_batch_into with PendingPolls(3).
        let src_into = DelayedRemoteAsync {
            data: data.clone(),
            pending_polls: 3,
            max_fetch_len: Arc::new(AtomicUsize::new(0)),
        };
        let async_into_batches = poll_until_ready(async {
            let mut reader = AsyncParquetReader::open_with(src_into.clone(), options.clone())
                .await
                .unwrap();
            let mut slot = None;
            let mut out = Vec::new();
            while reader.next_batch_into(&mut slot).await.unwrap() {
                out.push(slot.take().unwrap());
            }
            out
        });
        assert_eq!(
            extract_rows(&async_into_batches),
            expected,
            "{policy:?} async next_batch_into PendingPolls(3)"
        );

        // 3) Gated reverse-order completions (c[0] finishes before coalesced
        //    a[0]..big[0]) + mid-flight future cancellation across polls.
        let gated = GatedRemoteAsync::new(data.clone());
        let mut cx = Context::from_waker(Waker::noop());
        let mut reader = {
            let mut fut = pin!(AsyncParquetReader::open_with(
                gated.clone(),
                options.clone()
            ));
            loop {
                match fut.as_mut().poll(&mut cx) {
                    Poll::Ready(r) => break r.unwrap(),
                    Poll::Pending => assert!(gated.release_back()),
                }
            }
        };
        let mut gated_batches = Vec::new();
        let mut cancelled_once = false;
        loop {
            let next = {
                let mut fut = pin!(reader.next_batch());
                loop {
                    match fut.as_mut().poll(&mut cx) {
                        Poll::Ready(res) => break Some(res.unwrap()),
                        Poll::Pending => {
                            if !cancelled_once
                                && gated.max_fetch_len.load(Ordering::Relaxed) as u64
                                    > prefetch_budget
                            {
                                // Drop the pending `next_batch()` future mid-flight
                                // while coalesced fetch is pending and tail prefetches
                                // have been declined; next iteration must resume cleanly.
                                cancelled_once = true;
                                break None;
                            }
                            assert!(gated.release_back());
                        }
                    }
                }
            };
            match next {
                None => {}
                Some(Some(b)) => gated_batches.push(b),
                Some(None) => break,
            }
        }
        assert!(
            cancelled_once,
            "{policy:?} expected to exercise mid-flight cancel during coalesced fetch"
        );
        assert_eq!(
            extract_rows(&gated_batches),
            expected,
            "{policy:?} async gated reverse-order + cancel"
        );
    }
}
