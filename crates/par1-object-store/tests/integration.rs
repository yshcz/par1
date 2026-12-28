//! Integration tests for [`ObjectStoreReader`] and [`ObjectStoreWriter`].

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::io::ErrorKind;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use async_trait::async_trait;
use bytes::Bytes;
use futures_util::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    Attribute, Attributes, CopyOptions, Error as StoreError, GetOptions, GetRange, GetResult,
    ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions,
    PutOptions, PutPayload, PutResult, Result as StoreResult, TagSet, UploadPart,
};
use par1_arrow::reader::AsyncParquetReader as ArrowAsyncReader;
use par1_arrow::writer::{
    AsyncParquetWriter as ArrowAsyncWriter, Compression, WriteOptions as ArrowWriteOptions,
};
use par1_ir::schema::{IrField, IrSchema, IrType};
use par1_ir::{IrBatch, IrColumn};
use par1_object_store::{
    DEFAULT_MAX_CONCURRENCY, DEFAULT_PART_SIZE, ObjectStoreReader, ObjectStoreWriter,
};
use par1_reader::AsyncParquetReader;
use par1_reader::io::{AsyncReadAt, IoHints};
use par1_writer::AsyncParquetWriter;
use par1_writer::io::AsyncWriteSink;

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => thread::park(),
        }
    }
}

fn noop_waker() -> &'static Waker {
    Waker::noop()
}

#[derive(Default)]
struct SpyMetrics {
    head_calls: AtomicUsize,
    suffix_calls: AtomicUsize,
    bounded_calls: AtomicUsize,
    put_calls: AtomicUsize,
    multipart_calls: AtomicUsize,
    complete_calls: AtomicUsize,
    abort_calls: AtomicUsize,
    part_sizes: Mutex<Vec<usize>>,
    part_ptrs: Mutex<Vec<(usize, usize)>>,
    last_put_opts: Mutex<Option<PutOptions>>,
    last_multipart_opts: Mutex<Option<PutMultipartOptions>>,
    fail_part_index: Mutex<Option<usize>>,
    fail_complete: AtomicBool,
    fail_abort_once: AtomicBool,
    forced_get_error: Mutex<Option<fn() -> StoreError>>,
    active_parts: AtomicUsize,
    peak_active_parts: AtomicUsize,
    gated_parts: Mutex<VecDeque<Arc<Gate>>>,
    gate_uploads: AtomicBool,
}

#[derive(Default)]
struct Gate {
    released: AtomicBool,
    waker: Mutex<Option<Waker>>,
}

impl Gate {
    fn release(&self) {
        self.released.store(true, Ordering::Release);
        if let Some(waker) = self.waker.lock().unwrap().take() {
            waker.wake();
        }
    }
}

struct GateFuture {
    gate: Arc<Gate>,
    inner: Option<UploadPart>,
    metrics: Arc<SpyMetrics>,
    counted: bool,
}

impl Future for GateFuture {
    type Output = StoreResult<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if !self.counted {
            self.counted = true;
            let active = self.metrics.active_parts.fetch_add(1, Ordering::AcqRel) + 1;
            self.metrics
                .peak_active_parts
                .fetch_max(active, Ordering::AcqRel);
        }
        if !self.gate.released.load(Ordering::Acquire) {
            *self.gate.waker.lock().unwrap() = Some(cx.waker().clone());
            if !self.gate.released.load(Ordering::Acquire) {
                return Poll::Pending;
            }
        }
        let res = self.inner.as_mut().unwrap().as_mut().poll(cx);
        if res.is_ready() {
            self.metrics.active_parts.fetch_sub(1, Ordering::AcqRel);
            self.counted = false;
        }
        res
    }
}

impl Drop for GateFuture {
    fn drop(&mut self) {
        if self.counted {
            self.metrics.active_parts.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

struct SpyStore {
    inner: Arc<InMemory>,
    metrics: Arc<SpyMetrics>,
}

impl SpyStore {
    fn new() -> (Arc<Self>, Arc<SpyMetrics>) {
        let metrics = Arc::new(SpyMetrics::default());
        let store = Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            metrics: Arc::clone(&metrics),
        });
        (store, metrics)
    }
}

impl fmt::Debug for SpyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SpyStore")
    }
}

impl fmt::Display for SpyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SpyStore")
    }
}

struct SpyUpload {
    inner: Box<dyn MultipartUpload>,
    metrics: Arc<SpyMetrics>,
    next_part: usize,
}

impl fmt::Debug for SpyUpload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SpyUpload")
    }
}

#[async_trait]
impl MultipartUpload for SpyUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let idx = self.next_part;
        self.next_part += 1;
        self.metrics
            .part_sizes
            .lock()
            .unwrap()
            .push(data.content_length());
        {
            let mut ptrs = self.metrics.part_ptrs.lock().unwrap();
            for slice in &data {
                ptrs.push((slice.as_ptr() as usize, slice.len()));
            }
        }
        if *self.metrics.fail_part_index.lock().unwrap() == Some(idx) {
            return Box::pin(async {
                Err(StoreError::Generic {
                    store: "SpyStore",
                    source: "injected part failure".into(),
                })
            });
        }
        let inner = self.inner.put_part(data);
        if self.metrics.gate_uploads.load(Ordering::Acquire) {
            let gate = Arc::new(Gate::default());
            self.metrics
                .gated_parts
                .lock()
                .unwrap()
                .push_back(Arc::clone(&gate));
            Box::pin(GateFuture {
                gate,
                inner: Some(inner),
                metrics: Arc::clone(&self.metrics),
                counted: false,
            })
        } else {
            inner
        }
    }

    async fn complete(&mut self) -> StoreResult<PutResult> {
        self.metrics.complete_calls.fetch_add(1, Ordering::AcqRel);
        if self.metrics.fail_complete.load(Ordering::Acquire) {
            return Err(StoreError::Generic {
                store: "SpyStore",
                source: "injected complete failure".into(),
            });
        }
        self.inner.complete().await
    }

    async fn abort(&mut self) -> StoreResult<()> {
        self.metrics.abort_calls.fetch_add(1, Ordering::AcqRel);
        if self.metrics.fail_abort_once.swap(false, Ordering::AcqRel) {
            return Err(StoreError::Generic {
                store: "SpyStore",
                source: "transient abort failure".into(),
            });
        }
        self.inner.abort().await
    }
}

#[async_trait]
impl ObjectStore for SpyStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.metrics.put_calls.fetch_add(1, Ordering::AcqRel);
        *self.metrics.last_put_opts.lock().unwrap() = Some(opts.clone());
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.metrics.multipart_calls.fetch_add(1, Ordering::AcqRel);
        *self.metrics.last_multipart_opts.lock().unwrap() = Some(opts.clone());
        let inner = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(SpyUpload {
            inner,
            metrics: Arc::clone(&self.metrics),
            next_part: 0,
        }))
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StoreResult<GetResult> {
        if let Some(make_err) = *self.metrics.forced_get_error.lock().unwrap() {
            return Err(make_err());
        }
        if options.head {
            self.metrics.head_calls.fetch_add(1, Ordering::AcqRel);
        } else if matches!(options.range, Some(GetRange::Suffix(_))) {
            self.metrics.suffix_calls.fetch_add(1, Ordering::AcqRel);
        } else if matches!(options.range, Some(GetRange::Bounded(_))) {
            self.metrics.bounded_calls.fetch_add(1, Ordering::AcqRel);
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[test]
fn reader_suffix_known_size_and_range_bounds() {
    let (store, metrics) = SpyStore::new();
    let path = Path::from("blob.bin");
    let data = Bytes::from_static(b"0123456789abcdef");
    let put = block_on(store.put(&path, PutPayload::from_bytes(data.clone()))).unwrap();

    // Unknown size: 1-RTT Suffix read without HEAD.
    let reader = ObjectStoreReader::new(Arc::clone(&store) as Arc<dyn ObjectStore>, path.clone());
    assert_eq!(reader.hints(), IoHints::REMOTE);
    assert_eq!(reader.cached_size(), None);
    let (size, tail) = block_on(reader.read_suffix(6).unwrap()).unwrap();
    assert_eq!((size, tail.as_ref()), (16, b"abcdef".as_slice()));
    assert_eq!(metrics.head_calls.load(Ordering::Acquire), 0);
    assert_eq!(metrics.suffix_calls.load(Ordering::Acquire), 1);

    // Suffix longer than object returns full object and exact size.
    let (size, tail) = block_on(reader.read_suffix(100).unwrap()).unwrap();
    assert_eq!((size, tail), (16, data.clone()));

    // Suffix(0) issues HEAD rather than `bytes=-0`.
    let (size, tail) = block_on(reader.read_suffix(0).unwrap()).unwrap();
    assert_eq!((size, tail.len()), (16, 0));
    assert_eq!(metrics.head_calls.load(Ordering::Acquire), 1);

    // Known size via `from_meta`: skips HEAD and issues Bounded tail read.
    let meta = block_on(store.head(&path)).unwrap();
    let before_head = metrics.head_calls.load(Ordering::Acquire);
    let before_suffix = metrics.suffix_calls.load(Ordering::Acquire);
    let sized = ObjectStoreReader::from_meta(Arc::clone(&store) as Arc<dyn ObjectStore>, &meta)
        .with_hints(IoHints::LOCAL);
    assert_eq!(sized.cached_size(), Some(16));
    assert_eq!(sized.hints(), IoHints::LOCAL);
    assert_eq!(block_on(sized.size()).unwrap(), 16);
    let (size, tail) = block_on(sized.read_suffix(4).unwrap()).unwrap();
    assert_eq!((size, tail.as_ref()), (16, b"cdef".as_slice()));
    assert_eq!(metrics.head_calls.load(Ordering::Acquire), before_head);
    assert_eq!(metrics.suffix_calls.load(Ordering::Acquire), before_suffix);
    assert_eq!(metrics.bounded_calls.load(Ordering::Acquire), 1);

    // Reversed range -> InvalidInput.
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "testing reversed range rejection"
    )]
    let reversed = 5..3;
    let err = block_on(reader.read_at(reversed)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    // Empty ranges in-bounds succeed; past EOF fail with UnexpectedEof.
    assert!(block_on(reader.read_at(16..16)).unwrap().is_empty());
    assert_eq!(
        block_on(reader.read_at(17..17)).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    assert!(block_on(sized.read_at(16..16)).unwrap().is_empty());
    assert_eq!(
        block_on(sized.read_at(17..17)).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );

    // Range ending past EOF turns object_store clamping into UnexpectedEof.
    assert_eq!(
        block_on(reader.read_at(10..20)).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    assert_eq!(
        block_on(sized.read_at(10..20)).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );

    // ETag conditional read.
    let etag = put.e_tag.expect("InMemory populates e_tag");
    let pinned = ObjectStoreReader::new(Arc::clone(&store) as Arc<dyn ObjectStore>, path.clone())
        .with_if_match(etag);
    assert_eq!(block_on(pinned.read_at(0..4)).unwrap().as_ref(), b"0123");
    let mismatched = ObjectStoreReader::new(Arc::clone(&store) as Arc<dyn ObjectStore>, path)
        .with_if_match("wrong-etag");
    let err = block_on(mismatched.read_at(0..4)).unwrap_err();
    assert!(
        err.get_ref()
            .and_then(|e| e.downcast_ref::<StoreError>())
            .is_some()
    );

    // 0-byte object handling.
    let empty_path = Path::from("empty.bin");
    block_on(store.put(&empty_path, PutPayload::new())).unwrap();
    let empty_reader = ObjectStoreReader::new(
        Arc::clone(&store) as Arc<dyn ObjectStore>,
        empty_path.clone(),
    );
    assert_eq!(
        block_on(empty_reader.read_suffix(8).unwrap()).unwrap(),
        (0, Bytes::new())
    );
    let empty_sized =
        ObjectStoreReader::new(store as Arc<dyn ObjectStore>, empty_path).with_size(0);
    assert_eq!(
        block_on(empty_sized.read_suffix(8).unwrap()).unwrap(),
        (0, Bytes::new())
    );
}

#[test]
fn error_kind_mapping_preserves_source() {
    let (store, metrics) = SpyStore::new();
    let missing = ObjectStoreReader::new(
        Arc::clone(&store) as Arc<dyn ObjectStore>,
        Path::from("missing.parquet"),
    );
    let err = block_on(missing.size()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);
    assert!(matches!(
        err.get_ref().and_then(|e| e.downcast_ref::<StoreError>()),
        Some(StoreError::NotFound { .. })
    ));

    type ErrorCase = (fn() -> StoreError, ErrorKind);
    let cases: &[ErrorCase] = &[
        (
            || StoreError::PermissionDenied {
                path: "x".into(),
                source: "denied".into(),
            },
            ErrorKind::PermissionDenied,
        ),
        (
            || StoreError::Unauthenticated {
                path: "x".into(),
                source: "unauth".into(),
            },
            ErrorKind::PermissionDenied,
        ),
        (
            || StoreError::AlreadyExists {
                path: "x".into(),
                source: "exists".into(),
            },
            ErrorKind::AlreadyExists,
        ),
        (
            || StoreError::NotImplemented {
                operation: "op".into(),
                implementer: "store".into(),
            },
            ErrorKind::Unsupported,
        ),
    ];
    for (make_err, expected_kind) in cases {
        *metrics.forced_get_error.lock().unwrap() = Some(*make_err);
        let err = block_on(missing.size()).unwrap_err();
        assert_eq!(err.kind(), *expected_kind);
    }
}

#[test]
fn writer_one_shot_and_metadata_options() {
    let (store, metrics) = SpyStore::new();
    let mut attrs = Attributes::new();
    attrs.insert(
        Attribute::ContentType,
        "application/vnd.apache.parquet".into(),
    );
    let mut tags = TagSet::default();
    tags.push("env", "test");

    // Empty object uses single put_opts.
    let mut w = ObjectStoreWriter::new(Arc::clone(&store) as Arc<dyn ObjectStore>, "empty.parquet");
    assert_eq!(w.part_size(), DEFAULT_PART_SIZE);
    assert_eq!(w.max_concurrency(), DEFAULT_MAX_CONCURRENCY);
    block_on(w.complete()).unwrap();
    assert!(w.put_result().is_some());
    assert_eq!(metrics.put_calls.load(Ordering::Acquire), 1);
    assert_eq!(metrics.multipart_calls.load(Ordering::Acquire), 0);

    // Exact `part_size` stays on the single-request `put_opts` path.
    let mut w = ObjectStoreWriter::new(Arc::clone(&store) as Arc<dyn ObjectStore>, "exact.parquet")
        .with_part_size(10)
        .with_attributes(attrs.clone())
        .with_tags(tags.clone());
    block_on(w.write(Bytes::from_static(b"012345"))).unwrap();
    assert_eq!(w.buffered_bytes(), 6);
    block_on(w.flush()).unwrap();
    block_on(w.write(Bytes::from_static(b"6789"))).unwrap();
    assert_eq!(w.buffered_bytes(), 10);
    assert!(w.put_result().is_none());
    block_on(w.complete()).unwrap();
    assert!(w.put_result().and_then(|r| r.e_tag.as_ref()).is_some());
    assert_eq!(metrics.put_calls.load(Ordering::Acquire), 2);
    assert_eq!(metrics.multipart_calls.load(Ordering::Acquire), 0);
    let put_opts = metrics.last_put_opts.lock().unwrap().clone().unwrap();
    assert_eq!(put_opts.attributes, attrs);
    assert_eq!(put_opts.tags, tags);
    let stored = block_on(store.get(&Path::from("exact.parquet")))
        .unwrap()
        .bytes()
        .await_ready()
        .unwrap();
    assert_eq!(stored.as_ref(), b"0123456789");

    // Zero configuration rejected without panicking.
    let mut bad_part =
        ObjectStoreWriter::new(Arc::clone(&store) as Arc<dyn ObjectStore>, "bad").with_part_size(0);
    assert_eq!(
        block_on(bad_part.write(Bytes::from_static(b"x")))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let mut bad_conc =
        ObjectStoreWriter::new(store as Arc<dyn ObjectStore>, "bad").with_max_concurrency(0);
    assert_eq!(
        block_on(bad_conc.complete()).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn writer_multipart_exact_part_sizes_zero_copy_and_concurrency() {
    let (store, metrics) = SpyStore::new();
    metrics.gate_uploads.store(true, Ordering::Release);

    let payload = Bytes::from((0u8..35).collect::<Vec<_>>());
    let base_start = payload.as_ptr() as usize;
    let base_end = base_start + payload.len();

    let mut attrs = Attributes::new();
    attrs.insert(Attribute::CacheControl, "no-store".into());

    let mut writer =
        ObjectStoreWriter::new(Arc::clone(&store) as Arc<dyn ObjectStore>, "multi.parquet")
            .with_part_size(10)
            .with_max_concurrency(2)
            .with_attributes(attrs.clone());

    let mut cx = Context::from_waker(noop_waker());

    // 35 bytes -> parts of 10, 10, 10 + 5 staged; max_concurrency=2 blocks on part 3.
    let mut write_fut = writer.write(payload.clone());
    assert!(matches!(write_fut.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(metrics.peak_active_parts.load(Ordering::Acquire), 2);
    assert_eq!(metrics.active_parts.load(Ordering::Acquire), 2);

    // Release part 1 -> part 3 enters flight; write resolves with 2 in flight and 5 staged.
    let g1 = metrics.gated_parts.lock().unwrap().pop_front().unwrap();
    g1.release();
    assert!(matches!(
        write_fut.as_mut().poll(&mut cx),
        Poll::Ready(Ok(()))
    ));
    drop(write_fut);
    assert_eq!(writer.buffered_bytes(), 25);
    assert_eq!(metrics.peak_active_parts.load(Ordering::Acquire), 2);
    assert_eq!(metrics.active_parts.load(Ordering::Acquire), 2);
    assert_eq!(*metrics.part_sizes.lock().unwrap(), vec![10, 10, 10]);

    // `flush()` waits for in-flight parts without flushing the 5-byte staging tail.
    let mut flush_fut = writer.flush();
    assert!(matches!(flush_fut.as_mut().poll(&mut cx), Poll::Pending));
    metrics
        .gated_parts
        .lock()
        .unwrap()
        .pop_front()
        .unwrap()
        .release();
    assert!(matches!(flush_fut.as_mut().poll(&mut cx), Poll::Pending));
    metrics
        .gated_parts
        .lock()
        .unwrap()
        .pop_front()
        .unwrap()
        .release();
    assert!(matches!(
        flush_fut.as_mut().poll(&mut cx),
        Poll::Ready(Ok(()))
    ));
    drop(flush_fut);
    assert_eq!(writer.buffered_bytes(), 5);
    assert_eq!(*metrics.part_sizes.lock().unwrap(), vec![10, 10, 10]);

    // `complete()` emits the final 5-byte part and finishes the upload.
    let mut complete_fut = writer.complete();
    assert!(matches!(complete_fut.as_mut().poll(&mut cx), Poll::Pending));
    metrics
        .gated_parts
        .lock()
        .unwrap()
        .pop_front()
        .unwrap()
        .release();
    assert!(matches!(
        complete_fut.as_mut().poll(&mut cx),
        Poll::Ready(Ok(()))
    ));
    drop(complete_fut);
    assert_eq!(writer.buffered_bytes(), 0);

    assert!(writer.put_result().is_some());
    assert_eq!(*metrics.part_sizes.lock().unwrap(), vec![10, 10, 10, 5]);
    assert_eq!(metrics.peak_active_parts.load(Ordering::Acquire), 2);
    assert_eq!(metrics.put_calls.load(Ordering::Acquire), 0);
    assert_eq!(metrics.multipart_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        metrics
            .last_multipart_opts
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .attributes,
        attrs
    );

    // Every submitted slice points directly inside the original `Bytes`.
    for &(ptr, len) in metrics.part_ptrs.lock().unwrap().iter() {
        assert!(ptr >= base_start && ptr + len <= base_end);
    }

    // Stored bytes match verbatim.
    let got = block_on(store.get(&Path::from("multi.parquet")))
        .unwrap()
        .bytes()
        .await_ready()
        .unwrap();
    assert_eq!(got, payload);

    // Aborting after completion is rejected.
    assert!(block_on(writer.abort()).is_err());
}

#[test]
fn writer_failure_abort_retry_and_cancellation_safety() {
    // 1. Part failure poisons writer, skips `complete()`, allows retryable idempotent `abort()`.
    let (store, metrics) = SpyStore::new();
    *metrics.fail_part_index.lock().unwrap() = Some(1);
    metrics.fail_abort_once.store(true, Ordering::Release);

    let mut w = ObjectStoreWriter::new(Arc::clone(&store) as Arc<dyn ObjectStore>, "fail.parquet")
        .with_part_size(4)
        .with_max_concurrency(2);
    assert!(block_on(w.write(Bytes::from_static(b"abcdefghij"))).is_err());
    assert_eq!(w.buffered_bytes(), 0);
    assert!(block_on(w.complete()).is_err());
    assert_eq!(metrics.complete_calls.load(Ordering::Acquire), 0);

    // First abort fails transiently -> retry succeeds -> third abort is an idempotent no-op.
    assert!(block_on(w.abort()).is_err());
    block_on(w.abort()).unwrap();
    block_on(w.abort()).unwrap();
    assert_eq!(metrics.abort_calls.load(Ordering::Acquire), 2);
    assert!(block_on(store.head(&Path::from("fail.parquet"))).is_err());

    // 2. Dropping a pending `write` future mid-await poisons writer and retains `upload` for abort.
    let (store, metrics) = SpyStore::new();
    metrics.gate_uploads.store(true, Ordering::Release);
    let mut w = ObjectStoreWriter::new(store as Arc<dyn ObjectStore>, "cancel.parquet")
        .with_part_size(4)
        .with_max_concurrency(1);
    let mut cx = Context::from_waker(noop_waker());
    {
        let mut fut = w.write(Bytes::from_static(b"123456789"));
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    }
    assert!(block_on(w.write(Bytes::from_static(b"x"))).is_err());
    assert_eq!(w.buffered_bytes(), 9);
    assert!(block_on(w.flush()).is_err());
    assert!(block_on(w.complete()).is_err());
    block_on(w.abort()).unwrap();
    assert_eq!(metrics.abort_calls.load(Ordering::Acquire), 1);
    assert_eq!(w.buffered_bytes(), 0);
}

#[test]
fn native_and_arrow_async_parquet_roundtrip_without_tokio() {
    let (store, metrics) = SpyStore::new();
    let dyn_store: Arc<dyn ObjectStore> = store.clone();

    // Native round-trip across multipart upload (small part_size to force multiple parts).
    let native_path = Path::from("native.parquet");
    let schema = Arc::new(IrSchema::new(vec![IrField::new(
        "id",
        IrType::Int64,
        false,
    )]));
    let vals: Vec<i64> = (0..2_000).collect();
    let col = IrColumn::from_typed(
        &IrType::Int64,
        par1_ir::IrBuf::from_vec(vals.clone()),
        0,
        2_000,
        None,
    )
    .unwrap();
    let batch = IrBatch::try_new(Arc::clone(&schema), vec![col], 2_000).unwrap();

    let sink = ObjectStoreWriter::new(Arc::clone(&dyn_store), native_path.clone())
        .with_part_size(4 * 1024)
        .with_max_concurrency(3);
    let mut writer = AsyncParquetWriter::try_new(sink, schema).unwrap();
    block_on(writer.write(&batch)).unwrap();
    let (written_meta, sink) = block_on(writer.finish_into_inner()).unwrap();
    assert_eq!(written_meta.num_rows(), 2_000);
    assert!(sink.put_result().is_some());
    assert_eq!(metrics.multipart_calls.load(Ordering::Acquire), 1);

    let source = ObjectStoreReader::new(Arc::clone(&dyn_store), native_path);
    let mut reader = block_on(AsyncParquetReader::open(source)).unwrap();
    assert_eq!(metrics.head_calls.load(Ordering::Acquire), 0);
    assert_eq!(metrics.suffix_calls.load(Ordering::Acquire), 1);
    let mut read_vals = Vec::new();
    while let Some(out) = block_on(reader.next_batch()).unwrap() {
        let col = &out.columns()[0];
        let values = col.as_scalar_slice::<i64>().expect("expected Int64 column");
        read_vals.extend_from_slice(values);
    }
    assert_eq!(read_vals, vals);

    // Arrow round-trip with Snappy compression (1-shot path).
    let arrow_path = Path::from("arrow.parquet");
    let arrow_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", ArrowType::Int64, false),
        ArrowField::new("name", ArrowType::Utf8, true),
    ]));
    let arrow_batch = RecordBatch::try_new(
        Arc::clone(&arrow_schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30])),
            Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
        ],
    )
    .unwrap();
    let sink = ObjectStoreWriter::new(Arc::clone(&dyn_store), arrow_path.clone());
    let opts = ArrowWriteOptions::new().with_compression(Compression::SNAPPY);
    let mut writer = ArrowAsyncWriter::try_new_with(sink, arrow_schema, opts).unwrap();
    block_on(writer.write(&arrow_batch)).unwrap();
    let (_meta, sink) = block_on(writer.finish_into_inner()).unwrap();
    assert!(sink.put_result().is_some());
    assert_eq!(metrics.put_calls.load(Ordering::Acquire), 1);

    let source = ObjectStoreReader::new(Arc::clone(&dyn_store), arrow_path);
    let mut reader = block_on(ArrowAsyncReader::open(source)).unwrap();
    let mut total_rows = 0;
    while let Some(out) = block_on(reader.next_batch()).unwrap() {
        assert_eq!(out, arrow_batch);
        total_rows += out.num_rows();
    }
    assert_eq!(total_rows, 3);

    // Failed `finish()` triggers best-effort multipart `abort()`.
    metrics.fail_complete.store(true, Ordering::Release);
    let abort_path = Path::from("aborted.parquet");
    let sink =
        ObjectStoreWriter::new(Arc::clone(&dyn_store), abort_path.clone()).with_part_size(512);
    let mut writer = ArrowAsyncWriter::try_new(sink, arrow_batch.schema()).unwrap();
    for _ in 0..40 {
        block_on(writer.write(&arrow_batch)).unwrap();
    }
    assert!(block_on(writer.finish()).is_err());
    assert_eq!(metrics.abort_calls.load(Ordering::Acquire), 1);
    assert!(block_on(store.head(&abort_path)).is_err());
}

trait ReadyExt: Future {
    fn await_ready(self) -> Self::Output
    where
        Self: Sized,
    {
        block_on(self)
    }
}

impl<F: Future> ReadyExt for F {}
