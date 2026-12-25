use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use napi::bindgen_prelude::{AsyncTask, Either, Null, Object, Uint8ArraySlice};
use napi::{Env, ScopedTask, Task};
use napi_derive::napi;
use par1_bridge::io::{IoHints, ReadAt};
use par1_bridge::ir::IrBatch;
use par1_bridge::ir::schema::IrSchema;
use par1_bridge::reader::{OpenOptions, ParquetFile, ParquetReader, ScanMetrics};

use crate::error::{invalid_input, to_napi_error};
use crate::lock_unpoisoned;
use crate::reader::batch::export_batch;
use crate::reader::options::{
    ParsedOpenOptions, SchemaOverride, parse_open_options, parse_scan_options,
};
use crate::schema::{ir_schema_to_js, parquet_file_metadata_to_js, parse_u64_number};

#[napi(object)]
pub struct NativeScanMetrics {
    pub row_groups_read: f64,
    pub row_groups_pruned: f64,
    pub pages_decompressed: f64,
    pub pages_skipped: f64,
    pub rows_decoded: f64,
    pub rows_emitted: f64,
    pub compressed_bytes_consumed: f64,
}

impl From<ScanMetrics> for NativeScanMetrics {
    fn from(m: ScanMetrics) -> Self {
        Self {
            row_groups_read: m.row_groups_read as f64,
            row_groups_pruned: m.row_groups_pruned as f64,
            pages_decompressed: m.pages_decompressed as f64,
            pages_skipped: m.pages_skipped as f64,
            rows_decoded: m.rows_decoded as f64,
            rows_emitted: m.rows_emitted as f64,
            compressed_bytes_consumed: m.compressed_bytes_consumed as f64,
        }
    }
}

#[derive(Clone)]
enum FileBackend {
    Local(Arc<File>),
    Memory(Bytes),
}

struct OpenFileInner {
    file: ParquetFile,
    backend: FileBackend,
}

/// Native opened Parquet file holding parsed footer metadata and optional
/// local/in-memory backing handle. Calling `close()` immediately drops the
/// OS file descriptor or in-memory byte copy instead of waiting for GC.
#[napi]
pub struct NativeParquetFile {
    inner: Option<OpenFileInner>,
}

impl NativeParquetFile {
    fn new(file: ParquetFile, backend: FileBackend) -> Self {
        Self {
            inner: Some(OpenFileInner { file, backend }),
        }
    }

    fn require_open(&self) -> napi::Result<&OpenFileInner> {
        self.inner
            .as_ref()
            .ok_or_else(|| invalid_input("ParquetFile is already closed"))
    }
}

#[napi]
impl NativeParquetFile {
    #[napi]
    pub fn metadata<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        let inner = self.require_open()?;
        parquet_file_metadata_to_js(env, &inner.file)
    }

    #[napi]
    pub fn row_groups_in_byte_range(&self, start: f64, end: f64) -> napi::Result<Vec<u32>> {
        let inner = self.require_open()?;
        let start = parse_u64_number("start", start)?;
        let end = parse_u64_number("end", end)?;

        let rgs = inner
            .file
            .footer()
            .row_groups_in_byte_range(start..end)
            .map_err(to_napi_error)?;
        Ok(rgs.into_iter().map(|i| i as u32).collect())
    }

    #[napi]
    pub fn create_local_scan(&self, options: Option<Object<'_>>) -> napi::Result<NativeLocalScan> {
        let inner = self.require_open()?;
        let default_hints = match &inner.backend {
            FileBackend::Local(_) => IoHints::LOCAL,
            FileBackend::Memory(_) => IoHints::IN_MEMORY,
        };

        let scan_opts = parse_scan_options(options, &inner.file, default_hints)?;
        let scan = inner.file.scan(scan_opts).map_err(to_napi_error)?;
        let schema = Arc::clone(scan.schema());
        let reader = match &inner.backend {
            FileBackend::Local(file) => LocalReader::File(scan.into_reader(Arc::clone(file))),
            FileBackend::Memory(bytes) => LocalReader::Memory(scan.into_reader(bytes.clone())),
        };

        Ok(NativeLocalScan {
            schema,
            state: Arc::new(Mutex::new(LocalScanState {
                reader: Some(reader),
                final_metrics: ScanMetrics::default(),
            })),
            closed: Arc::new(AtomicBool::new(false)),
            metrics_snapshot: Arc::new(Mutex::new(ScanMetrics::default())),
        })
    }

    #[napi]
    pub fn create_sync_scan(&self, options: Option<Object<'_>>) -> napi::Result<NativeSyncScan> {
        let inner = self.require_open()?;
        let FileBackend::Memory(bytes) = &inner.backend else {
            return Err(invalid_input(
                "Synchronous scans are supported only for in-memory Uint8Array files",
            ));
        };

        let scan_opts = parse_scan_options(options, &inner.file, IoHints::IN_MEMORY)?;
        let scan = inner.file.scan(scan_opts).map_err(to_napi_error)?;
        let schema = Arc::clone(scan.schema());

        Ok(NativeSyncScan {
            schema,
            reader: Some(scan.into_reader(bytes.clone())),
            final_metrics: ScanMetrics::default(),
        })
    }

    #[napi]
    pub fn close(&mut self) {
        self.inner = None;
    }
}

enum LocalReader {
    File(ParquetReader<Arc<File>>),
    Memory(ParquetReader<Bytes>),
}

impl LocalReader {
    fn next_batch(&mut self) -> Option<par1_bridge::Result<IrBatch>> {
        match self {
            Self::File(r) => r.next(),
            Self::Memory(r) => r.next(),
        }
    }

    fn metrics(&self) -> ScanMetrics {
        match self {
            Self::File(r) => r.metrics(),
            Self::Memory(r) => r.metrics(),
        }
    }
}

struct LocalScanState {
    reader: Option<LocalReader>,
    final_metrics: ScanMetrics,
}

/// Async pull-based scanner for local files and in-memory buffers executing one
/// batch per libuv worker task without JS I/O callbacks.
#[napi]
pub struct NativeLocalScan {
    schema: Arc<IrSchema>,
    state: Arc<Mutex<LocalScanState>>,
    closed: Arc<AtomicBool>,
    metrics_snapshot: Arc<Mutex<ScanMetrics>>,
}

#[napi]
impl NativeLocalScan {
    #[napi]
    pub fn schema<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        ir_schema_to_js(env, &self.schema)
    }

    #[napi(ts_return_type = "Promise<unknown | null>")]
    pub fn next_batch_async(&self) -> AsyncTask<NextLocalBatchTask> {
        AsyncTask::new(NextLocalBatchTask {
            state: Arc::clone(&self.state),
            closed: Arc::clone(&self.closed),
            metrics_snapshot: Arc::clone(&self.metrics_snapshot),
        })
    }

    #[napi]
    pub fn metrics(&self) -> NativeScanMetrics {
        if let Ok(guard) = self.state.try_lock() {
            let metrics = match &guard.reader {
                Some(r) => r.metrics(),
                None => guard.final_metrics,
            };
            *lock_unpoisoned(&self.metrics_snapshot) = metrics;
            return NativeScanMetrics::from(metrics);
        }
        NativeScanMetrics::from(*lock_unpoisoned(&self.metrics_snapshot))
    }

    #[napi]
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(mut guard) = self.state.try_lock()
            && let Some(r) = guard.reader.take()
        {
            let m = r.metrics();
            guard.final_metrics = m;
            *lock_unpoisoned(&self.metrics_snapshot) = m;
        }
    }
}

pub struct NextLocalBatchTask {
    state: Arc<Mutex<LocalScanState>>,
    closed: Arc<AtomicBool>,
    metrics_snapshot: Arc<Mutex<ScanMetrics>>,
}

impl<'task> ScopedTask<'task> for NextLocalBatchTask {
    type Output = Option<IrBatch>;
    type JsValue = Either<Object<'task>, Null>;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let mut guard = lock_unpoisoned(&self.state);
        if self.closed.load(Ordering::Acquire) {
            if let Some(r) = guard.reader.take() {
                let m = r.metrics();
                guard.final_metrics = m;
                *lock_unpoisoned(&self.metrics_snapshot) = m;
            }
            return Ok(None);
        }

        let Some(reader) = guard.reader.as_mut() else {
            return Ok(None);
        };
        let step = reader.next_batch();
        let m = reader.metrics();
        *lock_unpoisoned(&self.metrics_snapshot) = m;

        if self.closed.load(Ordering::Acquire) {
            guard.final_metrics = m;
            guard.reader = None;
            return Ok(None);
        }

        match step {
            Some(Ok(batch)) => Ok(Some(batch)),
            Some(Err(err)) => {
                guard.final_metrics = m;
                guard.reader = None;
                Err(to_napi_error(err))
            }
            None => {
                guard.final_metrics = m;
                guard.reader = None;
                Ok(None)
            }
        }
    }

    fn resolve(&mut self, env: &'task Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        match output {
            Some(batch) => Ok(Either::A(export_batch(env, batch)?)),
            None => Ok(Either::B(Null)),
        }
    }
}

/// Synchronous in-memory batch scanner for `openParquetSync`.
#[napi]
pub struct NativeSyncScan {
    schema: Arc<IrSchema>,
    reader: Option<ParquetReader<Bytes>>,
    final_metrics: ScanMetrics,
}

#[napi]
impl NativeSyncScan {
    #[napi]
    pub fn schema<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        ir_schema_to_js(env, &self.schema)
    }

    #[napi]
    pub fn next_batch<'env>(&mut self, env: &'env Env) -> napi::Result<Either<Object<'env>, Null>> {
        let Some(reader) = self.reader.as_mut() else {
            return Ok(Either::B(Null));
        };

        match reader.next() {
            Some(Ok(batch)) => Ok(Either::A(export_batch(env, batch)?)),
            Some(Err(err)) => {
                self.final_metrics = reader.metrics();
                self.reader = None;
                Err(to_napi_error(err))
            }
            None => {
                self.final_metrics = reader.metrics();
                self.reader = None;
                Ok(Either::B(Null))
            }
        }
    }

    #[napi]
    pub fn metrics(&self) -> NativeScanMetrics {
        let metrics = match &self.reader {
            Some(r) => r.metrics(),
            None => self.final_metrics,
        };
        NativeScanMetrics::from(metrics)
    }

    #[napi]
    pub fn close(&mut self) {
        if let Some(r) = self.reader.take() {
            self.final_metrics = r.metrics();
        }
    }
}

enum OpenSource {
    Path(String),
    Buffer(Bytes),
}

pub struct OpenFileTask {
    source: OpenSource,
    options: OpenOptions,
    schema_override: Option<SchemaOverride>,
}

impl Task for OpenFileTask {
    type Output = NativeParquetFile;
    type JsValue = NativeParquetFile;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let (pq, backend) = match &self.source {
            OpenSource::Path(path) => {
                let file = Arc::new(File::open(path).map_err(to_napi_error)?);
                let pq = ParquetFile::open(file.as_ref(), self.options.clone())
                    .map_err(to_napi_error)?;
                (pq, FileBackend::Local(file))
            }
            OpenSource::Buffer(bytes) => {
                let pq = ParquetFile::open(bytes, self.options.clone()).map_err(to_napi_error)?;
                (pq, FileBackend::Memory(bytes.clone()))
            }
        };

        let pq = ParsedOpenOptions::apply_schema_override(pq, self.schema_override.as_ref())?;
        Ok(NativeParquetFile::new(pq, backend))
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        Ok(output)
    }
}

pub struct ReadMetadataPathTask {
    path: String,
    options: OpenOptions,
    schema_override: Option<SchemaOverride>,
}

impl<'task> ScopedTask<'task> for ReadMetadataPathTask {
    type Output = ParquetFile;
    type JsValue = Object<'task>;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let file = File::open(&self.path).map_err(to_napi_error)?;
        let pq = ParquetFile::open(&file, self.options.clone()).map_err(to_napi_error)?;
        ParsedOpenOptions::apply_schema_override(pq, self.schema_override.as_ref())
    }

    fn resolve(&mut self, env: &'task Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        parquet_file_metadata_to_js(env, &output)
    }
}

#[napi]
pub fn open_file_path(
    path: String,
    options: Option<Object<'_>>,
) -> napi::Result<AsyncTask<OpenFileTask>> {
    let parsed = parse_open_options(options, IoHints::LOCAL)?;
    Ok(AsyncTask::new(OpenFileTask {
        source: OpenSource::Path(path),
        options: parsed.open,
        schema_override: parsed.schema_override,
    }))
}

#[napi]
pub fn open_file_buffer(
    data: Uint8ArraySlice<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<AsyncTask<OpenFileTask>> {
    let parsed = parse_open_options(options, IoHints::IN_MEMORY)?;
    let bytes = Bytes::copy_from_slice(data.as_ref());
    Ok(AsyncTask::new(OpenFileTask {
        source: OpenSource::Buffer(bytes),
        options: parsed.open,
        schema_override: parsed.schema_override,
    }))
}

#[napi]
pub fn open_file_buffer_sync(
    data: Uint8ArraySlice<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<NativeParquetFile> {
    let parsed = parse_open_options(options, IoHints::IN_MEMORY)?;
    let bytes = Bytes::copy_from_slice(data.as_ref());
    let pq = ParquetFile::open(&bytes, parsed.open).map_err(to_napi_error)?;
    let pq = ParsedOpenOptions::apply_schema_override(pq, parsed.schema_override.as_ref())?;
    Ok(NativeParquetFile::new(pq, FileBackend::Memory(bytes)))
}

#[napi]
pub fn read_metadata_path(
    path: String,
    options: Option<Object<'_>>,
) -> napi::Result<AsyncTask<ReadMetadataPathTask>> {
    let parsed = parse_open_options(options, IoHints::LOCAL)?;
    Ok(AsyncTask::new(ReadMetadataPathTask {
        path,
        options: parsed.open,
        schema_override: parsed.schema_override,
    }))
}

struct BorrowedSlice<'a>(&'a [u8]);

impl ReadAt for BorrowedSlice<'_> {
    fn size(&self) -> io::Result<u64> {
        Ok(self.0.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        if range.start > range.end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid read range: start > end",
            ));
        }
        let len = self.0.len() as u64;
        if range.end > len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read range exceeds buffer length",
            ));
        }

        let start = range.start as usize;
        let end = range.end as usize;
        Ok(Bytes::copy_from_slice(&self.0[start..end]))
    }

    fn hints(&self) -> IoHints {
        IoHints::IN_MEMORY
    }
}

/// Zero-copy synchronous metadata read borrowing the JS `Uint8Array` directly
/// for the duration of the call (copying only the footer byte range).
#[napi]
pub fn read_metadata_buffer_sync<'env>(
    env: &'env Env,
    data: Uint8ArraySlice<'env>,
    options: Option<Object<'env>>,
) -> napi::Result<Object<'env>> {
    let parsed = parse_open_options(options, IoHints::IN_MEMORY)?;
    let slice = BorrowedSlice(data.as_ref());
    let pq = ParquetFile::open(&slice, parsed.open).map_err(to_napi_error)?;
    let pq = ParsedOpenOptions::apply_schema_override(pq, parsed.schema_override.as_ref())?;
    parquet_file_metadata_to_js(env, &pq)
}

