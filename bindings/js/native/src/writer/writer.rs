use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use napi::bindgen_prelude::{Array, ArrayBuffer, AsyncTask, Either, Null, Object};
use napi::{Env, ScopedTask};
use napi_derive::napi;
use par1_bridge::ir::schema::IrSchema;
use par1_bridge::writer::{ParquetWriter, WriteLeaf, WriteMetrics};

use crate::error::{invalid_input, to_napi_error};
use crate::lock_unpoisoned;
use crate::schema::{parse_ir_schema, parse_usize_number};
use crate::writer::input::shred_js_columns;
use crate::writer::options::parse_write_options;

/// Threshold above which uniquely owned output buffers cross N-API zero-copy
/// via `ArrayBuffer::from_data`; smaller buffers copy into a finalizer-free V8
/// `ArrayBuffer`.
const ZERO_COPY_OUT_THRESHOLD: usize = 16 * 1024;

#[napi(object)]
pub struct NativeWriteMetrics {
    pub bytes_written: f64,
    pub row_groups_written: f64,
    pub rows_written: f64,
    pub buffered_rows: f64,
    pub estimated_row_group_bytes: f64,
    pub memory_bytes: f64,
}

impl From<WriteMetrics> for NativeWriteMetrics {
    fn from(m: WriteMetrics) -> Self {
        Self {
            bytes_written: m.bytes_written as f64,
            row_groups_written: m.row_groups_written as f64,
            rows_written: m.rows_written as f64,
            buffered_rows: m.buffered_rows as f64,
            estimated_row_group_bytes: m.estimated_row_group_bytes as f64,
            memory_bytes: m.memory_bytes as f64,
        }
    }
}

enum WriterBackend {
    Buffer(ParquetWriter<Vec<u8>>),
}

impl WriterBackend {
    fn is_open(&self) -> bool {
        match self {
            Self::Buffer(w) => w.is_open(),
        }
    }

    fn write_leaves(&mut self, num_rows: usize, leaves: &[WriteLeaf]) -> par1_bridge::Result<()> {
        match self {
            Self::Buffer(w) => w.write_leaves(num_rows, leaves),
        }
    }

    fn expected_leaf_count(&self) -> usize {
        match self {
            Self::Buffer(w) => w.parquet_schema().num_columns(),
        }
    }

    fn flush_row_group(&mut self) -> par1_bridge::Result<()> {
        match self {
            Self::Buffer(w) => w.flush_row_group(),
        }
    }

    fn flush(&mut self) -> par1_bridge::Result<()> {
        match self {
            Self::Buffer(w) => w.flush(),
        }
    }

    fn append_metadata(&mut self, key: String, value: Option<String>) {
        match self {
            Self::Buffer(w) => w.append_metadata(key, value),
        }
    }

    fn metrics(&self) -> WriteMetrics {
        match self {
            Self::Buffer(w) => w.metrics(),
        }
    }

    fn finish_into_output(self) -> par1_bridge::Result<FinishOutput> {
        match self {
            Self::Buffer(w) => {
                let (meta, buf) = w.finish_into_inner()?;
                let bytes_written = buf.len() as u64;
                Ok(FinishOutput {
                    num_rows: meta.num_rows() as u64,
                    num_row_groups: meta.num_row_groups(),
                    bytes_written,
                    chunks: Vec::new(),
                    buffer: Some(buf),
                })
            }
        }
    }
}

type PendingMetadata = Arc<Mutex<Vec<(String, Option<String>)>>>;

struct WriterState {
    backend: Option<WriterBackend>,
    final_metrics: WriteMetrics,
    metrics_snapshot: Arc<Mutex<WriteMetrics>>,
    pending_metadata: PendingMetadata,
    closed: Arc<AtomicBool>,
}

impl WriterState {
    fn publish_metrics(&self) {
        *lock_unpoisoned(&self.metrics_snapshot) = self.snapshot_metrics();
    }

    fn drain_pending_metadata(&mut self) {
        let pending = std::mem::take(&mut *lock_unpoisoned(&self.pending_metadata));
        if let Some(backend) = self.backend.as_mut() {
            for (key, val) in pending {
                backend.append_metadata(key, val);
            }
        }
    }

    fn poison(&mut self) {
        self.final_metrics = self.snapshot_metrics();
        self.backend = None;
        self.closed.store(true, Ordering::Release);
        self.publish_metrics();
    }

    fn snapshot_metrics(&self) -> WriteMetrics {
        match &self.backend {
            Some(backend) => backend.metrics(),
            None => self.final_metrics,
        }
    }

    fn write_leaves_internal(
        &mut self,
        num_rows: usize,
        leaves: &[WriteLeaf],
        aborted: &AtomicBool,
    ) -> napi::Result<Vec<Bytes>> {
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }

        let backend = self
            .backend
            .as_mut()
            .ok_or_else(|| invalid_input("ParquetWriter is already closed or aborted"))?;

        let expected_leaves = backend.expected_leaf_count();
        if leaves.len() != expected_leaves {
            return Err(invalid_input(format!(
                "Leaf column count mismatch: expected {expected_leaves}, got {}",
                leaves.len()
            )));
        }

        if num_rows == 0 {
            return Ok(Vec::new());
        }

        if let Err(err) = backend.write_leaves(num_rows, leaves) {
            if !backend.is_open() || aborted.load(Ordering::Acquire) {
                self.poison();
            }
            return Err(to_napi_error(err));
        }

        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }

        self.publish_metrics();
        Ok(Vec::new())
    }

    fn flush_row_group_internal(&mut self, aborted: &AtomicBool) -> napi::Result<Vec<Bytes>> {
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        let backend = self
            .backend
            .as_mut()
            .ok_or_else(|| invalid_input("ParquetWriter is already closed or aborted"))?;
        if let Err(err) = backend.flush_row_group() {
            self.poison();
            return Err(to_napi_error(err));
        }
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        self.publish_metrics();
        Ok(Vec::new())
    }

    fn flush_internal(&mut self, aborted: &AtomicBool) -> napi::Result<Vec<Bytes>> {
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        let backend = self
            .backend
            .as_mut()
            .ok_or_else(|| invalid_input("ParquetWriter is already closed or aborted"))?;
        if let Err(err) = backend.flush() {
            self.poison();
            return Err(to_napi_error(err));
        }
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        self.publish_metrics();
        Ok(Vec::new())
    }

    fn finish_internal(&mut self, aborted: &AtomicBool) -> napi::Result<FinishOutput> {
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        let pending = {
            let mut guard = lock_unpoisoned(&self.pending_metadata);
            self.closed.store(true, Ordering::Release);
            std::mem::take(&mut *guard)
        };
        if let Some(backend) = self.backend.as_mut() {
            for (key, val) in pending {
                backend.append_metadata(key, val);
            }
        }
        self.final_metrics = self.snapshot_metrics();
        let backend = self
            .backend
            .take()
            .ok_or_else(|| invalid_input("ParquetWriter is already closed or aborted"))?;
        let out = backend.finish_into_output().map_err(|err| {
            self.publish_metrics();
            to_napi_error(err)
        })?;
        self.final_metrics = WriteMetrics {
            bytes_written: out.bytes_written,
            row_groups_written: out.num_row_groups,
            rows_written: out.num_rows,
            buffered_rows: 0,
            estimated_row_group_bytes: 0,
            memory_bytes: 0,
        };
        self.publish_metrics();
        Ok(out)
    }
}

pub struct FinishOutput {
    num_rows: u64,
    num_row_groups: usize,
    bytes_written: u64,
    chunks: Vec<Bytes>,
    buffer: Option<Vec<u8>>,
}

fn vec_to_arraybuffer<'env>(env: &'env Env, mut buf: Vec<u8>) -> napi::Result<ArrayBuffer<'env>> {
    if buf.len() >= ZERO_COPY_OUT_THRESHOLD {
        if buf.capacity() > buf.len().saturating_mul(2) {
            buf.shrink_to_fit();
        }
        ArrayBuffer::from_data(env, buf)
    } else {
        ArrayBuffer::copy_from(env, &buf)
    }
}

fn chunks_to_js<'env>(env: &'env Env, chunks: Vec<Bytes>) -> napi::Result<Array<'env>> {
    let mut arr = env.create_array(chunks.len() as u32)?;
    for (i, chunk) in chunks.into_iter().enumerate() {
        let ab = if chunk.len() >= ZERO_COPY_OUT_THRESHOLD && chunk.is_unique() {
            vec_to_arraybuffer(env, Vec::from(chunk))?
        } else {
            ArrayBuffer::copy_from(env, chunk.as_ref())?
        };
        arr.set(i as u32, ab)?;
    }

    Ok(arr)
}

fn finish_output_to_js<'env>(env: &'env Env, out: FinishOutput) -> napi::Result<Object<'env>> {
    let mut obj = Object::new(env)?;
    obj.set("numRows", out.num_rows as f64)?;
    obj.set("numRowGroups", out.num_row_groups as u32)?;
    obj.set("bytesWritten", out.bytes_written as f64)?;
    obj.set("chunks", chunks_to_js(env, out.chunks)?)?;
    match out.buffer {
        Some(buf) => obj.set("buffer", vec_to_arraybuffer(env, buf)?)?,
        None => obj.set("buffer", Null)?,
    }
    Ok(obj)
}

/// Native Parquet writer handle backing local files, in-memory buffers, and
/// streaming `ChunkedWriteSink` outputs.
#[napi]
pub struct NativeParquetWriter {
    schema: Arc<IrSchema>,
    state: Arc<Mutex<WriterState>>,
    aborted: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    metrics_snapshot: Arc<Mutex<WriteMetrics>>,
    pending_metadata: PendingMetadata,
}

impl NativeParquetWriter {
    fn from_backend(schema: Arc<IrSchema>, backend: WriterBackend) -> Self {
        let initial_metrics = backend.metrics();
        let metrics_snapshot = Arc::new(Mutex::new(initial_metrics));
        let pending_metadata = Arc::new(Mutex::new(Vec::new()));
        let closed = Arc::new(AtomicBool::new(false));

        Self {
            schema,
            state: Arc::new(Mutex::new(WriterState {
                backend: Some(backend),
                final_metrics: initial_metrics,
                metrics_snapshot: Arc::clone(&metrics_snapshot),
                pending_metadata: Arc::clone(&pending_metadata),
                closed: Arc::clone(&closed),
            })),
            aborted: Arc::new(AtomicBool::new(false)),
            closed,
            metrics_snapshot,
            pending_metadata,
        }
    }
}

#[napi]
impl NativeParquetWriter {
    /// Shreds JS column payloads on the calling thread and encodes them on a
    /// libuv worker thread, resolving to an array of newly emitted chunk
    /// `ArrayBuffer`s (empty for local file / buffer sinks).
    #[napi(ts_return_type = "Promise<ArrayBuffer[]>")]
    pub fn write_columns_async(
        &self,
        env: Env,
        num_rows: f64,
        columns: Array<'_>,
    ) -> napi::Result<AsyncTask<WriteColumnsTask>> {
        if self.aborted.load(Ordering::Acquire) {
            return Err(invalid_input("ParquetWriter was aborted"));
        }

        let num_rows = parse_usize_number("numRows", num_rows)?;
        let leaves = shred_js_columns(env, &self.schema, num_rows, &columns)?;
        Ok(AsyncTask::new(WriteColumnsTask {
            state: Arc::clone(&self.state),
            aborted: Arc::clone(&self.aborted),
            num_rows,
            leaves,
        }))
    }

    /// Synchronous column write for in-memory `writeParquetToBufferSync`.
    #[napi]
    pub fn write_columns_sync(
        &self,
        env: Env,
        num_rows: f64,
        columns: Array<'_>,
    ) -> napi::Result<()> {
        let num_rows = parse_usize_number("numRows", num_rows)?;
        let leaves = shred_js_columns(env, &self.schema, num_rows, &columns)?;

        let mut guard = lock_unpoisoned(&self.state);
        let _ = guard.write_leaves_internal(num_rows, &leaves, &self.aborted)?;
        Ok(())
    }

    #[napi(ts_return_type = "Promise<ArrayBuffer[]>")]
    pub fn flush_row_group_async(&self) -> AsyncTask<FlushTask> {
        AsyncTask::new(FlushTask {
            state: Arc::clone(&self.state),
            aborted: Arc::clone(&self.aborted),
            row_group: true,
        })
    }

    #[napi(ts_return_type = "Promise<ArrayBuffer[]>")]
    pub fn flush_async(&self) -> AsyncTask<FlushTask> {
        AsyncTask::new(FlushTask {
            state: Arc::clone(&self.state),
            aborted: Arc::clone(&self.aborted),
            row_group: false,
        })
    }

    #[napi]
    pub fn append_metadata(
        &self,
        key: String,
        value: Option<Either<String, Null>>,
    ) -> napi::Result<()> {
        if self.aborted.load(Ordering::Acquire) {
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        if self.closed.load(Ordering::Acquire) {
            return Err(invalid_input("ParquetWriter is already closed or aborted"));
        }

        let val = match value {
            Some(Either::A(s)) => Some(s),
            Some(Either::B(_)) | None => None,
        };

        if let Ok(mut guard) = self.state.try_lock() {
            guard.drain_pending_metadata();
            let backend = guard
                .backend
                .as_mut()
                .ok_or_else(|| invalid_input("ParquetWriter is already closed or aborted"))?;
            backend.append_metadata(key, val);
            return Ok(());
        }
        // Do not block the JS event loop while an async write/flush holds the
        // writer mutex; finish_internal drains this queue before emitting the footer.
        let mut pending = lock_unpoisoned(&self.pending_metadata);
        if self.aborted.load(Ordering::Acquire) {
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        if self.closed.load(Ordering::Acquire) {
            return Err(invalid_input("ParquetWriter is already closed or aborted"));
        }
        pending.push((key, val));
        Ok(())
    }

    #[napi]
    pub fn is_usable(&self) -> bool {
        !self.aborted.load(Ordering::Acquire) && !self.closed.load(Ordering::Acquire)
    }

    #[napi]
    pub fn metrics(&self) -> NativeWriteMetrics {
        let snapshot = match self.state.try_lock() {
            Ok(guard) => guard.snapshot_metrics(),
            Err(_) => *lock_unpoisoned(&self.metrics_snapshot),
        };
        NativeWriteMetrics::from(snapshot)
    }

    #[napi(ts_return_type = "Promise<unknown>")]
    pub fn finish_async(&self) -> AsyncTask<FinishTask> {
        AsyncTask::new(FinishTask {
            state: Arc::clone(&self.state),
            aborted: Arc::clone(&self.aborted),
        })
    }

    #[napi]
    pub fn finish_sync<'env>(&self, env: &'env Env) -> napi::Result<Object<'env>> {
        let mut guard = lock_unpoisoned(&self.state);
        let out = guard.finish_internal(&self.aborted)?;
        finish_output_to_js(env, out)
    }

    /// Marks the writer aborted immediately without blocking the JS event loop.
    /// If the writer mutex is idle, drops the backend right away; otherwise the
    /// active libuv worker observes the atomic flag and drops it upon exit.
    #[napi]
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        if let Ok(mut guard) = self.state.try_lock() {
            guard.poison();
        }
    }
}

pub struct WriteColumnsTask {
    state: Arc<Mutex<WriterState>>,
    aborted: Arc<AtomicBool>,
    num_rows: usize,
    leaves: Vec<WriteLeaf>,
}

impl<'task> ScopedTask<'task> for WriteColumnsTask {
    type Output = Vec<Bytes>;
    type JsValue = Array<'task>;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let leaves = std::mem::take(&mut self.leaves);
        let mut guard = lock_unpoisoned(&self.state);
        guard.write_leaves_internal(self.num_rows, &leaves, &self.aborted)
    }

    fn resolve(&mut self, env: &'task Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        chunks_to_js(env, output)
    }
}

pub struct FlushTask {
    state: Arc<Mutex<WriterState>>,
    aborted: Arc<AtomicBool>,
    row_group: bool,
}

impl<'task> ScopedTask<'task> for FlushTask {
    type Output = Vec<Bytes>;
    type JsValue = Array<'task>;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let mut guard = lock_unpoisoned(&self.state);
        if self.row_group {
            guard.flush_row_group_internal(&self.aborted)
        } else {
            guard.flush_internal(&self.aborted)
        }
    }

    fn resolve(&mut self, env: &'task Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        chunks_to_js(env, output)
    }
}

pub struct FinishTask {
    state: Arc<Mutex<WriterState>>,
    aborted: Arc<AtomicBool>,
}

impl<'task> ScopedTask<'task> for FinishTask {
    type Output = FinishOutput;
    type JsValue = Object<'task>;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let mut guard = lock_unpoisoned(&self.state);
        guard.finish_internal(&self.aborted)
    }

    fn resolve(&mut self, env: &'task Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        finish_output_to_js(env, output)
    }
}

#[napi]
pub fn create_buffer_writer(
    schema: Object<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<NativeParquetWriter> {
    let ir_schema = Arc::new(parse_ir_schema(&schema)?);
    let parsed = parse_write_options(options, &ir_schema)?;
    let writer = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&ir_schema), parsed.write)
        .map_err(to_napi_error)?;

    Ok(NativeParquetWriter::from_backend(
        ir_schema,
        WriterBackend::Buffer(writer),
    ))
}
