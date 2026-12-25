use std::fs::File;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use napi::bindgen_prelude::{Array, ArrayBuffer, AsyncTask, Either, Null, Object};
use napi::{Env, ScopedTask};
use napi_derive::napi;
use par1_bridge::ChunkedWriteSink;
use par1_bridge::ir::schema::IrSchema;
use par1_bridge::writer::{ColumnEncoder, EncodedChunk, ParquetWriter, WriteLeaf, WriteMetrics};

use crate::error::{invalid_input, to_napi_error};
use crate::lock_unpoisoned;
use crate::schema::{parse_ir_schema, parse_usize_number};
use crate::writer::input::shred_js_columns;
use crate::writer::options::parse_write_options;

/// Threshold above which uniquely owned output buffers cross N-API zero-copy
/// via `ArrayBuffer::from_data`; smaller buffers copy into a finalizer-free V8
/// `ArrayBuffer`.
const ZERO_COPY_OUT_THRESHOLD: usize = 16 * 1024;

/// Minimum rows in a parallel batch slice before spawning extra OS worker
/// threads via `std::thread::scope`.
const PARALLEL_MIN_ROWS: usize = 256;

/// Thin `Write` adapter over `File` counting exact bytes written without adding
/// a redundant `BufWriter` layer on top of `FileFramer`'s internal gather buffer.
struct CountingFile {
    file: File,
    bytes: u64,
}

impl CountingFile {
    fn new(file: File) -> Self {
        Self { file, bytes: 0 }
    }
}

impl Write for CountingFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.file.write(buf)?;
        self.bytes = self.bytes.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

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
    File(ParquetWriter<CountingFile>),
    Buffer(ParquetWriter<Vec<u8>>),
    Chunked(ParquetWriter<ChunkedWriteSink>),
}

macro_rules! dispatch_writer {
    ($self:expr, $w:ident => $body:expr) => {
        match $self {
            Self::File($w) => $body,
            Self::Buffer($w) => $body,
            Self::Chunked($w) => $body,
        }
    };
}

impl WriterBackend {
    fn is_open(&self) -> bool {
        dispatch_writer!(self, w => w.is_open())
    }

    fn write_leaves(&mut self, num_rows: usize, leaves: &[WriteLeaf]) -> par1_bridge::Result<()> {
        dispatch_writer!(self, w => w.write_leaves(num_rows, leaves))
    }

    fn column_encoders(&self) -> par1_bridge::Result<Vec<ColumnEncoder>> {
        dispatch_writer!(self, w => w.column_encoders())
    }

    fn expected_leaf_count(&self) -> usize {
        dispatch_writer!(self, w => w.parquet_schema().num_columns())
    }

    fn write_row_group(&mut self, chunks: &mut [EncodedChunk]) -> par1_bridge::Result<()> {
        dispatch_writer!(self, w => w.write_row_group(chunks))
    }

    fn flush_row_group(&mut self) -> par1_bridge::Result<()> {
        dispatch_writer!(self, w => w.flush_row_group())
    }

    fn flush(&mut self) -> par1_bridge::Result<()> {
        dispatch_writer!(self, w => w.flush())
    }

    fn append_metadata(&mut self, key: String, value: Option<String>) {
        dispatch_writer!(self, w => w.append_metadata(key, value))
    }

    fn metrics(&self) -> WriteMetrics {
        dispatch_writer!(self, w => w.metrics())
    }

    fn drain_ready_chunks(&self) -> Vec<Bytes> {
        match self {
            Self::Chunked(w) => w.inner().drain_chunks(),
            Self::File(_) | Self::Buffer(_) => Vec::new(),
        }
    }

    fn flush_and_drain_chunks(&mut self) -> par1_bridge::Result<Vec<Bytes>> {
        self.flush()?;
        Ok(match self {
            Self::Chunked(w) => w.inner().flush_chunks(),
            Self::File(_) | Self::Buffer(_) => Vec::new(),
        })
    }

    fn finish_into_output(self) -> par1_bridge::Result<FinishOutput> {
        match self {
            Self::File(w) => {
                let (meta, mut out) = w.finish_into_inner()?;
                out.flush()?;
                Ok(FinishOutput {
                    num_rows: meta.num_rows() as u64,
                    num_row_groups: meta.num_row_groups(),
                    bytes_written: out.bytes,
                    chunks: Vec::new(),
                    buffer: None,
                })
            }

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

            Self::Chunked(w) => {
                let (meta, sink) = w.finish_into_inner()?;
                let chunks = sink.flush_chunks();
                let bytes_written = sink.total_bytes_written();
                Ok(FinishOutput {
                    num_rows: meta.num_rows() as u64,
                    num_row_groups: meta.num_row_groups(),
                    bytes_written,
                    chunks,
                    buffer: None,
                })
            }
        }
    }
}

type PendingMetadata = Arc<Mutex<Vec<(String, Option<String>)>>>;

struct WriterState {
    backend: Option<WriterBackend>,
    parallel_columns: bool,
    parallel_encoders: Option<Vec<ColumnEncoder>>,
    parallel_buffered_rows: usize,
    max_row_group_rows: Option<usize>,
    max_row_group_bytes: Option<usize>,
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
        self.parallel_encoders = None;
        self.parallel_buffered_rows = 0;
        self.backend = None;
        self.closed.store(true, Ordering::Release);
        lock_unpoisoned(&self.pending_metadata).clear();
        self.publish_metrics();
    }

    fn snapshot_metrics(&self) -> WriteMetrics {
        let Some(backend) = self.backend.as_ref() else {
            return self.final_metrics;
        };

        let mut m = backend.metrics();
        if let Some(encoders) = self.parallel_encoders.as_ref() {
            let est: usize = encoders
                .iter()
                .map(ColumnEncoder::estimated_chunk_size)
                .sum();
            m.buffered_rows = self.parallel_buffered_rows;
            m.estimated_row_group_bytes = if self.parallel_buffered_rows > 0 {
                est
            } else {
                0
            };
            m.memory_bytes = m.memory_bytes.saturating_add(est);
        }
        m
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

        if !self.parallel_columns || leaves.len() <= 1 {
            let res = backend.write_leaves(num_rows, leaves);
            if let Err(err) = res {
                // Pre-write validation errors leave `ParquetWriter` open and
                // unchanged; only poison when encoding/I/O failed or aborted.
                if !backend.is_open() || aborted.load(Ordering::Acquire) {
                    self.poison();
                }
                return Err(to_napi_error(err));
            }

            if aborted.load(Ordering::Acquire) {
                self.poison();
                return Err(invalid_input("ParquetWriter was aborted"));
            }

            let chunks = backend.drain_ready_chunks();
            self.publish_metrics();
            return Ok(chunks);
        }

        // Initialize parallel encoders lazily on first non-empty write.
        if self.parallel_encoders.is_none() {
            let encoders = backend.column_encoders().map_err(to_napi_error)?;
            self.parallel_encoders = Some(encoders);
        }

        // Validate every leaf once before splitting across row groups so
        // pre-write validation errors (such as decimal precision overflow)
        // reject the batch without mutating encoder state or poisoning the
        // writer, matching sequential `write_leaves()`.
        if let Some(encoders) = self.parallel_encoders.as_mut() {
            for (enc, leaf) in encoders.iter_mut().zip(leaves.iter()) {
                if let Err(err) = enc.check_leaf(leaf) {
                    if aborted.load(Ordering::Acquire) {
                        self.poison();
                    }
                    return Err(to_napi_error(err));
                }
            }
        }

        let mut start = 0usize;
        while start < num_rows {
            if aborted.load(Ordering::Acquire) {
                self.poison();
                return Err(invalid_input("ParquetWriter was aborted"));
            }
            let remaining = num_rows - start;
            let mut take = remaining;

            if let Some(max_r) = self.max_row_group_rows {
                if self.parallel_buffered_rows >= max_r {
                    self.flush_parallel_row_group()?;
                }
                take = take.min(max_r.saturating_sub(self.parallel_buffered_rows).max(1));
            }

            if let Some(max_b) = self.max_row_group_bytes {
                let est_bytes: usize = self.parallel_encoders.as_ref().map_or(0, |encs| {
                    encs.iter().map(ColumnEncoder::estimated_chunk_size).sum()
                });
                match est_bytes.checked_div(self.parallel_buffered_rows) {
                    None => take = take.min(1),
                    Some(_) if est_bytes >= max_b => {
                        self.flush_parallel_row_group()?;
                        continue;
                    }
                    Some(0) => {
                        take = take.min(self.parallel_buffered_rows.max(1).min(max_b - est_bytes));
                    }
                    Some(avg) => {
                        let fit = (max_b - est_bytes) / avg;
                        if fit == 0 {
                            self.flush_parallel_row_group()?;
                            continue;
                        }
                        take = take.min(fit);
                    }
                }
            }

            let end = start + take;

            let encoders = self
                .parallel_encoders
                .as_mut()
                .expect("encoders initialized");
            let write_result = encode_slice_parallel(encoders, leaves, start, end);
            if let Err(err) = write_result {
                self.poison();
                return Err(to_napi_error(err));
            }

            self.parallel_buffered_rows = self.parallel_buffered_rows.saturating_add(take);
            start = end;

            let est_bytes: usize = encoders
                .iter()
                .map(ColumnEncoder::estimated_chunk_size)
                .sum();
            let hit_rows = self
                .max_row_group_rows
                .is_some_and(|max_r| self.parallel_buffered_rows >= max_r);
            let hit_bytes = self
                .max_row_group_bytes
                .is_some_and(|max_b| est_bytes >= max_b);
            if hit_rows || hit_bytes {
                self.flush_parallel_row_group()?;
            }
        }

        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }

        let chunks = self
            .backend
            .as_ref()
            .map_or_else(Vec::new, WriterBackend::drain_ready_chunks);
        self.publish_metrics();
        Ok(chunks)
    }

    fn flush_parallel_row_group(&mut self) -> napi::Result<()> {
        if self.parallel_buffered_rows == 0 {
            return Ok(());
        }
        let Some(encoders) = self.parallel_encoders.as_mut() else {
            return Ok(());
        };

        let chunks_res = finish_chunks_parallel(encoders);
        let mut chunks = match chunks_res {
            Ok(c) => c,
            Err(err) => {
                self.poison();
                return Err(to_napi_error(err));
            }
        };

        let Some(backend) = self.backend.as_mut() else {
            self.poison();
            return Err(invalid_input("ParquetWriter is already closed or aborted"));
        };
        let write_rg_res = backend.write_row_group(&mut chunks);
        for (enc, chunk) in encoders.iter_mut().zip(chunks) {
            enc.recycle(chunk);
        }
        self.parallel_buffered_rows = 0;

        if let Err(err) = write_rg_res {
            self.poison();
            return Err(to_napi_error(err));
        }

        Ok(())
    }

    fn flush_row_group_internal(&mut self, aborted: &AtomicBool) -> napi::Result<Vec<Bytes>> {
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }

        if self.parallel_columns && self.parallel_buffered_rows > 0 {
            self.flush_parallel_row_group()?;
            if aborted.load(Ordering::Acquire) {
                self.poison();
                return Err(invalid_input("ParquetWriter was aborted"));
            }

            let backend = self
                .backend
                .as_mut()
                .ok_or_else(|| invalid_input("ParquetWriter is already closed or aborted"))?;
            let chunks = backend.flush_and_drain_chunks().map_err(|err| {
                self.poison();
                to_napi_error(err)
            })?;

            if aborted.load(Ordering::Acquire) {
                self.poison();
                return Err(invalid_input("ParquetWriter was aborted"));
            }
            self.publish_metrics();
            return Ok(chunks);
        }

        let backend = self
            .backend
            .as_mut()
            .ok_or_else(|| invalid_input("ParquetWriter is already closed or aborted"))?;
        if let Err(err) = backend.flush_row_group() {
            self.poison();
            return Err(to_napi_error(err));
        }
        let chunks = backend.flush_and_drain_chunks().map_err(|err| {
            self.poison();
            to_napi_error(err)
        })?;

        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        self.publish_metrics();
        Ok(chunks)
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
        let chunks = backend.flush_and_drain_chunks().map_err(|err| {
            self.poison();
            to_napi_error(err)
        })?;

        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }
        self.publish_metrics();
        Ok(chunks)
    }

    fn finish_internal(&mut self, aborted: &AtomicBool) -> napi::Result<FinishOutput> {
        if aborted.load(Ordering::Acquire) {
            self.poison();
            return Err(invalid_input("ParquetWriter was aborted"));
        }

        if self.parallel_columns && self.parallel_buffered_rows > 0 {
            self.flush_parallel_row_group()?;
        }

        // Atomically close pending_metadata acceptance before draining so a
        // concurrent append_metadata() either lands in the footer or observes
        // `closed == true` and fails instead of being silently dropped.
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
        self.parallel_encoders = None;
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

fn encode_slice_parallel(
    encoders: &mut [ColumnEncoder],
    leaves: &[WriteLeaf],
    start: usize,
    end: usize,
) -> par1_bridge::Result<()> {
    let take = end - start;
    let total = encoders.len();
    if take < PARALLEL_MIN_ROWS || total <= 1 {
        for (enc, leaf) in encoders.iter_mut().zip(leaves.iter()) {
            enc.write_slice(leaf, start..end)?;
        }
        return Ok(());
    }

    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(total)
        .max(1);
    let group_size = total.div_ceil(workers);

    std::thread::scope(|s| {
        let mut enc_chunks = encoders.chunks_mut(group_size);
        let mut leaf_chunks = leaves.chunks(group_size);
        let first_enc = enc_chunks.next();
        let first_leaf = leaf_chunks.next();

        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for (ec, lc) in enc_chunks.zip(leaf_chunks) {
            handles.push(s.spawn(move || -> par1_bridge::Result<()> {
                for (enc, leaf) in ec.iter_mut().zip(lc.iter()) {
                    enc.write_slice(leaf, start..end)?;
                }
                Ok(())
            }));
        }

        // Execute the first group on the calling worker thread (`workers - 1` spawns).
        let mut first_res = Ok(());
        if let (Some(ec), Some(lc)) = (first_enc, first_leaf) {
            for (enc, leaf) in ec.iter_mut().zip(lc.iter()) {
                if let Err(err) = enc.write_slice(leaf, start..end) {
                    first_res = Err(err);
                    break;
                }
            }
        }

        let mut final_res = first_res;
        for h in handles {
            let res = h.join().expect("parallel column encoder thread panicked");
            if final_res.is_ok() && res.is_err() {
                final_res = res;
            }
        }
        final_res
    })
}

fn finish_chunks_parallel(
    encoders: &mut [ColumnEncoder],
) -> par1_bridge::Result<Vec<EncodedChunk>> {
    let total = encoders.len();
    if total <= 1 {
        let mut out = Vec::with_capacity(total);
        for enc in encoders.iter_mut() {
            out.push(enc.finish_chunk()?);
        }
        return Ok(out);
    }

    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(total)
        .max(1);
    let group_size = total.div_ceil(workers);

    std::thread::scope(|s| {
        let mut enc_chunks = encoders.chunks_mut(group_size);
        let first_enc = enc_chunks.next();

        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for ec in enc_chunks {
            handles.push(s.spawn(move || -> par1_bridge::Result<Vec<EncodedChunk>> {
                let mut out = Vec::with_capacity(ec.len());
                for enc in ec.iter_mut() {
                    out.push(enc.finish_chunk()?);
                }
                Ok(out)
            }));
        }

        let mut first_out: par1_bridge::Result<Vec<EncodedChunk>> = Ok(Vec::new());
        if let Some(ec) = first_enc {
            let mut out = Vec::with_capacity(ec.len());
            for enc in ec.iter_mut() {
                match enc.finish_chunk() {
                    Ok(chunk) => out.push(chunk),
                    Err(err) => {
                        first_out = Err(err);
                        break;
                    }
                }
            }
            if first_out.is_ok() {
                first_out = Ok(out);
            }
        }

        let mut all = Vec::with_capacity(total);
        let mut err_seen = None;
        match first_out {
            Ok(v) => all.extend(v),
            Err(e) => err_seen = Some(e),
        }

        for h in handles {
            match h.join().expect("parallel finish_chunk thread panicked") {
                Ok(v) if err_seen.is_none() => all.extend(v),
                Ok(_) => {}
                Err(e) if err_seen.is_none() => err_seen = Some(e),
                Err(_) => {}
            }
        }

        match err_seen {
            Some(e) => Err(e),
            None => Ok(all),
        }
    })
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
    fn from_backend(
        schema: Arc<IrSchema>,
        backend: WriterBackend,
        parallel_columns: bool,
        max_row_group_rows: Option<usize>,
        max_row_group_bytes: Option<usize>,
    ) -> Self {
        let initial_metrics = backend.metrics();
        let metrics_snapshot = Arc::new(Mutex::new(initial_metrics));
        let pending_metadata = Arc::new(Mutex::new(Vec::new()));
        let closed = Arc::new(AtomicBool::new(false));

        Self {
            schema,
            state: Arc::new(Mutex::new(WriterState {
                backend: Some(backend),
                parallel_columns,
                parallel_encoders: None,
                parallel_buffered_rows: 0,
                max_row_group_rows,
                max_row_group_bytes,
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

pub struct CreateFileWriterTask {
    path: String,
    schema: Arc<IrSchema>,
    options: par1_bridge::writer::WriteOptions,
    parallel_columns: bool,
}

impl napi::Task for CreateFileWriterTask {
    type Output = NativeParquetWriter;
    type JsValue = NativeParquetWriter;

    fn compute(&mut self) -> napi::Result<Self::Output> {
        let file = File::create(&self.path).map_err(to_napi_error)?;
        let max_row_group_rows = self.options.max_row_group_rows();
        let max_row_group_bytes = self.options.max_row_group_bytes();
        let writer = ParquetWriter::try_new_with(
            CountingFile::new(file),
            Arc::clone(&self.schema),
            self.options.clone(),
        )
        .map_err(to_napi_error)?;

        Ok(NativeParquetWriter::from_backend(
            Arc::clone(&self.schema),
            WriterBackend::File(writer),
            self.parallel_columns,
            max_row_group_rows,
            max_row_group_bytes,
        ))
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> napi::Result<Self::JsValue> {
        Ok(output)
    }
}

#[napi]
pub fn create_file_writer(
    path: String,
    schema: Object<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<AsyncTask<CreateFileWriterTask>> {
    let ir_schema = Arc::new(parse_ir_schema(&schema)?);
    let parsed = parse_write_options(options, &ir_schema)?;
    // Validate schema, options, and codec support before opening/truncating the
    // target file so rejected configurations never clobber an existing file.
    let _ = ParquetWriter::try_new_with(
        std::io::sink(),
        Arc::clone(&ir_schema),
        parsed.write.clone(),
    )
    .map_err(to_napi_error)?;

    Ok(AsyncTask::new(CreateFileWriterTask {
        path,
        schema: ir_schema,
        options: parsed.write,
        parallel_columns: parsed.parallel_columns,
    }))
}

#[napi]
pub fn create_buffer_writer(
    schema: Object<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<NativeParquetWriter> {
    let ir_schema = Arc::new(parse_ir_schema(&schema)?);
    let parsed = parse_write_options(options, &ir_schema)?;
    let max_row_group_rows = parsed.write.max_row_group_rows();
    let max_row_group_bytes = parsed.write.max_row_group_bytes();
    let writer = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&ir_schema), parsed.write)
        .map_err(to_napi_error)?;

    Ok(NativeParquetWriter::from_backend(
        ir_schema,
        WriterBackend::Buffer(writer),
        parsed.parallel_columns,
        max_row_group_rows,
        max_row_group_bytes,
    ))
}

#[napi]
pub fn create_chunked_writer(
    schema: Object<'_>,
    options: Option<Object<'_>>,
) -> napi::Result<NativeParquetWriter> {
    let ir_schema = Arc::new(parse_ir_schema(&schema)?);
    let parsed = parse_write_options(options, &ir_schema)?;
    let max_row_group_rows = parsed.write.max_row_group_rows();
    let max_row_group_bytes = parsed.write.max_row_group_bytes();
    let sink = ChunkedWriteSink::with_chunk_size(parsed.chunk_bytes);
    let writer = ParquetWriter::try_new_with(sink, Arc::clone(&ir_schema), parsed.write)
        .map_err(to_napi_error)?;

    Ok(NativeParquetWriter::from_backend(
        ir_schema,
        WriterBackend::Chunked(writer),
        parsed.parallel_columns,
        max_row_group_rows,
        max_row_group_bytes,
    ))
}
