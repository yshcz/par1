//! Asynchronous Parquet file framer mirroring [`crate::file::FileFramer`].
//!
//! Shares [`FramerCore`] as the single source of truth for file and failure
//! state: every `.await` on the underlying [`AsyncWriteSink`] transitions
//! [`FramerCore`] to [`State::Failed`] up front and restores [`State::Open`]
//! only after the future resolves to `Ok(())`, so I/O errors and dropped
//! futures permanently poison subsequent writes while still allowing
//! [`AsyncFileFramer::abort`].

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::Result;
use par1_format::metadata::{FileMetadata, KeyValue, PARQUET_MAGIC, RowGroupMetadata};
use par1_format::schema::SchemaDescriptor;
use par1_ir::buffer::IrBuf;

use crate::column::{ChunkSlice, EncodedChunk};
use crate::file::{DIRECT_WRITE_MIN, FramerCore, FramerOptions, GATHER_CAPACITY, State};
use crate::geospatial::GeospatialSchema;
use crate::io::AsyncWriteSink;

use super::{chunk_byte_len, chunk_close_and_len};

/// Asynchronous counterpart to [`crate::file::FileFramer`].
pub(super) struct AsyncFileFramer<W> {
    sink: AsyncGather<W>,
    core: FramerCore,
    scratch: Vec<u8>,
}

impl<W> fmt::Debug for AsyncFileFramer<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncFileFramer")
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl<W> AsyncFileFramer<W> {
    pub(super) fn state(&self) -> State {
        self.core.state()
    }

    pub(super) fn check_open(&self) -> Result<()> {
        self.core.state().check_open()
    }

    pub(super) fn schema_descr(&self) -> &Arc<SchemaDescriptor> {
        self.core.schema_descr()
    }

    pub(super) fn bytes_written(&self) -> u64 {
        self.core.bytes_written()
    }

    pub(super) fn flushed_row_groups(&self) -> &[RowGroupMetadata] {
        self.core.flushed_row_groups()
    }

    pub(super) fn open_row_group_columns(&self) -> usize {
        self.core.open_row_group_columns()
    }

    pub(super) fn abort_empty_row_group(&mut self) {
        self.core.abort_empty_row_group();
    }

    pub(super) fn mark_failed(&mut self) {
        self.core.set_failed();
    }

    pub(super) fn append_key_value_metadata(&mut self, kv: KeyValue) {
        self.core.append_key_value_metadata(kv);
    }

    pub(super) fn inner(&self) -> &W {
        &self.sink.inner
    }

    pub(super) fn into_sink(self) -> W {
        self.sink.inner
    }
}

impl<W: AsyncWriteSink> AsyncFileFramer<W> {
    pub(super) fn with_geospatial(
        sink: W,
        descr: Arc<SchemaDescriptor>,
        options: FramerOptions,
        geospatial: Option<Arc<GeospatialSchema>>,
    ) -> Self {
        Self {
            sink: AsyncGather::new(sink),
            core: FramerCore::with_geospatial(descr, options, geospatial),
            scratch: Vec::new(),
        }
    }

    pub(super) fn check_row_group_chunks(&self, chunks: &[EncodedChunk]) -> Result<()> {
        self.core
            .check_row_group_closes(chunks.iter().map(chunk_close_and_len))
    }

    pub(super) fn start_row_group(&mut self) -> Result<()> {
        self.core.start_row_group()
    }

    pub(super) fn start_row_group_with_rows(&mut self, rows: u64) -> Result<()> {
        self.core.start_row_group_with_rows(rows)
    }

    /// Validates and streams `chunk` into the open row group.
    ///
    /// Validation errors leave both `self` and `chunk` unchanged; sink I/O,
    /// future cancellation, or metadata recording errors transition
    /// [`FramerCore`] to [`State::Failed`].
    pub(super) async fn append_chunk(&mut self, chunk: &mut EncodedChunk) -> Result<()> {
        self.core.state().check_open()?;
        let len = chunk_byte_len(chunk)?;
        let close = chunk.close_result().expect("checked by chunk_byte_len");
        let shift = self.core.check_chunk(len, close)?;
        let close = chunk.take_close()?;
        let slices: Vec<ChunkSlice<'_>> = chunk.async_slices().collect();
        for slice in slices {
            match slice {
                ChunkSlice::Borrowed(buf) => self.sink.write_borrowed(&mut self.core, buf).await?,
                ChunkSlice::Shared(buf) => self.sink.write_shared(&mut self.core, buf).await?,
            }
        }
        let result = self.core.record_chunk(len, shift, close);
        if result.is_err() {
            self.core.set_failed();
        }
        result
    }

    /// Closes the open row group, emits any `AfterRowGroup` Bloom filters, and
    /// drains gathered bytes to the sink.
    pub(super) async fn close_row_group(&mut self) -> Result<()> {
        self.core.state().check_open()?;
        self.core.check_close_row_group()?;
        let mut out = std::mem::take(&mut self.scratch);
        out.clear();
        if let Err(err) = self.core.close_row_group_into(&mut out) {
            self.scratch = out;
            self.core.set_failed();
            return Err(err);
        }
        if !out.is_empty() {
            let len = out.len() as u64;
            self.sink.write_owned(&mut self.core, out).await?;
            self.core.advance_offset(len);
        } else {
            self.scratch = out;
        }
        self.sink.drain(&mut self.core).await
    }

    /// Drains gathered bytes and flushes the underlying sink.
    pub(super) async fn flush(&mut self) -> Result<()> {
        self.sink.flush(&mut self.core).await
    }

    /// Writes trailing Bloom filters, Page Indexes, and the footer, then
    /// commits the sink via [`AsyncWriteSink::complete`].
    pub(super) async fn finish(&mut self) -> Result<FileMetadata> {
        self.core.state().check_open()?;
        self.core.check_finish()?;
        let mut out = std::mem::take(&mut self.scratch);
        out.clear();
        let pending = match self.core.prepare_tail(&mut out) {
            Ok(pending) => pending,
            Err(err) => {
                self.scratch = out;
                return Err(err);
            }
        };
        let len = out.len() as u64;
        self.sink.write_owned(&mut self.core, out).await?;
        self.core.advance_offset(len);
        self.sink.complete(&mut self.core).await?;
        Ok(self.core.commit_finish(pending))
    }

    /// Clears recorded tail locations, poisons the framer, and runs a
    /// best-effort [`AsyncWriteSink::abort`].
    pub(super) async fn fail_and_abort(mut self) {
        self.core.fail_finish();
        drop(self.sink.abort(&mut self.core).await);
    }

    /// Poisons the framer and aborts the underlying sink.
    pub(super) async fn abort(mut self) -> Result<()> {
        self.sink.abort(&mut self.core).await
    }
}

/// Async short-write gather buffer using [`FramerCore`]'s state directly to
/// poison across every `.await`.
struct AsyncGather<W> {
    inner: W,
    gathered: Vec<u8>,
}

impl<W: AsyncWriteSink> AsyncGather<W> {
    fn new(inner: W) -> Self {
        let mut gathered = Vec::with_capacity(GATHER_CAPACITY);
        gathered.extend_from_slice(PARQUET_MAGIC);
        Self { inner, gathered }
    }

    async fn write_borrowed(&mut self, core: &mut FramerCore, buf: &[u8]) -> Result<()> {
        core.state().check_open()?;
        if buf.len() >= DIRECT_WRITE_MIN {
            self.drain(core).await?;
            return self.inner_write(core, Bytes::copy_from_slice(buf)).await;
        }
        self.push_short(core, buf).await
    }

    async fn write_shared(&mut self, core: &mut FramerCore, buf: &IrBuf<u8>) -> Result<()> {
        core.state().check_open()?;
        if buf.len() >= DIRECT_WRITE_MIN {
            self.drain(core).await?;
            let bytes = buf
                .as_bytes_if_bytes()
                .unwrap_or_else(|| Bytes::from_owner(buf.clone()));
            return self.inner_write(core, bytes).await;
        }
        self.push_short(core, buf.bytes()).await
    }

    async fn write_owned(&mut self, core: &mut FramerCore, buf: Vec<u8>) -> Result<()> {
        core.state().check_open()?;
        if buf.len() >= DIRECT_WRITE_MIN {
            self.drain(core).await?;
            return self.inner_write(core, Bytes::from(buf)).await;
        }
        self.push_short(core, &buf).await
    }

    async fn push_short(&mut self, core: &mut FramerCore, buf: &[u8]) -> Result<()> {
        if self.gathered.len() + buf.len() > GATHER_CAPACITY {
            self.drain(core).await?;
        }
        if self.gathered.capacity() == 0 {
            self.gathered.reserve_exact(GATHER_CAPACITY);
        }
        self.gathered.extend_from_slice(buf);
        Ok(())
    }

    async fn drain(&mut self, core: &mut FramerCore) -> Result<()> {
        if !self.gathered.is_empty() {
            // A short row group or footer can otherwise retain the entire
            // gather allocation until the object store finishes uploading.
            let buf = std::mem::take(&mut self.gathered);
            let bytes = if buf.len() < buf.capacity() / 2 {
                Bytes::from(buf.into_boxed_slice())
            } else {
                Bytes::from(buf)
            };
            self.inner_write(core, bytes).await?;
        }
        Ok(())
    }

    async fn flush(&mut self, core: &mut FramerCore) -> Result<()> {
        core.state().check_open()?;
        self.drain(core).await?;
        core.set_failed();
        self.inner.flush().await?;
        core.set_open();
        Ok(())
    }

    async fn complete(&mut self, core: &mut FramerCore) -> Result<()> {
        core.state().check_open()?;
        self.drain(core).await?;
        core.set_failed();
        self.inner.complete().await?;
        core.set_open();
        Ok(())
    }

    async fn abort(&mut self, core: &mut FramerCore) -> Result<()> {
        self.gathered.clear();
        core.set_failed();
        self.inner.abort().await?;
        Ok(())
    }

    async fn inner_write(&mut self, core: &mut FramerCore, bytes: Bytes) -> Result<()> {
        core.state().check_open()?;
        core.set_failed();
        self.inner.write(bytes).await?;
        core.set_open();
        Ok(())
    }
}
