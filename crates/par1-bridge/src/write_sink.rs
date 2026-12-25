//! Streaming encoded Parquet bytes to a host destination.
//!
//! A binding can encode batches on a worker thread while the host manages
//! a writable stream. [`ChunkedWriteSink`] collects the bytes that the writer
//! emits. Between batches, the binding calls
//! [`drain_chunks`](ChunkedWriteSink::drain_chunks) and forwards the completed
//! chunks in order. If the stream is slow, the binding can wait for it to
//! accept those chunks before submitting another batch.
//!
//! A batch may produce several chunks or none at all. The writer can buffer
//! rows, and the sink can hold a partial chunk. `finish_into_inner` writes
//! the Parquet footer and returns the sink. A final call to
//! [`flush_chunks`](ChunkedWriteSink::flush_chunks) includes any remaining bytes.
//!
//! # Forwarding chunks in order
//!
//! The same `send` callback delivers chunks during the write and after
//! the writer finishes.
//!
//! ```
//! # use std::sync::Arc;
//! # use par1_ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
//! use par1_bridge::writer::ParquetWriter;
//! use par1_bridge::ChunkedWriteSink;
//!
//! # fn main() -> par1_bridge::Result<()> {
//! # let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
//! # let ids = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2]), 0, 2, None)?;
//! # let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids], 2)?;
//! # let batches = [batch.clone(), batch];
//! # let mut output = Vec::new();
//! # let mut send = |chunk: bytes::Bytes| -> par1_bridge::Result<()> {
//! #     output.extend_from_slice(&chunk);
//! #     Ok(())
//! # };
//! let mut writer = ParquetWriter::try_new(ChunkedWriteSink::new(), schema)?;
//! for batch in batches {
//!     writer.write(&batch)?;
//!     for chunk in writer.inner().drain_chunks() {
//!         send(chunk)?;
//!     }
//! }
//!
//! let (_, sink) = writer.finish_into_inner()?;
//! for chunk in sink.flush_chunks() {
//!     send(chunk)?;
//! }
//! # assert_eq!(output.len() as u64, sink.total_bytes_written());
//! # assert!(output.ends_with(b"PAR1"));
//! # Ok(())
//! # }
//! ```

use std::io::{self, Write};
use std::sync::Mutex;

use bytes::{Bytes, BytesMut};

/// Default chunk emission threshold (`256 KiB`).
pub const DEFAULT_CHUNK_SIZE: usize = 256 * 1024;

/// Bytes accepted by the sink in write order.
///
/// Completed chunks precede the pending tail. Draining the queue leaves the
/// tail in place and preserves the cumulative byte count.
#[derive(Debug)]
struct ChunkState {
    chunk_size: usize,
    pending: BytesMut,
    ready: Vec<Bytes>,
    total_bytes: u64,
}

impl ChunkState {
    fn push_pending(&mut self) {
        if !self.pending.is_empty() {
            let chunk = if self.pending.len().saturating_mul(2) < self.pending.capacity() {
                let copy = Bytes::copy_from_slice(&self.pending);
                self.pending.clear();
                copy
            } else {
                std::mem::take(&mut self.pending).freeze()
            };
            self.ready.push(chunk);
        }
    }
}

/// A [`std::io::Write`] destination that makes encoded bytes available to a
/// host stream in order.
///
/// The binding can call [`Self::drain_chunks`] through `ParquetWriter::inner`
/// while the writer still owns the sink. The chunk size is a threshold.
/// A single large write can produce a larger chunk, and a flush can produce
/// a smaller one.
///
/// [`Write::flush`] makes the pending tail available to the next drain.
/// Finishing the writer also writes the footer before returning the sink.
/// The host receives the complete file after the binding forwards the last
/// chunks.
#[derive(Debug)]
pub struct ChunkedWriteSink {
    state: Mutex<ChunkState>,
}

impl Default for ChunkedWriteSink {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkedWriteSink {
    /// Creates a sink with [`DEFAULT_CHUNK_SIZE`] (`256 KiB`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_chunk_size(DEFAULT_CHUNK_SIZE)
    }

    /// Creates a sink that emits ready chunks whenever buffered bytes reach
    /// `chunk_size` (clamped to at least `1` byte).
    #[must_use]
    pub fn with_chunk_size(chunk_size: usize) -> Self {
        let chunk_size = chunk_size.max(1);
        Self {
            state: Mutex::new(ChunkState {
                chunk_size,
                pending: BytesMut::with_capacity(chunk_size.min(DEFAULT_CHUNK_SIZE)),
                ready: Vec::new(),
                total_bytes: 0,
            }),
        }
    }

    /// Drains all ready encoded chunks accumulated since the last drain.
    ///
    /// Does not flush partial bytes still buffered below `chunk_size`; call
    /// [`Self::flush_chunks`] (or `Write::flush` first) to include the trailing
    /// partial buffer.
    #[must_use]
    pub fn drain_chunks(&self) -> Vec<Bytes> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut guard.ready)
    }

    /// Flushes any buffered tail bytes held by this sink into the ready queue
    /// and drains all chunks.
    ///
    /// When wrapped inside a [`ParquetWriter`](par1_writer::ParquetWriter),
    /// call [`ParquetWriter::flush`](par1_writer::ParquetWriter::flush) or
    /// [`ParquetWriter::finish_into_inner`](par1_writer::ParquetWriter::finish_into_inner)
    /// first so any bytes still in the writer's internal gather buffer are
    /// written into this sink before draining.
    #[must_use]
    pub fn flush_chunks(&self) -> Vec<Bytes> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_pending();
        std::mem::take(&mut guard.ready)
    }

    /// Returns the total number of bytes written into this sink so far.
    #[must_use]
    pub fn total_bytes_written(&self) -> u64 {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.total_bytes
    }
}

impl Write for ChunkedWriteSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let guard = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        guard.total_bytes = guard.total_bytes.saturating_add(buf.len() as u64);

        if buf.len() >= guard.chunk_size {
            // Flush any small pending prefix without reallocating it to fit `buf`,
            // then emit `buf` directly as a standalone immutable chunk.
            guard.push_pending();
            guard.ready.push(Bytes::copy_from_slice(buf));
            return Ok(buf.len());
        }

        if guard.pending.is_empty() && guard.pending.capacity() == 0 {
            let reserve = guard.chunk_size.min(DEFAULT_CHUNK_SIZE).max(buf.len());
            guard.pending.reserve(reserve);
        }
        guard.pending.extend_from_slice(buf);
        if guard.pending.len() >= guard.chunk_size {
            guard.push_pending();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let guard = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        guard.push_pending();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::{IrField, IrSchema, IrType};
    use par1_ir::{IrBatch, IrColumn};
    use par1_writer::{ParquetWriter, WriteOptions};

    use super::*;

    #[test]
    fn streams_parquet_chunks_incrementally_and_matches_vec_output() {
        let schema = Arc::new(IrSchema::new(vec![IrField::new(
            "id",
            IrType::Int64,
            false,
        )]));
        let mut sink_writer = ParquetWriter::try_new_with(
            ChunkedWriteSink::with_chunk_size(128),
            Arc::clone(&schema),
            WriteOptions::new().with_max_row_group_rows(Some(16)),
        )
        .unwrap();
        let mut vec_writer = ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&schema),
            WriteOptions::new().with_max_row_group_rows(Some(16)),
        )
        .unwrap();

        let mut streamed = Vec::new();
        let mut mid_stream_chunks = 0usize;
        for g in 0..3i64 {
            let vals: Vec<i64> = (0..16).map(|i| g * 100 + i).collect();
            let batch = IrBatch::try_new(
                Arc::clone(&schema),
                vec![
                    IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vals), 0, 16, None)
                        .unwrap(),
                ],
                16,
            )
            .unwrap();
            sink_writer.write(&batch).unwrap();
            vec_writer.write(&batch).unwrap();
            for chunk in sink_writer.inner().drain_chunks() {
                mid_stream_chunks += 1;
                streamed.extend_from_slice(&chunk);
            }
        }
        assert!(mid_stream_chunks > 0);

        let (_meta, sink) = sink_writer.finish_into_inner().unwrap();
        let (_meta_vec, expected) = vec_writer.finish_into_inner().unwrap();
        for chunk in sink.flush_chunks() {
            streamed.extend_from_slice(&chunk);
        }

        assert_eq!(sink.total_bytes_written(), expected.len() as u64);
        assert_eq!(streamed, expected);
    }

    #[test]
    fn flushes_pending_prefix_separately_before_large_direct_write() {
        let mut sink = ChunkedWriteSink::with_chunk_size(64);
        sink.write_all(b"PAR1").unwrap();
        assert!(sink.drain_chunks().is_empty());

        let big = vec![0xABu8; 100];
        sink.write_all(&big).unwrap();
        let chunks = sink.drain_chunks();
        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(Bytes::is_unique));
        assert_eq!(chunks[0].as_ref(), b"PAR1");
        assert_eq!(chunks[1].as_ref(), big.as_slice());

        // Subsequent small writes after take still accumulate and emit uniquely owned chunks.
        sink.write_all(&[1u8; 40]).unwrap();
        assert!(sink.drain_chunks().is_empty());
        sink.write_all(&[2u8; 30]).unwrap();
        let next = sink.drain_chunks();
        assert_eq!(next.len(), 1);
        assert!(next[0].is_unique());
        assert_eq!(next[0].len(), 70);
        assert_eq!(sink.total_bytes_written(), 4 + 100 + 70);
    }
}
