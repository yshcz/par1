//! Asynchronous byte-sink abstraction for [`AsyncParquetWriter`](crate::AsyncParquetWriter).
//!
//! [`AsyncWriteSink`] is runtime-agnostic and dyn-compatible, using only `std`
//! futures and [`bytes::Bytes`] so implementations (such as object-store
//! multipart uploaders or OpenDAL writers) can accept owned buffers without
//! extra copies or poll-based state machines.

use std::future::{Future, ready};
use std::io;
use std::pin::Pin;

use bytes::Bytes;

/// The future of an [`AsyncWriteSink`] operation: boxed, `Send`, and borrowing
/// the sink for `'a` so `&mut self` sinks remain dyn-compatible without runtime
/// coupling.
pub type WriteFuture<'a, T = ()> = Pin<Box<dyn Future<Output = io::Result<T>> + Send + 'a>>;

/// A sequential, asynchronous byte sink.
///
/// Only [`Self::write`] and [`Self::complete`] are required; [`Self::flush`]
/// and [`Self::abort`] default to no-ops. No blanket implementation for third-
/// party async-write traits is provided, keeping forwarding implementations for
/// `&mut W` and [`Box<W>`] coherent and `par1-writer` free of runtime
/// dependencies.
///
/// Dyn-compatible. Implemented for [`Vec<u8>`], `&mut W`, and [`Box<W>`].
pub trait AsyncWriteSink: Send {
    /// Appends `buf` to the sink in order.
    ///
    /// Implementations may buffer bytes, dispatch background uploads (such as
    /// multipart upload parts), and apply backpressure before resolving.
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()>;

    /// Flushes any remaining buffered bytes and commits or publishes the output
    /// (for example, completing a multipart upload).
    ///
    /// Takes `&mut self` rather than `self` so callers can inspect sink state
    /// afterwards via
    /// [`AsyncParquetWriter::finish_into_inner`](crate::AsyncParquetWriter::finish_into_inner)
    /// (such as an object store `PutResult` ETag).
    fn complete(&mut self) -> WriteFuture<'_, ()>;

    /// Flushes buffered bytes or awaits in-flight uploads without committing or
    /// publishing the output. Defaults to a no-op.
    fn flush(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }

    /// Aborts an incomplete write and discards staged remote state (for
    /// example, aborting an in-progress multipart upload). Defaults to a no-op.
    ///
    /// Must remain safe to call after a prior [`Self::write`], [`Self::flush`],
    /// or [`Self::complete`] error.
    fn abort(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }
}

impl AsyncWriteSink for Vec<u8> {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        self.extend_from_slice(&buf);
        Box::pin(ready(Ok(())))
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }
}

impl<W: AsyncWriteSink + ?Sized> AsyncWriteSink for &mut W {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        (**self).write(buf)
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        (**self).complete()
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        (**self).flush()
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        (**self).abort()
    }
}

impl<W: AsyncWriteSink + ?Sized> AsyncWriteSink for Box<W> {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        (**self).write(buf)
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        (**self).complete()
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        (**self).flush()
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        (**self).abort()
    }
}
