//! Asynchronous byte-sink abstraction for
//! [`AsyncParquetWriter`](crate::AsyncParquetWriter).
//!
//! [`AsyncWriteSink`] and [`WriteFuture`] are defined in `par1-io` and
//! re-exported here so writers remain independent of any specific async
//! runtime.
//!
//! # Sink lifecycle
//!
//! 1. [`AsyncWriteSink::write`] receives sequential owned
//!    [`Bytes`](bytes::Bytes) buffers (already gathered for small writes).
//! 2. [`AsyncWriteSink::flush`] (optional, defaults to a no-op) drains
//!    buffered data or awaits in-flight uploads without publishing the object.
//! 3. [`AsyncWriteSink::complete`] flushes any remaining data and commits or
//!    publishes the finished file. Because it takes `&mut self`, callers can
//!    recover the sink via
//!    [`AsyncParquetWriter::finish_into_inner`](crate::AsyncParquetWriter::finish_into_inner)
//!    to inspect commit metadata (such as an object-store ETag).
//! 4. [`AsyncWriteSink::abort`] (optional, defaults to a no-op) discards
//!    staged remote state on error or explicit cancellation via
//!    [`AsyncParquetWriter::abort`](crate::AsyncParquetWriter::abort).
//!
//! Built-in implementations exist for [`Vec<u8>`], `&mut W`, and [`Box<W>`].

pub use par1_io::{AsyncWriteSink, WriteFuture};
