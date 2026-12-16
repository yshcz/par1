//! Asynchronous byte-sink abstraction for [`AsyncParquetWriter`](crate::AsyncParquetWriter).
//!
//! [`AsyncWriteSink`] and [`WriteFuture`] are defined in `par1-io` and
//! re-exported here.

pub use par1_io::{AsyncWriteSink, WriteFuture};
