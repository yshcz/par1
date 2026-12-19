//! Synchronous and asynchronous storage drivers ([`ParquetReader`] and
//! [`AsyncParquetReader`]) over [`ReadAt`](crate::ReadAt) and
//! [`AsyncReadAt`](crate::AsyncReadAt) sources.
//!
//! Both drivers own a pull-driven [`ParquetScan`](crate::ParquetScan) and
//! execute its logical [`IoRequest`](crate::IoRequest)s through
//! [`IoScheduler`](crate::IoScheduler).
//!
//! # Construction paths
//!
//! - [`ParquetReader::open`] / [`AsyncParquetReader::open`]: reads
//!   every column of every row with default [`OpenOptions`](crate::OpenOptions)
//!   and [`ScanOptions`](crate::ScanOptions).
//! - [`ParquetReader::open_with`] / [`AsyncParquetReader::open_with`]:
//!   opens with default [`OpenOptions`](crate::OpenOptions) and applies custom
//!   [`ScanOptions`](crate::ScanOptions) (including any
//!   [`ScanOptions::with_io_hints`](crate::ScanOptions::with_io_hints) override).
//! - [`ParquetFile::open`](crate::ParquetFile::open) /
//!   [`ParquetFile::open_async`](crate::ParquetFile::open_async) followed by
//!   [`ParquetFile::scan`](crate::ParquetFile::scan) and
//!   [`ParquetScan::into_reader`](crate::ParquetScan::into_reader) /
//!   [`ParquetScan::into_async_reader`](crate::ParquetScan::into_async_reader):
//!   customizes [`OpenOptions`](crate::OpenOptions) and reuses one opened
//!   [`ParquetFile`](crate::ParquetFile) across concurrent scans.
//!
//! # Buffer reuse
//!
//! Iterating [`ParquetReader`] or calling
//! [`AsyncParquetReader::next_batch`] returns owned batches. In a streaming
//! loop that consumes one batch at a time, pass an `Option<IrBatch>` slot to
//! [`ParquetReader::next_batch_into`] or
//! [`AsyncParquetReader::next_batch_into`] (or return finished batches via
//! `recycle_batch`) so uniquely owned column allocations are reused across
//! batches.

mod asynchronous;
mod blocking;
mod dispatch;
#[cfg(test)]
mod tests;

pub use asynchronous::AsyncParquetReader;
pub use blocking::ParquetReader;
