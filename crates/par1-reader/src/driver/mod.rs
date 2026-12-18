//! Synchronous ([`ParquetReader`]) and asynchronous ([`AsyncParquetReader`])
//! I/O drivers for [`ParquetScan`](crate::ParquetScan).
//!
//! Both drivers execute [`IoRequest`](crate::IoRequest)s through
//! [`IoScheduler`](crate::IoScheduler) against a caller-supplied
//! [`ReadAt`](crate::ReadAt) or [`AsyncReadAt`](crate::AsyncReadAt) source:
//!
//! - [`ParquetReader`]: synchronous [`Iterator`] driver over any
//!   [`ReadAt`](crate::ReadAt) source (`std::fs::File`, `Bytes`, `&R`,
//!   `Arc<R>`, `Box<R>`).
//! - [`AsyncParquetReader`]: cancellation-safe `async fn` driver over any
//!   [`AsyncReadAt`](crate::AsyncReadAt) source.
//!
//! Construct drivers via `open`, `open_with`, `open_metadata` +
//! `from_metadata`, or
//! [`ParquetScan::into_reader`](crate::ParquetScan::into_reader) /
//! [`ParquetScan::into_async_reader`](crate::ParquetScan::into_async_reader).

mod asynchronous;
mod blocking;
pub(crate) mod dispatch;

#[cfg(test)]
mod tests;

pub use asynchronous::AsyncParquetReader;
pub use blocking::ParquetReader;
