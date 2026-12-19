//! Default [`object_store`] backend for `par1`'s asynchronous I/O traits.
//!
//! `par1`'s async readers and writers do not depend on a specific storage SDK
//! or async runtime. Instead, they talk to storage through two traits in
//! `par1-io`: [`AsyncReadAt`](par1_io::AsyncReadAt) for positioned range reads
//! and [`AsyncWriteSink`](par1_io::AsyncWriteSink) for sequential byte uploads.
//! This crate implements both traits over [`object_store::ObjectStore`], so the
//! same adapters work across native batches (`par1-reader` / `par1-writer`),
//! typed Rust rows (`par1-row`), and Arrow record batches (`par1-arrow`), on
//! any `object_store` backend (S3, GCS, Azure, HTTP, local filesystem, or
//! in-memory) and any async executor.
//!
//! Custom storage clients or specialized request policies can implement
//! [`AsyncReadAt`](par1_io::AsyncReadAt) and
//! [`AsyncWriteSink`](par1_io::AsyncWriteSink) directly instead.
//!
//! # Architecture
//!
//! ```text
//! AsyncParquetReader / AsyncRowReader / par1-arrow
//!     │  AsyncReadAt (footer suffix + scheduled byte ranges)
//!     ▼
//! ObjectStoreReader ──► Arc<dyn ObjectStore> + Path
//!                       ▲
//! ObjectStoreWriter ────┘
//!     ▲  AsyncWriteSink (buffered put or multipart upload)
//!     │
//! AsyncParquetWriter / AsyncRowWriter / par1-arrow
//! ```
//!
//! A single [`Arc<dyn ObjectStore>`](object_store::ObjectStore) instance can
//! be shared across reads and writes by pairing it with an object
//! [`Path`](object_store::path::Path) per operation. Constructing either
//! adapter performs no I/O.
//!
//! - **Reading ([`ObjectStoreReader`]).** Stateless and cheap to clone
//!   (`Clone + Send + Sync`), so one reader can be shared across concurrent
//!   reads of the same object. It advertises
//!   [`IoHints::REMOTE`](par1_io::IoHints::REMOTE) so `par1`'s read scheduler
//!   coalesces nearby ranges, splits large fetches, and caps in-flight
//!   concurrency instead of issuing tiny per-page requests. Opening an object
//!   of unknown size fetches both its length and footer in a single suffix
//!   request. When an [`ObjectMeta`](object_store::ObjectMeta) is already known
//!   (for example from [`ObjectStore::list`](object_store::ObjectStore::list)),
//!   [`ObjectStoreReader::from_meta`] avoids that suffix guess;
//!   [`ObjectStoreReader::with_if_match`] and
//!   [`ObjectStoreReader::with_version`] pin reads to a specific object
//!   version.
//! - **Writing ([`ObjectStoreWriter`]).** Stateful and single-use (`Send`, not
//!   `Clone`): create a fresh writer for each output object. Files up to
//!   `part_size` (default [`DEFAULT_PART_SIZE`], 10 MiB) stay buffered and
//!   publish in one `put_opts` call on completion. Larger writes switch to a
//!   multipart upload with fixed-size non-final parts and up to
//!   `max_concurrency` (default [`DEFAULT_MAX_CONCURRENCY`], 8) concurrent part
//!   uploads polled inside the sink futures without spawning background tasks.
//!   After `finish_into_inner`, inspect [`ObjectStoreWriter::put_result`] for
//!   the published ETag or version; after an error or cancellation, call
//!   `abort` to discard staged parts.
//!
//! # Example
//!
//! Write a Parquet object to an in-memory store, pin the follow-up read to the
//! published ETag, and stream the rows back. The same [`ObjectStoreWriter`]
//! and [`ObjectStoreReader`] plug directly into `par1-arrow` and `par1-row`
//! async drivers, or into `ParquetFile::open_async` when reusing parsed
//! metadata across scans.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # {
//! use std::sync::Arc;
//!
//! use par1_ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
//! use par1_object_store::object_store::{ObjectStore, memory::InMemory, path::Path};
//! use par1_object_store::{ObjectStoreReader, ObjectStoreWriter};
//! use par1_reader::AsyncParquetReader;
//! use par1_writer::AsyncParquetWriter;
//!
//! async fn round_trip() -> Result<(), Box<dyn std::error::Error>> {
//!     let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
//!     let path = Path::from("events/part-000.parquet");
//!
//!     let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
//!     let ids = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2, 3]), 0, 3, None)?;
//!     let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids], 3)?;
//!
//!     // Upload through AsyncWriteSink and inspect the published object metadata.
//!     let sink = ObjectStoreWriter::new(Arc::clone(&store), path.clone());
//!     let mut writer = AsyncParquetWriter::try_new(sink, schema)?;
//!     writer.write(&batch).await?;
//!     let (metadata, sink) = writer.finish_into_inner().await?;
//!     assert_eq!(metadata.num_rows(), 3);
//!
//!     // Read back through AsyncReadAt, pinning the ETag when present.
//!     let mut source = ObjectStoreReader::new(store, path);
//!     if let Some(etag) = sink.put_result().and_then(|r| r.e_tag.as_deref()) {
//!         source = source.with_if_match(etag);
//!     }
//!     let mut reader = AsyncParquetReader::open(source).await?;
//!     let mut rows = 0;
//!     while let Some(batch) = reader.next_batch().await? {
//!         rows += batch.num_rows();
//!     }
//!     assert_eq!(rows, 3);
//!     Ok(())
//! }
//! # let mut future = std::pin::pin!(round_trip());
//! # let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
//! # match future.as_mut().poll(&mut cx) {
//! #     std::task::Poll::Ready(result) => result.unwrap(),
//! #     std::task::Poll::Pending => panic!("in-memory object store should be immediately ready"),
//! # }
//! # }
//! ```
//!
//! # Errors
//!
//! Because `AsyncReadAt` and `AsyncWriteSink` report [`std::io::Error`], both
//! adapters wrap every [`object_store::Error`] in an `io::Error` while
//! preserving the original value as the inner source—use
//! [`std::io::Error::get_ref`] and `downcast_ref::<object_store::Error>()` to
//! inspect it. Common variants map to standard [`std::io::ErrorKind`] values:
//! `NotFound`, `AlreadyExists`, `PermissionDenied` (for both
//! `PermissionDenied` and `Unauthenticated`), `InvalidInput` (for
//! `InvalidPath` and `UnknownConfigurationKey`), and `Unsupported` (for
//! `NotSupported` and `NotImplemented`); all other variants use
//! [`std::io::ErrorKind::Other`].
//!
//! # Feature flags
//!
//! No features are enabled by default (only [`object_store`] is re-exported).
//! The `reader` feature enables [`ObjectStoreReader`], `writer` enables
//! [`ObjectStoreWriter`], and `full` enables both. Neither feature pulls in
//! `par1-reader`, `par1-writer`, Arrow, or `tokio`; both depend only on
//! `par1-io` and `object_store`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(all(feature = "reader", feature = "writer")),
    allow(rustdoc::broken_intra_doc_links)
)]

pub use object_store;

#[cfg(any(feature = "reader", feature = "writer"))]
mod error;
#[cfg(feature = "reader")]
mod reader;
#[cfg(feature = "writer")]
mod writer;

#[cfg(feature = "reader")]
pub use reader::ObjectStoreReader;
#[cfg(feature = "writer")]
pub use writer::{DEFAULT_MAX_CONCURRENCY, DEFAULT_PART_SIZE, ObjectStoreWriter};

#[cfg(all(test, feature = "reader", feature = "writer"))]
const _: () = {
    const fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    const fn assert_send<T: Send>() {}

    assert_send_sync_static::<ObjectStoreReader>();
    assert_send::<ObjectStoreWriter>();
};
