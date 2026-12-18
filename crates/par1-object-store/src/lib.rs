//! Read and write Parquet files asynchronously through [`object_store`].
//!
//! # Feature flags
//!
//! The default build re-exports [`object_store`]. Enable `reader` for
//! `ObjectStoreReader` (`par1_io::AsyncReadAt`), `writer` for
//! `ObjectStoreWriter` (`par1_io::AsyncWriteSink`), or `full` for both.
//!
//! # Sharing a store
//!
//! Share an [`Arc<dyn ObjectStore>`](object_store::ObjectStore) across
//! operations. Each adapter pairs the store with one [`object_store::path::Path`].
//! You can clone a reader and use it for concurrent reads of the same object.
//! Create a fresh writer for each upload. It owns the buffered bytes and
//! tracks the multipart upload until completion or abort.
//!
//! # Errors
//!
//! The adapters wrap each [`object_store::Error`] in a [`std::io::Error`].
//! Use [`std::io::Error::get_ref`] to inspect the original error. The
//! [`std::io::ErrorKind`] depends on the store error.
//!
//! - `NotFound` maps to [`std::io::ErrorKind::NotFound`].
//! - `AlreadyExists` maps to [`std::io::ErrorKind::AlreadyExists`].
//! - `PermissionDenied` and `Unauthenticated` map to
//!   [`std::io::ErrorKind::PermissionDenied`].
//! - `InvalidPath` and `UnknownConfigurationKey` map to
//!   [`std::io::ErrorKind::InvalidInput`].
//! - `NotSupported` and `NotImplemented` map to
//!   [`std::io::ErrorKind::Unsupported`].
//! - All other variants map to [`std::io::ErrorKind::Other`].
//!
//! # Example
//!
//! This round trip uses `full`, an in-memory store, and the native reader
//! and writer from `par1-reader` and `par1-writer`.
//!
//! ```no_run
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use object_store::memory::InMemory;
//! use object_store::path::Path;
//! use par1_ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
//! use par1_object_store::{ObjectStoreReader, ObjectStoreWriter};
//! use par1_reader::AsyncParquetReader;
//! use par1_writer::AsyncParquetWriter;
//!
//! let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
//! let path = Path::from("events.parquet");
//!
//! let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
//! let ids = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2, 3]), 0, 3, None)?;
//! let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids], 3)?;
//!
//! let sink = ObjectStoreWriter::new(Arc::clone(&store), path.clone());
//! let mut writer = AsyncParquetWriter::try_new(sink, schema)?;
//! writer.write(&batch).await?;
//! let (_meta, sink) = writer.finish_into_inner().await?;
//! let _etag = sink.put_result().and_then(|r| r.e_tag.as_deref());
//!
//! let source = ObjectStoreReader::new(store, path);
//! let mut reader = AsyncParquetReader::open(source).await?;
//! while let Some(batch) = reader.next_batch().await? {
//!     assert_eq!(batch.num_rows(), 3);
//! }
//! # Ok(())
//! # }
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # let _ = example;
//! ```

#![forbid(unsafe_code)]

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
