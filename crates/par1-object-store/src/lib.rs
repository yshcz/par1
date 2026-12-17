//! [`object_store`] adapters for `par1` async readers and writers.
//!
//! This is a thin convenience crate implementing `par1`'s async I/O traits over
//! [`object_store`]. You can also implement those traits directly if you want
//! custom behavior or a different storage client.
//!
//! To keep `par1`'s versioning stable, `par1-object-store` is versioned
//! independently of `par1`.
//!
//! There are three features (`reader`, `writer`, and `full`), with none enabled
//! by default; `full` is recommended for most users:
//!
//! - `reader`: `ObjectStoreReader` implementing `par1_io::AsyncReadAt`
//!   (re-exported at `par1_reader::io::AsyncReadAt`).
//! - `writer`: `ObjectStoreWriter` implementing `par1_io::AsyncWriteSink`
//!   (re-exported at `par1_writer::io::AsyncWriteSink`).
//! - `full`: enables both `reader` and `writer`.
//!
//! # Sharing and state
//!
//! `Arc<dyn ObjectStore>` is the shared store handle; each adapter pairs it
//! with a single object `Path`.
//!
//! - `ObjectStoreReader` is stateless (`Clone + Send + Sync`): each read passes
//!   an explicit byte range, so one instance can be shared across readers of
//!   the same object.
//! - `ObjectStoreWriter` is stateful and single-use (`Send`, `!Clone`): uploads
//!   buffer staged bytes and track an active multipart session. Share the
//!   `Arc<dyn ObjectStore>` and create a fresh `ObjectStoreWriter` per output
//!   object.
//!
//! # Example
//!
//! ```no_run
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use object_store::memory::InMemory;
//! use object_store::path::Path;
//! use par1_object_store::{ObjectStoreReader, ObjectStoreWriter};
//! use par1_reader::AsyncParquetReader;
//! use par1_writer::AsyncParquetWriter;
//!
//! let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
//! let path = Path::from("events.parquet");
//!
//! let sink = ObjectStoreWriter::new(Arc::clone(&store), path.clone());
//! # let schema = Arc::new(par1_ir::schema::IrSchema::new(vec![]));
//! let writer = AsyncParquetWriter::try_new(sink, schema)?;
//! let (_meta, sink) = writer.finish_into_inner().await?;
//! let _etag = sink.put_result().and_then(|r| r.e_tag.as_deref());
//!
//! let source = ObjectStoreReader::new(store, path);
//! let mut reader = AsyncParquetReader::open(source).await?;
//! while let Some(batch) = reader.next_batch().await? {
//!     let _batch = batch;
//! }
//! # Ok(())
//! # }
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
