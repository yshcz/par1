//! Read and write [Apache Parquet] files as `arrow-rs` `RecordBatch` values.
//!
//! `par1-arrow` adapts `par1`'s native reader and writer to Apache Arrow,
//! wrapping decoded column buffers in Arrow arrays without copying column
//! data. Reading, writing, compression codecs, and `ARROW:schema` IPC metadata
//! are [opt-in](#feature-flags):
//!
//! ```toml
//! [dependencies]
//! par1-arrow = { version = "0.2.0", features = ["full"] }
//! ```
//!
//! # Reading Arrow record batches
//!
//! [`reader::ParquetReader`] yields `RecordBatch` values from any
//! [`reader::ReadAt`] source (such as [`std::fs::File`] or `bytes::Bytes`).
//!
//! ```no_run
//! # #[cfg(feature = "reader")]
//! # fn main() -> par1_arrow::reader::Result<()> {
//! use std::fs::File;
//!
//! use arrow_array::RecordBatch;
//! use par1_arrow::reader::{Columns, ParquetReader, ScanOptions, col};
//!
//! let options = ScanOptions::new()
//!     .with_columns(Columns::names(["id", "name"]))
//!     .with_filter(col("score").ge(90i64));
//!
//! for batch in ParquetReader::open_with(File::open("scores.parquet")?, options)? {
//!     let batch: RecordBatch = batch?;
//!     assert_eq!(batch.num_columns(), 2);
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "reader"))]
//! # fn main() {}
//! ```
//!
//! For asynchronous reads, use [`reader::AsyncParquetReader`]. To reuse the
//! footer and schema across scans, open a [`reader::ParquetFile`] once and
//! call [`reader::ParquetFile::scan`]; for parallel reads, assign disjoint row
//! groups with [`reader::Rows::row_groups`].
//!
//! # Writing Arrow record batches
//!
//! [`writer::ParquetWriter`] encodes `RecordBatch` values to any
//! [`std::io::Write`] sink, and [`writer::AsyncParquetWriter`] writes to any
//! [`writer::AsyncWriteSink`]. This example writes a Snappy-compressed file in
//! memory using `writer` and `snap`.
//!
//! ```
//! # #[cfg(all(feature = "writer", feature = "snap"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use par1_arrow::writer::{Compression, ParquetWriter, WriteOptions};
//!
//! let schema = Arc::new(Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, true),
//! ]));
//!
//! let batch = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![
//!         Arc::new(Int64Array::from(vec![1, 2, 3])),
//!         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//!     ],
//! )?;
//!
//! let options = WriteOptions::new().with_compression(Compression::SNAPPY);
//!
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new_with(&mut file, schema, options)?;
//! writer.write(&batch)?;
//! let metadata = writer.finish()?;
//!
//! assert_eq!(metadata.num_rows(), 3);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "writer", feature = "snap")))]
//! # fn main() {}
//! ```
//!
//! ## Encoding columns in parallel
//!
//! With `writer` enabled, leaf columns can be encoded independently across
//! worker threads. Here `batches` contains two copies of the batch above, each
//! becoming one row group. Recycling finished chunks reuses their buffers.
//!
//! ```
//! # #[cfg(feature = "writer")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # use arrow_array::{Int64Array, RecordBatch, StringArray};
//! # use arrow_schema::{DataType, Field, Schema};
//! use std::sync::Arc;
//! use par1_arrow::{LeafColumn, writer::ParquetWriter};
//!
//! # let schema = Arc::new(Schema::new(vec![
//! #     Field::new("id", DataType::Int64, false),
//! #     Field::new("name", DataType::Utf8, true),
//! # ]));
//! # let batch = RecordBatch::try_new(
//! #     Arc::clone(&schema),
//! #     vec![
//! #         Arc::new(Int64Array::from(vec![1, 2, 3])),
//! #         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//! #     ],
//! # )?;
//! let schema = batch.schema();
//! let batches = [batch.clone(), batch];
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut file, Arc::clone(&schema))?;
//! let mut encoders = writer.column_encoders()?;
//!
//! for batch in &batches {
//!     let mut leaves = Vec::with_capacity(encoders.len());
//!     for (field, column) in schema.fields().iter().zip(batch.columns()) {
//!         leaves.extend(LeafColumn::compute(field, column)?);
//!     }
//!
//!     let mut chunks = std::thread::scope(|scope| {
//!         let threads: Vec<_> = encoders
//!             .iter_mut()
//!             .zip(&leaves)
//!             .map(|(encoder, leaf)| {
//!                 scope.spawn(move || {
//!                     encoder.write(leaf)?;
//!                     encoder.finish_chunk()
//!                 })
//!             })
//!             .collect();
//!
//!         threads
//!             .into_iter()
//!             .map(|thread| thread.join().expect("the encoder does not panic"))
//!             .collect::<Result<Vec<_>, _>>()
//!     })?;
//!
//!     writer.write_row_group(&mut chunks)?;
//!     for (encoder, chunk) in encoders.iter_mut().zip(chunks) {
//!         encoder.recycle(chunk);
//!     }
//! }
//!
//! let metadata = writer.finish()?;
//! assert_eq!(metadata.num_row_groups(), 2);
//! assert_eq!(metadata.num_rows(), 6);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "writer"))]
//! # fn main() {}
//! ```
//!
//! # Feature flags
//!
//! No features are enabled by default (only [`schema`] without IPC metadata
//! and [`convert`] are included). Enable `full` or individual features from
//! the table below.
//!
//! | Feature | Enables |
//! |---|---|
//! | `full` | `ipc`, `reader`, `writer`, and `codecs` |
//! | `reader` | [`reader`] (sync, async, and pull-driven `RecordBatch` reading) |
//! | `writer` | [`writer`], [`LeafColumn`], and [`Levels`] |
//! | `ipc` | `arrow-ipc` and `flatbuffers` for embedded `ARROW:schema` metadata |
//! | `codecs` | `snap`, `brotli`, `lz4`, `zstd`, and `flate2-zlib-rs` |
//! | `snap` | `SNAPPY` |
//! | `zstd` | `ZSTD` |
//! | `lz4` | `LZ4_RAW` and `LZ4` |
//! | `brotli` | `BROTLI` |
//! | `flate2-zlib-rs` | `GZIP` with the `zlib-rs` backend |
//! | `flate2-rust_backend` | `GZIP` with the pure-Rust backend |
//!
//! Without `ipc`, [`schema::embed_arrow_schema`] and
//! [`writer::WriteOptions::with_embed_arrow_schema`] have no effect, and
//! [`schema::decode_arrow_schema`] returns an error. The reader still accepts
//! [explicit hints](reader::ParquetFile::with_schema_hint) and
//! [requested schemas](reader::ParquetFile::with_requested_schema).
//!
//! # Modules
//!
//! | Module | Feature | Contents |
//! |---|---|---|
//! | [`reader`] | `reader` | Sync, async, and pull-driven `RecordBatch` scans, pruning, and filters |
//! | [`writer`] | `writer` | Sequential and column-parallel `RecordBatch` writers |
//! | [`schema`] | default | Arrow/Parquet schema translation and `ARROW:schema` metadata (`ipc`) |
//! | [`convert`] | default | Zero-copy conversion from native `IrBatch` buffers to Arrow arrays |
//!
//! [Apache Parquet]: https://parquet.apache.org/

#![deny(unsafe_code)]
#![cfg_attr(
    not(all(feature = "reader", feature = "writer", feature = "ipc")),
    allow(rustdoc::broken_intra_doc_links)
)]

mod buf_owner;
pub mod convert;
#[cfg(feature = "reader")]
pub mod reader;
pub mod schema;
#[cfg(feature = "writer")]
pub mod writer;

pub use schema::arrow_to_ir::{schema_from_arrow, type_from_arrow_checked};

#[cfg(feature = "writer")]
pub use par1_writer::levels::Levels;
#[cfg(feature = "writer")]
pub use writer::LeafColumn;

pub(crate) use buf_owner::ArrowBufferOwner;

#[cfg(all(test, feature = "writer"))]
mod tests {
    #[test]
    fn arrow_writer_signatures() {
        use std::sync::Arc;

        use arrow_array::RecordBatch;
        use arrow_schema::SchemaRef;

        use crate::writer::{self as adapter, Result};
        use crate::{LeafColumn, Levels};

        type ArrowWriter = adapter::ParquetWriter<Vec<u8>>;
        type AsyncArrow = adapter::AsyncParquetWriter<Vec<u8>>;
        let _: fn(Vec<u8>, SchemaRef) -> Result<ArrowWriter> = ArrowWriter::try_new;
        let _: fn(Vec<u8>, SchemaRef, adapter::WriteOptions) -> Result<ArrowWriter> =
            ArrowWriter::try_new_with;
        let _: fn(Vec<u8>, SchemaRef) -> Result<AsyncArrow> = AsyncArrow::try_new;
        let _: fn(&mut ArrowWriter, &RecordBatch) -> Result<()> = ArrowWriter::write;
        let _: fn(&mut adapter::ColumnEncoder, &LeafColumn) -> Result<()> =
            adapter::ColumnEncoder::write;
        let _: fn(&_, &_) -> Result<Vec<LeafColumn>> = LeafColumn::compute;
        let _: fn(&LeafColumn) -> Option<&Arc<Levels>> = LeafColumn::levels;
        type GeoStatsFn =
            fn(&adapter::ColumnDescriptor) -> Option<Box<dyn adapter::GeoStatsAccumulator>>;
        let _: fn(adapter::WriteOptions, GeoStatsFn) -> adapter::WriteOptions =
            adapter::WriteOptions::with_geo_stats::<GeoStatsFn>;
        let _: fn(&adapter::WriteOptions) -> bool = adapter::WriteOptions::has_custom_geo_stats;
        let _: Option<&dyn adapter::GeoStatsAccumulator> = None;
    }
}
