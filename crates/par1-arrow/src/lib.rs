//! Read and write Parquet files as Arrow record batches.
//!
//! - [`reader`] provides pull-driven [`reader::ParquetScan`], synchronous
//!   [`reader::ParquetReader`], and asynchronous
//!   [`reader::AsyncParquetReader`] APIs over a reusable [`reader::ParquetFile`],
//!   with [`reader::Columns`], [`reader::Rows`], and [`reader::Filter`]
//!   selection. Use [`reader::pruning`] to inspect statistics and Bloom filters.
//! - [`writer`] accepts Arrow batches directly. Use [`writer::ParquetWriter`]
//!   or [`writer::AsyncParquetWriter`] for sequential writes, or distribute
//!   [`LeafColumn`] values across [`writer::ColumnEncoder`] instances.
//! - [`schema`] translates Arrow and Parquet schemas and handles embedded
//!   `ARROW:schema` metadata. [`schema_from_arrow`] and
//!   [`type_from_arrow_checked`] convert Arrow schemas and types to native
//!   representations.
//! - [`convert`] wraps native column buffers in Arrow arrays without copying
//!   their contents. Stateful converters reuse shared buffers and dictionaries
//!   across batches.
//!
//! # Feature flags
//!
//! - `default = []`: enables only [`schema`] (without IPC embedding/decoding)
//!   and [`convert`].
//! - `full`: enables `ipc`, `reader`, `writer`, and `codecs`.
//! - `ipc`: enables `arrow-ipc` and `flatbuffers` so the writer can embed
//!   Arrow schemas under `ARROW:schema` and the reader can decode embedded
//!   Arrow schema hints. When `ipc` is disabled,
//!   [`schema::embed_arrow_schema`] and
//!   [`writer::WriteOptions::with_embed_arrow_schema`] are no-ops,
//!   [`schema::decode_arrow_schema`] returns an error, and the reader derives
//!   Arrow types from the Parquet schema alone.
//! - `reader`: enables [`reader`].
//! - `writer`: enables [`writer`], [`LeafColumn`], and [`Levels`].
//! - `codecs`: enables `snap`, `brotli`, `flate2-zlib-rs`, `lz4`, and `zstd`
//!   on any enabled reader/writer backend.
//! - `snap`, `zstd`, `lz4`, `brotli`, `flate2-zlib-rs`,
//!   `flate2-rust_backend`: enable individual Parquet compression codecs on
//!   whichever of `reader` and `writer` are active.
//!
//! # Writing Arrow record batches
//!
//! This example uses `writer` and `snap` to write a Snappy-compressed file.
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
//! # Encoding columns in parallel
//!
//! With `writer` enabled, each leaf column can be encoded independently.
//! Here `batches` contains two copies of the batch above. Each batch becomes
//! one row group. Recycle the chunks after writing to reuse their buffers.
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
//! # Reading Arrow record batches
//!
//! Enable `reader` to iterate over batches. This example also uses `writer`
//! to create an uncompressed file in memory.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use bytes::Bytes;
//! use par1_arrow::reader::ParquetReader;
//! use par1_arrow::writer::ParquetWriter;
//!
//! let schema = Arc::new(Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, true),
//! ]));
//! let input = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![
//!         Arc::new(Int64Array::from(vec![1, 2, 3])),
//!         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//!     ],
//! )?;
//!
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut file, schema)?;
//! writer.write(&input)?;
//! writer.finish()?;
//!
//! let mut total_rows = 0;
//! for batch in ParquetReader::open(Bytes::from(file))? {
//!     let batch = batch?;
//!     total_rows += batch.num_rows();
//! }
//! assert_eq!(total_rows, 3);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer")))]
//! # fn main() {}
//! ```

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
    }
}
