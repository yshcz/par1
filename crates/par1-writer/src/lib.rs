//! A high-performance [Apache Parquet] writer for [Apache Arrow] record
//! batches.
//!
//! ```text
//! ParquetWriter (sequential)         FileWriter + ColumnEncoder
//! ───────────────────────────────    ──────────────────────────────────────
//! Splits batches into row groups     Caller groups rows and computes leaves
//! Owns one ColumnEncoder per leaf    Caller owns each ColumnEncoder (Send)
//!
//!    LeafColumn ◀── LeafColumn::compute(field, array) ◀── Arrow RecordBatch
//!         │
//!         │ write(&leaf)  (encode data pages, intern dictionary)
//!         │
//!         ▼
//! ┌───────────────┐
//! │ ColumnEncoder │◀───────────────────────────────────────────────┐
//! └───────┬───────┘                                                │
//!         │                                                        │
//!         │ finish_chunk()                                         │
//!         │ (flush tail page, emit dictionary page & bloom filter) │
//!         │                                                        │
//!         ▼                                                        │
//!    EncodedChunk (owned segments + close result)                  │
//!         │                                                        │
//!         │ in column order within each row group                  │
//!         │                                                        │
//!         ▼                                                        │
//!    FileWriter::append_chunk(&mut chunk) ── then recycle(chunk) ──┘
//!         │
//!         └──▶ FileFramer ──▶ Parquet file bytes (W: Write)
//! ```
//!
//! # Key Features
//!
//! - **Sequential and caller-scheduled encoding**: [`ParquetWriter`] writes
//!   [`RecordBatch`](arrow_array::RecordBatch)es directly to any
//!   [`std::io::Write`] sink with automatic row-group splitting; [`FileWriter`]
//!   and `Send` [`ColumnEncoder`]s separate per-column encoding from file
//!   assembly, with buffer recycling via [`ColumnEncoder::recycle`].
//! - **Flat and nested Arrow types**: Writes primitives, decimals
//!   (`Decimal32`–`Decimal256`), temporals, strings/binaries/views, Arrow
//!   `Dictionary` and `RunEndEncoded` arrays, and nested `Struct`, `List*`,
//!   `FixedSizeList`, and `Map` columns.
//! - **Encodings and codecs**: Data Page v1 & v2, adaptive `RLE_DICTIONARY`
//!   with early abandonment and fallback to `PLAIN`, `RLE`,
//!   `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, and
//!   `BYTE_STREAM_SPLIT`; all six compression codecs (`SNAPPY`, `ZSTD`,
//!   `LZ4_RAW`, `LZ4`, `GZIP`, `BROTLI`) plus optional page CRC-32 checksums.
//! - **Metadata and indexes**: Column and page statistics, Column & Offset
//!   Index, Split Block Bloom Filters, embedded Arrow schema metadata, and
//!   explicit Parquet schema overrides ([`ParquetWriterOptions`]).
//! - **Zero-copy uncompressed fast path**: Encodes data pages into fixed
//!   segments without reallocation, and borrows contiguous non-null `PLAIN`
//!   page payloads directly from input Arrow buffers when uncompressed.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use par1_writer::{ParquetWriter, WriterProperties};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let schema = Arc::new(Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, true),
//! ]));
//! let batch = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![
//!         Arc::new(Int64Array::from(vec![1, 2, 3])),
//!         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//!     ],
//! )?;
//!
//! let props = WriterProperties::builder()
//!     .set_max_row_group_row_count(Some(1024))
//!     .build();
//!
//! let mut out = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut out, schema, Some(props))?;
//! writer.write(&batch)?;
//! let metadata = writer.close()?;
//! assert_eq!(metadata.file_metadata.num_rows, 3);
//! # Ok(())
//! # }
//! ```
//!
//! [Apache Parquet]: https://parquet.apache.org/
//! [Apache Arrow]: https://arrow.apache.org/

mod column;
pub mod properties;
mod stats;
mod writer;

pub use column::{ColumnEncoder, EncodedChunk};
pub use par1_arrow::LeafColumn;
pub use properties::{
    BloomFilterPosition, BloomFilterProperties, BloomFilterPropertiesBuilder,
    DeltaBinaryPackedEncoderOptions, EnabledStatistics, WriterProperties, WriterPropertiesBuilder,
    WriterVersion,
};
pub use writer::{FileWriter, ParquetWriter, ParquetWriterOptions};

// The types of the format that the writer's API takes and returns, so that a
// user need not name `par1_format`.
pub use par1_format::errors::{ParquetError, Result};
pub use par1_format::file::ColumnCloseResult;
pub use par1_format::metadata::{KeyValue, ParquetMetaData, RowGroupMetaData, SortingColumn};
pub use par1_format::schema::{ColumnDescriptor, ColumnPath, SchemaDescriptor};
pub use par1_format::types::{
    BrotliLevel, Compression, CompressionCodec, Encoding, GzipLevel, ZstdLevel,
};
