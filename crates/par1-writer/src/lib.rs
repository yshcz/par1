//! An [Apache Parquet] writer for columnar batches.
//!
//! [`ParquetWriter`] writes [`IrBatch`](par1_ir::IrBatch)es
//! sequentially to any [`std::io::Write`] sink and splits row groups according
//! to [`WriterProperties`]. To encode columns on separate threads, use
//! [`FileWriter`] together with one `Send` [`ColumnEncoder`] per leaf column;
//! each encoder reuses its buffers across row groups via
//! [`ColumnEncoder::recycle`] and remembers whether dictionary encoding paid
//! off for its column.
//!
//! Supports Data Page v1 and v2; flat primitives, decimals (`Decimal32` through
//! `Decimal256`), temporals, strings/binaries/views, `Dictionary` and
//! `RunEndEncoded` inputs, and nested `Struct`, `List*`, `FixedSizeList`, and
//! `Map` columns; `PLAIN`, `RLE_DICTIONARY`, `RLE`, `DELTA_BINARY_PACKED`,
//! `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, and `BYTE_STREAM_SPLIT`; all
//! six Parquet compression codecs (`SNAPPY`, `ZSTD`, `LZ4_RAW`, `LZ4`, `GZIP`,
//! `BROTLI`), optional page CRC-32 checksums, column and page statistics,
//! Column and Offset Indexes, Split Block Bloom Filters, and explicit Parquet
//! schema overrides ([`ParquetWriterOptions`]).
//! Content-defined chunking, `ALP`, and encryption are not implemented yet.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//!
//! use par1_ir::{IrBatch, IrColumn};
//! use par1_ir::column::{ColumnData, Values};
//! use par1_ir::schema::{DataType, Field, Schema};
//! use par1_writer::{ParquetWriter, WriterProperties};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
//! let column = IrColumn::new(ColumnData::Int64(Values::Owned(vec![1, 2, 3])), 0, 3, None)?;
//! let batch = IrBatch::new(Arc::clone(&schema), vec![column], 3)?;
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

mod column;
mod leaf;
pub mod properties;
mod schema;
mod stats;
#[cfg(test)]
mod test_input;
mod writer;

pub use column::{ColumnEncoder, EncodedChunk};
pub use leaf::IrLeaf;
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
