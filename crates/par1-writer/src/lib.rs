//! An [Apache Parquet] writer for columnar batches.
//!
//! [`ParquetWriter`] (synchronous, over [`std::io::Write`]) and
//! [`AsyncParquetWriter`] (asynchronous, over [`AsyncWriteSink`]) write
//! [`IrBatch`](par1_ir::IrBatch)es sequentially with automatic row-group
//! splitting configured by [`WriteOptions`]. Both writers also assemble
//! pre-encoded [`EncodedChunk`]s produced by independent `Send`
//! [`ColumnEncoder`]s via `column_encoders`, `write_row_group`, or scoped
//! [`RowGroupWriter`] / [`AsyncRowGroupWriter`] handles — allocating zero
//! internal encoder buffers when only pre-encoded chunks are written.
//!
//! Each encoder reuses its buffers across row groups via
//! [`ColumnEncoder::recycle`] and resets its dictionary decision independently
//! for each row group, presizing table allocations when the prior row group
//! kept its dictionary.
//!
//! Supports Data Page v1 and v2 ([`DataPageVersion`], orthogonal to fallback
//! encodings; `FileMetaData.version` is always written as `1` per the Parquet
//! specification); flat primitives, decimals (`Decimal32` through
//! `Decimal256`), temporals, strings/binaries/views, `Dictionary` and
//! `RunEndEncoded` inputs, and nested `Struct`, `List*`, `FixedSizeList`, and
//! `Map` columns; `PLAIN`, `RLE_DICTIONARY`, `RLE`, `DELTA_BINARY_PACKED`,
//! `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, and `BYTE_STREAM_SPLIT`; all
//! six Parquet compression codecs (`SNAPPY`, `ZSTD`, `LZ4_RAW`, `LZ4`, `GZIP`,
//! `BROTLI`), optional page CRC-32 checksums, column and page statistics,
//! Column and Offset Indexes, Split Block Bloom Filters, and explicit Parquet
//! schema overrides. Content-defined chunking, `ALP`, and encryption are not
//! implemented yet.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//!
//! use par1_ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
//! use par1_writer::{ParquetWriter, WriteOptions};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
//! let column = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2, 3]), 0, 3, None)?;
//! let batch = IrBatch::try_new(Arc::clone(&schema), vec![column], 3)?;
//!
//! let options = WriteOptions::new().with_max_row_group_rows(Some(1024));
//!
//! let mut out = Vec::new();
//! let mut writer = ParquetWriter::try_new_with(&mut out, schema, options)?;
//! writer.write(&batch)?;
//! let metadata = writer.finish()?;
//! assert_eq!(metadata.file_metadata().num_rows(), 3);
//! # Ok(())
//! # }
//! ```
//!
//! [Apache Parquet]: https://parquet.apache.org/

#![deny(unsafe_code)]
#![cfg_attr(not(test), forbid(unsafe_code))]

mod column;
pub mod compat;
pub mod file;
pub mod input;
pub mod io;
mod leaf;
pub mod levels;
pub mod options;
mod stats;
#[cfg(test)]
mod test_input;
mod writer;

pub use column::{ColumnEncoder, EncodedChunk};
pub use file::ColumnCloseResult;
pub use input::{ColumnInput, InputKind, IrColumnInput, RunEndWidth};
pub use io::{AsyncWriteSink, WriteFuture};
pub use leaf::{
    FlatLeafValues, LeafPayload, ShredMode, WriteLeaf, shred_column, shred_column_into,
    shred_column_with_mode,
};
pub use levels::{Layer, Levels, ListOffsets};
pub use options::{
    BloomFilterOptions, BloomFilterPosition, ColumnOptions, DataPageVersion,
    DeltaBinaryPackedOptions, StatisticsLevel, WriteOptions,
};
pub use writer::{
    AsyncParquetWriter, AsyncRowGroupWriter, ParquetWriter, RowGroupWriter, WriteMetrics,
};

// The types of the format that the writer's API takes and returns, so that a
// user need not name `par1_format`.
pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
pub use par1_format::metadata::{KeyValue, ParquetMetaData, RowGroupMetaData, SortingColumn};
pub use par1_format::schema::{ColumnDescriptor, ColumnPath, SchemaDescriptor};
pub use par1_format::types::{
    BrotliLevel, Compression, CompressionCodec, Encoding, GzipLevel, ZstdLevel,
};

pub(crate) fn invalid(expected: &str) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Incompatible column storage: expected {expected}"
    ))
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_clone<T: Clone>() {}

    assert_send::<ColumnEncoder>();
    assert_send::<EncodedChunk>();
    assert_send::<ParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Box<dyn AsyncWriteSink>>>();
    assert_clone::<WriteOptions>();
    assert_clone::<ColumnOptions>();
    assert_clone::<BloomFilterOptions>();
    assert_clone::<DeltaBinaryPackedOptions>();
};
