//! Write native columnar batches to [Apache Parquet] files.
//!
//! Use [`ParquetWriter`] with a [`std::io::Write`] sink or
//! [`AsyncParquetWriter`] with an [`AsyncWriteSink`]. Both support
//! sequential writes and parallel column encoding.
//!
//! - Sequential writes: pass [`IrBatch`](par1_ir::IrBatch) values to
//!   `write` or precomputed [`WriteLeaf`] slices to `write_leaves`. The
//!   writer allocates encoders on demand and splits row groups according to
//!   the row count and estimated byte limits in [`WriteOptions`].
//! - Parallel encoding: call [`ParquetWriter::column_encoders`] or
//!   [`AsyncParquetWriter::column_encoders`] to obtain one independent
//!   [`ColumnEncoder`] per leaf column. Encode on worker threads, then pass
//!   the [`EncodedChunk`] values to `write_row_group` in schema order. To
//!   append one chunk at a time, use [`RowGroupWriter`] or [`AsyncRowGroupWriter`].
//!
//! Call `flush_row_group` before switching from buffered sequential writes
//! to pre-encoded chunks. `flush` drains bytes to the sink and leaves the
//! current row group open. Call `finish` to write the footer or
//! `finish_into_inner` to also recover the sink.
//!
//! Each [`ColumnEncoder`] reuses its page and dictionary buffers across row
//! groups via [`ColumnEncoder::recycle`] and resets its dictionary decision
//! independently per row group, presizing hash tables when the prior row group
//! kept its dictionary.
//!
//! [`DataPageVersion`] selects the page layout (`DATA_PAGE` or `DATA_PAGE_V2`).
//! Both layouts use `PLAIN` as the default fallback encoding and record
//! `1` in `FileMetaData.version`. Set [`WriteOptions::with_encoding`] to
//! choose a different fallback.
//!
//! Supported inputs include primitive values, decimals, temporal values,
//! strings, binary data, views, dictionaries, structs, lists, fixed-size
//! lists, maps, and geospatial (`GEOMETRY` / `GEOGRAPHY`) WKB columns. Custom
//! [`ColumnInput`] implementations can also provide run-end encoded values.
//! Use [`WriteOptions`] to configure page checksums, statistics, geospatial
//! statistics accumulators, column and offset indexes, Bloom filters, or a
//! custom schema. Content-defined chunking, `ALP`, and encryption are
//! currently unsupported.
//!
//! # Modules
//!
//! - [`options`]: [`WriteOptions`], [`ColumnOptions`], page/statistics/Bloom
//!   filter settings, and validation.
//! - [`geospatial`]: [`GeoStatsAccumulator`] and
//!   [`WkbGeometryBounder`](geospatial::WkbGeometryBounder) for `GEOMETRY` and
//!   `GEOGRAPHY` column chunk statistics.
//! - [`input`]: borrowed [`ColumnInput`] trait and [`IrColumnInput`] adapter
//!   for leaf shredding.
//! - [`levels`]: definition/repetition [`Levels`] and nested slot mappings
//!   produced during shredding.
//! - [`file`](mod@file): low-level [`file::FileFramer`] for assembling Parquet files
//!   directly from encoded column chunks.
//! - [`io`]: runtime-agnostic [`AsyncWriteSink`] and [`WriteFuture`] traits
//!   re-exported from `par1-io`.
//!
//! # Feature flags
//!
//! - `default = []`: compiles only [`Compression::UNCOMPRESSED`]; requesting a
//!   disabled codec returns an error.
//! - `codecs`: enables `snap`, `brotli`, `flate2-zlib-rs`, `lz4`, and `zstd`.
//! - `snap`: enables Snappy (`SNAPPY`).
//! - `zstd`: enables Zstandard (`ZSTD`).
//! - `lz4`: enables `LZ4` and `LZ4_RAW`.
//! - `brotli`: enables Brotli (`BROTLI`).
//! - `flate2-zlib-rs`: enables `GZIP` with `flate2`'s `zlib-rs` backend.
//! - `flate2-rust_backend`: enables `GZIP` with `flate2`'s default Rust
//!   backend.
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
//! assert_eq!(metadata.footer().properties().num_rows(), 3);
//! # Ok(())
//! # }
//! ```
//!
//! [Apache Parquet]: https://parquet.apache.org/

#![deny(unsafe_code)]
#![cfg_attr(not(test), forbid(unsafe_code))]

mod column;
pub mod file;
pub mod geospatial;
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
pub use geospatial::GeoStatsAccumulator;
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
pub use par1_format::geospatial::{BoundingBox, GeospatialStatistics};
pub use par1_format::metadata::{
    DecodedFooter, FileMetadata, FileProperties, KeyValue, PageIndexSet, RowGroupMetadata,
    SortingColumn,
};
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
    const fn assert_sync<T: Sync>() {}
    const fn assert_clone<T: Clone>() {}
    const fn assert_unwind_safe<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}

    assert_send::<ColumnEncoder>();
    assert_send::<EncodedChunk>();
    assert_send::<ParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Vec<u8>>>();
    assert_send::<AsyncParquetWriter<Box<dyn AsyncWriteSink>>>();
    assert_send::<Box<dyn GeoStatsAccumulator>>();
    assert_send::<WriteOptions>();
    assert_sync::<WriteOptions>();
    assert_unwind_safe::<WriteOptions>();
    assert_clone::<WriteOptions>();
    assert_clone::<ColumnOptions>();
    assert_clone::<BloomFilterOptions>();
    assert_clone::<DeltaBinaryPackedOptions>();
};
