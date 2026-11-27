//! High-performance [Apache Parquet] writer for [Apache Arrow] arrays.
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
pub use writer::{ArrowWriter, ArrowWriterOptions, FileWriter};

// The types of the format that the writer's API takes and returns, so that a
// user need not name `par1_format`.
pub use par1_format::errors::{ParquetError, Result};
pub use par1_format::file::ColumnCloseResult;
pub use par1_format::metadata::{KeyValue, ParquetMetaData, RowGroupMetaData, SortingColumn};
pub use par1_format::schema::{ColumnDescriptor, ColumnPath, SchemaDescriptor};
pub use par1_format::types::{
    BrotliLevel, Compression, CompressionCodec, Encoding, GzipLevel, ZstdLevel,
};
