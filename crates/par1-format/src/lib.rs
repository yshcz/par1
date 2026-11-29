//! The Apache Parquet wire format: its enums, schema, statistics, file
//! metadata, Thrift Compact Protocol encoding, page headers, bloom filters,
//! and file framing.
//!
//! - [`types`]: Parquet format enums, logical and converted types, sort orders,
//!   and compression settings.
//! - [`schema`]: Parquet schema trees, Thrift `SchemaElement` encoding, and
//!   [`schema::SchemaDescriptor`].
//! - [`statistics`]: column chunk and page statistics values and encoding.
//! - [`metadata`]: file, row group, and column chunk metadata, page indexes,
//!   and Thrift footer/index serialization and decoding.
//! - [`page_header`]: Data Page v1/v2 and dictionary page header encoding and
//!   decoding.
//! - [`bloom_filter`]: Split Block Bloom Filter (`Sbbf`) and header framing.
//! - [`thrift`]: Thrift Compact Protocol reader and writer.
//! - [`file`](mod@file): Parquet file framing ([`file::FileFramer`]) and chunk close
//!   results.
//! - [`errors`]: [`errors::ParquetError`] and [`errors::Result`].

pub mod bloom_filter;
pub mod errors;
pub mod file;
pub mod metadata;
pub mod page_header;
pub mod schema;
pub mod statistics;
pub mod thrift;
pub mod types;

#[cfg(test)]
mod test_util;
