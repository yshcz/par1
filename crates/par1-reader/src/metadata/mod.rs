//! Pull-driven metadata loaders ([`MetadataLoader`], [`PageIndexLoader`], and
//! [`BloomFilterLoader`]).
//!
//! Each loader drives a one-shot metadata read through the crate's
//! [`IoRequest`](crate::IoRequest) protocol without owning a storage handle or
//! async runtime:
//!
//! - [`MetadataLoader`] parses a Parquet footer into a
//!   [`ParquetFile`](crate::ParquetFile) (mapping the native schema and
//!   optionally preloading page indexes) or a
//!   [`ParquetFooter`](crate::ParquetFooter).
//! - [`PageIndexLoader`] loads selected `(row_group, leaf, PageIndexKind)`
//!   column and offset page indexes into a
//!   [`SparsePageIndex`](crate::SparsePageIndex).
//! - [`BloomFilterLoader`] loads Split Block Bloom Filters for selected
//!   `(row_group, leaf)` targets.
//!
//! For ready-made synchronous or asynchronous file opening, use
//! [`ParquetFile::open`](crate::ParquetFile::open),
//! [`ParquetFile::open_async`](crate::ParquetFile::open_async),
//! [`ParquetFooter::open`](crate::ParquetFooter::open), or
//! [`ParquetFooter::open_async`](crate::ParquetFooter::open_async).

mod bloom_filter;
mod loader;
mod page_index;

pub use bloom_filter::BloomFilterLoader;
pub use loader::MetadataLoader;
pub use page_index::PageIndexLoader;
