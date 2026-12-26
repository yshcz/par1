//! Pure Rust codecs for Apache Parquet metadata, page headers, and bloom
//! filters.
//!
//! This crate covers the structural framing and metadata of a Parquet file,
//! not column data decoding. It has no runtime dependencies and performs no
//! I/O; every decoder borrows `&[u8]` and every encoder appends to a
//! caller-owned `Vec<u8>`.
//!
//! # Physical file layout
//!
//! A [Parquet file] begins and ends with the 4-byte magic `PAR1` (`PARE` when
//! the footer is encrypted). Between the magic bytes lie zero or more row
//! groups of contiguous page runs, optional out-of-line bloom filters and page
//! indexes, the `FileMetaData` footer, and its 4-byte little-endian length.
//! Readers start from the 8-byte tail to locate `FileMetaData`, then follow
//! the byte offsets stored inside it.
//!
//! ```text
//! ┌──────┬────────────────────┬──────────────┬────────────┬──────────────┬────────┬──────┐
//! │ PAR1 │ Row groups (0+)    │ BloomFilter* │ PageIndex* │ FileMetaData │  len   │ PAR1 │
//! │  4B  │ [PageHeader|body]* │  hdr + bits  │ Col + Off  │   (footer)   │ u32 LE │  4B  │
//! └──────┴────────────────────┴──────────────┴────────────┴──────────────┴────────┴──────┘
//! ```
//!
//! | Region (byte order) | Wire encoding | Handled by |
//! | --- | --- | --- |
//! | Leading `PAR1` magic (4B) | Fixed bytes | [`metadata::PARQUET_MAGIC`] |
//! | Row groups → column chunks → `PageHeader` | Thrift Compact | [`page_header`] |
//! | Row groups → column chunks → page body | Encoded / compressed | *(outside this crate)* |
//! | Bloom filter header *(optional)*\* | Thrift Compact | [`bloom_filter`] |
//! | Bloom filter bitset *(optional)*\* | 256-bit split blocks | [`bloom_filter`] |
//! | `ColumnIndex`, `OffsetIndex` *(optional)*\* | Thrift Compact | [`metadata`] |
//! | `FileMetaData` footer | Thrift Compact | [`metadata`] |
//! | Footer length (4B) + trailing `PAR1` (4B) | `u32` LE + fixed bytes | [`metadata::locate_footer`] |
//!
//! \* Located by byte offsets in `FileMetaData`. Writers may emit bloom filters
//! after each row group or together before the page indexes. Encrypted footers
//! use `PARE`.
//!
//! # Metadata hierarchy
//!
//! Parquet metadata describes a file at four nested levels:
//!
//! ```text
//! FileMetaData                       footer (one per file)
//!  └── RowGroupMetadata (0 or more)  one horizontal slice of rows
//!       └── ColumnChunk (per leaf)   one leaf column within that row group
//!            ├── PageHeader          inline before each dict or data page body
//!            ├── BloomFilter         optional, out-of-line (by file offset)
//!            ├── ColumnIndex         optional, out-of-line (by file offset)
//!            └── OffsetIndex         optional, out-of-line (by file offset)
//! ```
//!
//! [`metadata::FileMetadata`] pairs a shared [`metadata::DecodedFooter`]
//! ([`metadata::FileProperties`], [`schema::SchemaDescriptor`], and
//! [`metadata::RowGroupMetadata`] entries) with a [`metadata::PageIndexSet`]
//! of any loaded out-of-line page indexes.
//!
//! | Structure | Holds | Used for | Location & encoding |
//! | --- | --- | --- | --- |
//! | [`metadata::FileProperties`] | Format version, total rows, `created_by`, key-value metadata, column sort orders | File-level metadata and statistics ordering | Inside `FileMetaData`; Thrift Compact |
//! | [`metadata::DecodedFooter`] | [`metadata::FileProperties`], schema tree, row-group list | Planning projection and pruning before reading data | End of file (footer); Thrift Compact |
//! | [`metadata::RowGroupMetadata`] | Row count, byte size, sorting columns, compact storage for all leaf chunks (accessed via [`metadata::ColumnChunkRef`] / [`metadata::ColumnChunkMut`]) | Splitting reads and pruning whole row groups | Inside `FileMetaData`; Thrift Compact |
//! | [`metadata::ColumnChunkMetadata`] | Standalone owned chunk metadata (page offsets, sizes, codec, encodings, optional stats, encoding stats, histograms, bloom/index offsets) | Building a row group or copying out a chunk view | Back-to-back in a row group (no offset table); Thrift Compact |
//! | [`page_header::PageHeader`] | Page kind (dict, v1, v2), sizes, value/row counts, encoding, optional CRC-32 and page stats | Framing the next page from a small prefix before decompressing | Inline before each page body; Thrift Compact |
//! | [`bloom_filter::Sbbf`] | Header + uncompressed split-block bitset (256-bit aligned blocks) | Rejecting equality lookups (`=`, `IN`) using caller-supplied 64-bit hashes | Out-of-line by file offset; Thrift header + raw bitset |
//! | [`metadata::ColumnIndex`] | Per-page null flags, min/max bounds, boundary order, level histograms | Page-level pruning without scanning page headers | Out-of-line by file offset; Thrift Compact |
//! | [`metadata::OffsetIndex`] | Per-page file offset, compressed size, first row index | Seeking straight to surviving data pages | Out-of-line by file offset; Thrift Compact |
//!
//! # Hand-written Thrift codecs and memory layout
//!
//! Except for the bloom filter bitset and the 8-byte file tail, every metadata
//! structure above uses the Thrift Compact Protocol ([`thrift`]), which packs
//! integers as variable-length zigzag LEB128 varints and identifies fields by
//! numeric deltas rather than names.
//!
//! Code generated from `parquet.thrift` materializes temporary Thrift structs
//! and converts them in a second pass. To avoid that allocation and copy cost
//! on wide files, every codec here is written by hand directly against
//! [`thrift::Decoder`] and [`thrift::StructEncoder`].
//!
//! A wide row group can hold thousands of `ColumnChunk` entries, so
//! [`metadata::RowGroupMetadata`] packs all chunks in structure-of-arrays
//! pools and exposes borrowed [`metadata::ColumnChunkRef`] and
//! [`metadata::ColumnChunkMut`] views from [`metadata::RowGroupMetadata::column`],
//! [`metadata::RowGroupMetadata::chunks`], and
//! [`metadata::RowGroupMetadata::column_mut`] instead of giving every chunk
//! its own heap vectors:
//!
//! ```text
//! Per-chunk allocations (naive)        RowGroupMetadata (per row group)
//! ─────────────────────────────        ────────────────────────────────
//! chunk[0] → Vec<PageEncodingStats>    fixed:          [offsets, sizes; C]
//!          → Vec<i64> (histograms)     encoding_stats: [all entries]       (1 Vec)
//!          → Option<Statistics>        histograms:     [all counts]        (1 Vec<i64>)
//!          → path, physical type       statistics:     [stats; C]          (if present)
//! chunk[1] → ... (× C columns)         file_paths:     [(col_idx, String)] (sparse)
//!                                      path, type:     SchemaDescriptor[col_idx]
//! ```
//!
//! Two smaller choices follow the same rule:
//!
//! - [`statistics::StatValue`] keeps raw PLAIN min/max bytes inline up to
//!   [`statistics::INLINE_LEN`] bytes so numeric bounds do not allocate;
//!   [`page_header::decode_page_header`] borrows
//!   [`page_header::PageStatistics`] straight from the input slice.
//! - Because Thrift writes `ColumnChunk` entries back-to-back with no offset
//!   table, [`metadata::ColumnChunkSkipper`] skips unprojected chunks and row
//!   groups directly on the wire without decoding or allocating.
//!
//! # Decoding contract
//!
//! Every input slice is untrusted:
//!
//! - No input can panic, overflow arithmetic, or pre-allocate more elements
//!   than the remaining bytes can encode. Flattened schema leaf paths are
//!   capped at 64x the footer length, page index ranges must not overlap, and
//!   container skipping stops at [`thrift::MAX_SKIP_DEPTH`].
//! - Whole-slice decoders (footers, page indexes) report a collection longer
//!   than the slice as [`ParquetErrorKind::General`](errors::ParquetErrorKind::General). Prefix decoders
//!   ([`page_header::decode_page_header`]) report it as
//!   [`ParquetErrorKind::EOF`](errors::ParquetErrorKind::EOF), since more bytes may arrive.
//! - Duplicate field ids in `0..64` are errors. Unknown fields and union
//!   members are skipped; unknown [`types::LogicalType`],
//!   [`types::ConvertedType`], and [`types::ColumnOrder`] values stay open
//!   (dropped or read as `_Unknown`). Unknown physical types, repetitions, and
//!   compression codecs fail because the payload cannot be read without them.
//! - Encrypted footers (`PARE`) and encrypted column chunks fail with
//!   [`ParquetErrorKind::NYI`](errors::ParquetErrorKind::NYI).
//!
//! # Crate layout
//!
//! ```text
//!                 ┌──────────────────────────────────────────────────────────┐
//!                 │          Shared data model (no Thrift framing)           │
//!                 │  types    schema    statistics    geospatial    errors   │
//!                 └────────────────────────────┬─────────────────────────────┘
//!                                            ▲
//!                                            │ native Rust structs & enums
//!             ┌──────────────────────────────┼──────────────────────────────┐
//!             │                              │                              │
//! ┌───────────┴───────────┐      ┌───────────┴───────────┐      ┌───────────┴───────────┐
//! │       metadata        │      │      page_header      │      │     bloom_filter      │
//! │ footer, row groups,   │      │ DataPage v1/v2 &      │      │ Split Block Bloom     │
//! │ page indexes, skip    │      │ dictionary headers    │      │ Filter & header       │
//! └───────────┬───────────┘      └───────────┬───────────┘      └───────────┬───────────┘
//!             │                              │                              │
//!             └──────────────────────────────┼──────────────────────────────┘
//!                                            │
//!                                            ▼ borrowed &[u8] / &mut Vec<u8>
//!                 ┌─────────────────────────────────────────────────────┐
//!                 │        thrift (Compact Protocol wire codec)         │
//!                 │   Decoder<'a>, StructEncoder<'a>, ListEncoder<'a>   │
//!                 └─────────────────────────────────────────────────────┘
//! ```
//!
//! # Crate root and modules
//!
//! - [`F16`]: IEEE 754 binary16 value wrapper with total ordering for
//!   `FLOAT16` metadata bounds and statistics.
//! - [`types`]: Parquet format enums, logical and converted types, sort orders,
//!   and compression settings.
//! - [`schema`]: Parquet schema trees, Thrift `SchemaElement` encoding, and
//!   [`schema::SchemaDescriptor`].
//! - [`statistics`]: column chunk and page statistics values.
//! - [`geospatial`]: column chunk geospatial bounding boxes and statistics
//!   ([`geospatial::BoundingBox`], [`geospatial::GeospatialStatistics`]).
//! - [`metadata`]: file properties, footer, row group, and column chunk
//!   metadata ([`metadata::FileMetadata`], [`metadata::DecodedFooter`],
//!   [`metadata::FileProperties`], [`metadata::ColumnChunkRef`],
//!   [`metadata::ColumnChunkMut`], [`metadata::ColumnChunkMetadata`]), page
//!   indexes ([`metadata::PageIndexSet`]), Thrift footer/index encoding and
//!   decoding, and fast column chunk skipping
//!   ([`metadata::ColumnChunkSkipper`], [`metadata::skip_column_chunk`]).
//! - [`page_header`]: Data Page v1/v2 and dictionary page header encoding and
//!   decoding.
//! - [`bloom_filter`]: Split Block Bloom Filter (`Sbbf`) and header framing.
//! - [`thrift`]: Thrift Compact Protocol decoder and encoder.
//! - [`errors`]: [`errors::ParquetError`] and [`errors::Result`].
//!
//! [Parquet file]: https://github.com/apache/parquet-format/blob/master/README.md#file-format

#![deny(unsafe_code)]
#![cfg_attr(not(test), forbid(unsafe_code))]

pub mod bloom_filter;
pub mod errors;
mod float16;
pub mod geospatial;
pub mod metadata;
pub mod page_header;
pub mod schema;
pub mod statistics;
pub mod thrift;
pub mod types;

pub use float16::F16;

#[cfg(test)]
mod test_util;
