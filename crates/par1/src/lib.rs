//! Read and write [Apache Parquet] files in Rust.
//!
//! # Choosing an API
//!
//! - **Rust structs.** Derive [`ParquetRow`] for owned records or
//!   [`ParquetRead`] for a view that borrows from a batch. Start with
//!   [`write_file`] and [`read_file`], or stream batches through
//!   [`ParquetRowView::reader_with`] and [`RowReader::next_batch`] (plus
//!   [`RowWriter`], [`AsyncRowWriter`], and [`AsyncRowReader`]).
//! - **Arrow record batches.** Use [`par1-arrow`] for `RecordBatch` readers,
//!   writers, and schema conversion. The separate adapter lets you update
//!   Arrow without changing the native Parquet API.
//! - **Native columnar batches.** [`ParquetWriter`] and [`ParquetReader`] work
//!   directly with [`ir::IrBatch`]. Use [`AsyncParquetWriter`] and
//!   [`AsyncParquetReader`] for asynchronous I/O. Reuse [`ParquetFile`] across
//!   scans and configure [`Columns`], [`Rows`], and [`Filter`] predicates for
//!   each scan with [`ScanOptions`]. For parallel encoding, assign a
//!   [`ColumnEncoder`] to each leaf column.
//!
//! # I/O
//!
//! Synchronous readers accept [`ReadAt`] sources such as `std::fs::File`
//! and `bytes::Bytes`. Synchronous writers accept `std::io::Write` sinks.
//! Async drivers use [`AsyncReadAt`] and [`AsyncWriteSink`] and work with
//! any executor. For `object_store` backends, use [`par1-object-store`].
//!
//! To schedule reads yourself, drive [`ParquetScan`] directly, or create
//! independent [`ParquetScan`]s from a shared [`ParquetFile`] with disjoint
//! [`Rows`] plans for parallel row-group reads. [`IoScheduler`] can group
//! requests according to [`IoHints`] and [`IoBudget`].
//!
//! # Quick start
//!
//! ## Typed rows
//!
//! Enable `reader`, `writer`, and `derive`, or use `full`. The two filters
//! below select the third event. Copy the city name to keep it after the
//! batch advances.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer", feature = "derive"))]
//! # fn main() -> par1::Result<()> {
//! use par1::{ParquetRead, ParquetRow, ParquetRowView, ScanOptions};
//!
//! #[derive(ParquetRow)]
//! struct Event {
//!     id: i64,
//!     city: String,
//!     score: Option<f64>,
//! }
//!
//! #[derive(ParquetRead)]
//! struct EventView<'a> {
//!     id: i64,
//!     city: &'a str,
//! }
//!
//! let events = vec![
//!     Event { id: 1, city: "Seoul".into(), score: Some(9.5) },
//!     Event { id: 2, city: "Tokyo".into(), score: None },
//!     Event { id: 3, city: "Seoul".into(), score: Some(8.0) },
//! ];
//!
//! let bytes = par1::write_to_bytes(&events)?;
//! let c = EventView::cols();
//! let options = ScanOptions::new()
//!     .with_filter(c.id.gt(1))
//!     .with_filter(c.city.eq("Seoul"));
//!
//! let mut reader = EventView::reader_with(bytes, options)?;
//! let mut matched = Vec::new();
//! while let Some(batch) = reader.next_batch()? {
//!     for row in batch {
//!         let row = row?;
//!         matched.push((row.id, row.city.to_owned()));
//!     }
//! }
//! assert_eq!(matched, vec![(3, "Seoul".to_string())]);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer", feature = "derive")))]
//! # fn main() {}
//! ```
//!
//! ## `ParquetWriter` and `ParquetReader`
//!
//! Enable `writer` and `reader` and add `bytes = "1"` to your dependencies.
//! This example writes a single column to memory and counts the rows on read.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # fn main() -> par1::Result<()> {
//! use std::sync::Arc;
//! use par1::ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
//! use par1::{ParquetReader, ParquetWriter};
//!
//! let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
//! let column = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2, 3]), 0, 3, None)?;
//! let batch = IrBatch::try_new(Arc::clone(&schema), vec![column], 3)?;
//!
//! let mut buf = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut buf, schema)?;
//! writer.write(&batch)?;
//! assert_eq!(writer.finish()?.num_rows(), 3);
//!
//! let mut rows = 0;
//! for batch in ParquetReader::open(bytes::Bytes::from(buf))? {
//!     rows += batch?.num_rows();
//! }
//! assert_eq!(rows, 3);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer")))]
//! # fn main() {}
//! ```
//!
//! For `arrow-rs` `RecordBatch` examples (including column-parallel encoding),
//! see [`par1-arrow`].
//!
//! # Modules
//!
//! - [`row`]: typed row mapping, column codecs ([`row::column`]), compile-time
//!   predicates, and row readers/writers.
//! - [`reader`]: sync, async, and pull-driven Parquet decoding, pruning, and
//!   filter pushdown.
//! - [`writer`]: sequential and column-parallel Parquet encoding and file
//!   framing.
//! - [`io`]: [`ReadAt`], [`AsyncReadAt`], [`AsyncWriteSink`], and [`IoHints`].
//! - [`ir`]: validated, immutable columnar batches, columns, schemas, and
//!   bitmaps.
//! - [`kernel`]: encoding, decoding, compaction, dictionary, and statistics
//!   kernels (`kernel` feature).
//! - [`compress`]: page compression, decompression, and reusable segment
//!   buffers (`compress` feature).
//! - [`format`](mod@format): Parquet wire types, Thrift Compact Protocol,
//!   metadata, and Bloom filters.
//!
//! # Feature flags
//!
//! The default build includes [`format`](mod@format), [`io`], and [`ir`].
//! Enable `full` for typed rows, readers, writers, and the bundled codecs.
//!
//! | Feature | Enables |
//! |---|---|
//! | `full` | `reader`, `writer`, `row`, `codecs`, and `derive` |
//! | `reader` | Sync, async, and pull-driven reader APIs (plus row readers when `row` is enabled) |
//! | `writer` | Sequential and column-parallel writer APIs (plus row writers when `row` is enabled) |
//! | `row` | Typed row mapping, codecs, and predicates (`par1-row`) |
//! | `derive` | `row` and the `ParquetRow`, `ParquetRead`, `ParquetWrite`, and `ParquetSchema` derive macros |
//! | `uuid` | `row` plus `uuid::Uuid` mapping (`IrType::Uuid`, opt-in, excluded from `full`) |
//! | `jiff` | `row` plus `jiff` civil and UTC timestamp mapping (opt-in, excluded from `full`) |
//! | `chrono` | `row` plus `chrono` naive and UTC datetime mapping (opt-in, excluded from `full`) |
//! | `kernel` | Direct re-export of `par1-kernel` |
//! | `compress` | Direct re-export of `par1-compress` |
//! | `codecs` | `snap`, `brotli`, `lz4`, `zstd`, and `flate2-zlib-rs` |
//! | `snap` | `SNAPPY` |
//! | `zstd` | `ZSTD` |
//! | `lz4` | `LZ4_RAW` and `LZ4` |
//! | `brotli` | `BROTLI` |
//! | `flate2-zlib-rs` | `GZIP` with the `zlib-rs` backend |
//! | `flate2-rust_backend` | `GZIP` with the pure-Rust backend |
//!
//! Enable the codecs your files use. Decoding or encoding a page with a
//! disabled codec returns an error. Parquet Modular Encryption, `ALP`,
//! Variant, Geometry, Geography, virtual columns, and content-defined chunking
//! are currently unsupported.
//!
//! [Apache Parquet]: https://parquet.apache.org/
//! [`par1-arrow`]: https://docs.rs/par1-arrow
//! [`par1-object-store`]: https://docs.rs/par1-object-store

#![forbid(unsafe_code)]
// Without optional modules enabled, intra-doc links to their items have no target.
#![cfg_attr(
    not(all(
        feature = "writer",
        feature = "reader",
        feature = "row",
        feature = "derive",
        feature = "compress",
        feature = "kernel"
    )),
    allow(rustdoc::broken_intra_doc_links)
)]

#[cfg(feature = "compress")]
pub use par1_compress as compress;
pub use par1_format as format;
pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
pub use par1_io as io;
pub use par1_io::{AsyncReadAt, AsyncWriteSink, IoFuture, IoHints, ReadAt, WriteFuture};
pub use par1_ir as ir;
pub use par1_ir::pred::{ColumnCondition, ColumnSelector, Predicate, ScalarValue, col};
pub use par1_ir::schema::FieldMatching;
#[cfg(feature = "kernel")]
pub use par1_kernel as kernel;
#[cfg(feature = "reader")]
pub use par1_reader as reader;
#[cfg(feature = "row")]
pub use par1_row as row;
#[cfg(all(feature = "row", any(feature = "reader", feature = "derive")))]
pub use par1_row::ParquetRowView;
#[cfg(all(feature = "row", feature = "reader"))]
pub use par1_row::{AsyncRowReader, RowReader, read_file, read_from_bytes};
#[cfg(all(feature = "row", feature = "writer"))]
pub use par1_row::{AsyncRowWriter, RowWriter, write_file, write_to_bytes, write_to_vec};
#[cfg(feature = "derive")]
pub use par1_row::{ParquetRead, ParquetRow, ParquetSchema, ParquetWrite};
#[cfg(feature = "writer")]
pub use par1_writer as writer;
// The writer and the types of the format that its API takes and returns.
#[cfg(feature = "writer")]
pub use writer::{
    AsyncParquetWriter, AsyncRowGroupWriter, BloomFilterOptions, BloomFilterPosition, BrotliLevel,
    ColumnCloseResult, ColumnDescriptor, ColumnEncoder, ColumnOptions, ColumnPath, Compression,
    CompressionCodec, DataPageVersion, DecodedFooter, DeltaBinaryPackedOptions, EncodedChunk,
    Encoding, FileMetadata, FileProperties, GzipLevel, KeyValue, PageIndexSet, ParquetWriter,
    RowGroupMetadata, RowGroupWriter, SchemaDescriptor, SortingColumn, StatisticsLevel, WriteLeaf,
    WriteMetrics, WriteOptions, ZstdLevel,
};
// The reader.
#[cfg(feature = "reader")]
pub use reader::{
    AsyncParquetReader, BatchFilter, BloomFilterLoader, ColumnChunk, ColumnFilter, Columns,
    DynamicFilter, FetchId, FetchPolicy, Filter, FilterOrder, FooterMode, FooterOptions, GroupRows,
    IndexErrorPolicy, IntoGroupRows, IoBudget, IoFetch, IoIntent, IoRequest, IoScheduler,
    LeafMapping, MemoryUsage, MetadataLoader, OpenOptions, PageIndexKind, PageIndexLoader,
    PageIndexPolicy, PageIndexProvider, ParquetFile, ParquetFooter, ParquetReader, ParquetScan,
    PruningOptions, RangeKind, RequestId, RowGroup, Rows, RowsBuilder, ScanMetrics, ScanOptions,
    ScanPoll, SchemaOptions, SharedPageIndex, SkipReason, SparsePageIndex, StatisticsConverter,
    StatisticsTrustPolicy, Utf8Mode, VirtualColumn, check_bloom_filter,
};

#[cfg(all(test, feature = "writer"))]
mod tests {
    use std::sync::Arc;

    use crate::*;

    /// Every par1 type in a signature of the writer's API is named at the
    /// root: each method is coerced to a function pointer whose type names
    /// them through `crate::`.
    #[test]
    fn root_names_the_writer_api() {
        type Opts = WriteOptions;
        type Col = ColumnOptions;
        type Sink = Vec<u8>;

        // `WriteOptions` & `ColumnOptions`
        let _: fn() -> Opts = Opts::new;
        let _: fn(&Opts) -> Result<()> = Opts::validate;
        let _: fn(Opts, DataPageVersion) -> Opts = Opts::with_data_page_version;
        let _: fn(Opts, BloomFilterPosition) -> Opts = Opts::with_bloom_filter_position;
        let _: fn(Opts, Vec<SortingColumn>) -> Opts = Opts::with_sorting_columns;
        let _: fn(Opts, SchemaDescriptor) -> Opts = Opts::with_parquet_schema;
        let _: fn(Opts, Col) -> Opts = Opts::with_column_defaults;
        let _: fn(Opts, ColumnPath, Col) -> Opts = Opts::with_column;
        let _: fn(Opts, Encoding) -> Opts = Opts::with_encoding;
        let _: fn(Opts, Compression) -> Opts = Opts::with_compression;
        let _: fn(Opts, StatisticsLevel) -> Opts = Opts::with_statistics;
        let _: fn(Opts, Option<BloomFilterOptions>) -> Opts = Opts::with_bloom_filter;
        let _: fn(Opts, DeltaBinaryPackedOptions) -> Opts = Opts::with_delta_binary_packed;
        let _: fn(&Opts) -> DataPageVersion = Opts::data_page_version;
        let _: fn(&Opts) -> BloomFilterPosition = Opts::bloom_filter_position;
        let _: fn(&Opts) -> &[KeyValue] = Opts::key_value_metadata;
        let _: fn(&Opts) -> &[SortingColumn] = Opts::sorting_columns;
        let _: fn(&Opts, &ColumnPath) -> usize = Opts::column_data_page_bytes;
        let _: fn(&Opts, &ColumnPath) -> Option<Encoding> = Opts::column_encoding;
        let _: fn(&Opts, &ColumnPath) -> Compression = Opts::column_compression;
        let _: fn(&Opts, &ColumnPath) -> StatisticsLevel = Opts::column_statistics;
        let _: fn(&Opts, &ColumnPath) -> Option<BloomFilterOptions> = Opts::column_bloom_filter;
        let _: fn(&Opts, &ColumnPath) -> Option<DeltaBinaryPackedOptions> =
            Opts::column_delta_binary_packed;

        let _ = (
            Col::new(),
            BloomFilterOptions::new(),
            DeltaBinaryPackedOptions::new(128, 4),
            Compression::ZSTD(ZstdLevel::default()),
            Compression::GZIP(GzipLevel::default()),
            Compression::BROTLI(BrotliLevel::default()),
        );

        // `ParquetWriter` & `RowGroupWriter`
        let _: fn(Sink, _) -> Result<ParquetWriter<Sink>> = ParquetWriter::try_new;
        let _: fn(Sink, _, Opts) -> Result<ParquetWriter<Sink>> = ParquetWriter::try_new_with;
        let _: fn(&ParquetWriter<Sink>) -> Result<Vec<ColumnEncoder>> =
            ParquetWriter::column_encoders;
        let _: fn(&ParquetWriter<Sink>) -> &[RowGroupMetadata] = ParquetWriter::row_groups;
        let _: fn(&ParquetWriter<Sink>) -> WriteMetrics = ParquetWriter::metrics;
        let _: fn(&mut ParquetWriter<Sink>, &ir::IrBatch) -> Result<()> = ParquetWriter::write;
        let _: fn(&mut ParquetWriter<Sink>) -> Result<()> = ParquetWriter::flush_row_group;
        let _: fn(&mut ParquetWriter<Sink>) -> Result<()> = ParquetWriter::flush;
        let _: fn(&mut ParquetWriter<Sink>, &mut [EncodedChunk]) -> Result<()> =
            ParquetWriter::write_row_group;
        let _: fn(&mut ParquetWriter<Sink>) -> Result<RowGroupWriter<'_, Sink>> =
            ParquetWriter::begin_row_group;
        let _: fn(&mut RowGroupWriter<'_, Sink>, &mut EncodedChunk) -> Result<()> =
            |rg, chunk| rg.append(chunk);
        let _: fn(RowGroupWriter<'_, Sink>) -> Result<()> = |rg| rg.finish();
        let _: fn(ParquetWriter<Sink>) -> Result<FileMetadata> = ParquetWriter::finish;
        let _: fn(ParquetWriter<Sink>) -> Result<(FileMetadata, Sink)> =
            ParquetWriter::finish_into_inner;
        let _: fn(&FileMetadata) -> &DecodedFooter = FileMetadata::footer;

        // `AsyncParquetWriter` & `AsyncWriteSink`
        type AsyncSink = Box<dyn AsyncWriteSink>;
        let _: fn(AsyncSink, _) -> Result<AsyncParquetWriter<AsyncSink>> =
            AsyncParquetWriter::try_new;
        let _: fn(AsyncSink, _, Opts) -> Result<AsyncParquetWriter<AsyncSink>> =
            AsyncParquetWriter::try_new_with;
        let _: fn(&AsyncParquetWriter<AsyncSink>) -> WriteMetrics = AsyncParquetWriter::metrics;
        let _: fn(
            &mut AsyncParquetWriter<AsyncSink>,
        ) -> Result<AsyncRowGroupWriter<'_, AsyncSink>> = AsyncParquetWriter::begin_row_group;
        let _: Option<WriteFuture<'_, ()>> = None;

        // `ColumnEncoder`
        let _: fn(&_, Arc<ColumnDescriptor>, &Opts) -> Result<ColumnEncoder> =
            ColumnEncoder::try_new;
        let _: fn(&_, &SchemaDescriptor, &Opts) -> Result<Vec<ColumnEncoder>> =
            ColumnEncoder::try_new_for_schema;
        let _: fn(&ColumnEncoder) -> &Arc<ColumnDescriptor> = ColumnEncoder::column_descr;
        let _: fn(&mut ColumnEncoder, &WriteLeaf) -> Result<()> = ColumnEncoder::write;
        let _: fn(&mut ColumnEncoder) -> Result<EncodedChunk> = ColumnEncoder::finish_chunk;
        let _: fn(&mut ColumnEncoder, EncodedChunk) = ColumnEncoder::recycle;

        // `EncodedChunk`
        let _: fn(&EncodedChunk) -> Option<&ColumnCloseResult> = EncodedChunk::close_result;
        let _: fn(&mut EncodedChunk) -> Result<ColumnCloseResult> = EncodedChunk::take_close;

        // The descriptor through a re-exported module.
        let _: fn(&Arc<ColumnDescriptor>) -> &format::schema::ColumnDescriptor = |d| d;
        let _: Option<ParquetError> = None;
    }
}

#[cfg(all(test, feature = "reader"))]
mod reader_tests {
    use std::fs::File;

    use crate::*;

    /// Every par1 type in a signature of the reader's main API is named at
    /// the root, as in `root_names_the_writer_api`.
    #[test]
    fn root_names_the_reader_api() {
        type Reader = ParquetReader<File>;

        // `ParquetReader` & `AsyncParquetReader`
        let _: fn(File) -> Result<Reader> = ParquetReader::open;
        let _: fn(File, ScanOptions) -> Result<Reader> = ParquetReader::open_with;
        let _: fn(&File, OpenOptions) -> Result<ParquetFile> = ParquetFile::open;
        let _: fn(&dyn ReadAt, OpenOptions) -> Result<ParquetFile> =
            |source, options| ParquetFile::open(source, options);
        let _: fn(ParquetScan, File) -> Reader = ParquetScan::into_reader;
        let _: fn(&Reader) -> &ParquetFile = ParquetReader::file;
        let _: fn(&Reader) -> ScanMetrics = ParquetReader::metrics;
        let _: fn(Reader) -> File = ParquetReader::into_inner;
        type AsyncReader = AsyncParquetReader<Box<dyn AsyncReadAt>>;
        let _: fn(ParquetScan, Box<dyn AsyncReadAt>) -> AsyncReader =
            ParquetScan::into_async_reader;
        let _: fn(&AsyncReader) -> &ParquetFile = AsyncParquetReader::file;
        let _: fn(&AsyncReader) -> ScanMetrics = AsyncParquetReader::metrics;
        let _: fn(AsyncReader) -> Box<dyn AsyncReadAt> = AsyncParquetReader::into_inner;

        // `ParquetFile` & `ParquetFooter`
        let _: fn(&File, FooterOptions) -> Result<ParquetFooter> = ParquetFooter::open;
        let _: fn(u64, FooterOptions) -> MetadataLoader<ParquetFooter> =
            ParquetFooter::metadata_loader;
        let _: fn(ParquetFooter, SchemaOptions) -> Result<ParquetFile> = ParquetFile::from_footer;
        let _: fn(&ParquetFile) -> &ParquetFooter = ParquetFile::footer;
        let _: fn(&ParquetFile, usize) -> Result<RowGroup<'_>> = ParquetFile::row_group;
        let _: for<'a> fn(&'a RowGroup<'a>, &'static str) -> Result<ColumnChunk<'a>> =
            |rg, sel| rg.column(sel);
        let _: fn(&ParquetFile) -> &LeafMapping = ParquetFile::leaf_mapping;
        let _: fn(&ParquetFile) -> u64 = ParquetFile::file_size;
        let _: fn(_, u64, SchemaOptions) -> Result<ParquetFile> = ParquetFile::from_metadata;
        let _: fn(&ParquetFile, ScanOptions) -> Result<ParquetScan> = ParquetFile::scan;
        let _: fn(u64, OpenOptions) -> MetadataLoader = MetadataLoader::new;
        let _: fn(u64, OpenOptions) -> MetadataLoader = ParquetFile::metadata_loader;
        let _ = (
            OpenOptions::new().with_footer(FooterOptions::new()),
            SchemaOptions::new(),
            FooterMode::Eager,
            Utf8Mode::Strict,
            FieldMatching::Name,
            PageIndexPolicy::Skip,
            IndexErrorPolicy::Fail,
            PageIndexKind::Column,
            SparsePageIndex::default(),
            IoHints::LOCAL,
            IoBudget::new(),
        );

        // `ScanOptions`
        type O = ScanOptions;
        let _: fn() -> O = O::new;
        let _: fn(O, Columns) -> O = O::with_columns;
        let _: fn(O, Vec<VirtualColumn>) -> O = O::with_virtual_columns;
        let _: fn(O, Rows) -> O = O::with_rows;
        let _: fn(O, Filter) -> O = O::with_filter;
        let _: fn(O, ColumnCondition) -> O = O::with_filter;
        let _: fn(O, FilterOrder) -> O = O::with_filter_order;
        let _: fn(O, PruningOptions) -> O = O::with_pruning;
        let _: fn(O, FetchPolicy) -> O = O::with_fetch_policy;
        let _: fn(O, IoHints) -> O = O::with_io_hints;
        let _: fn() -> Rows = Rows::all;
        let _: fn() -> RowsBuilder = Rows::builder;
        let _: fn() -> GroupRows = GroupRows::all;
        fn assert_into_group_rows<T: IntoGroupRows>() {}
        assert_into_group_rows::<GroupRows>();

        // `ParquetScan`
        type S = ParquetScan;
        let _: fn(&mut S, &mut Vec<IoRequest>) = S::drain_requests;
        let _: fn(&mut S, RequestId, _) -> Result<()> = S::complete;
        let _: fn(&mut S) -> Result<ScanPoll<ir::IrBatch>> = S::poll_batch;
        let _: fn(&mut S, &mut Option<ir::IrBatch>) -> Result<ScanPoll<()>> = S::poll_batch_into;
        let _: fn(&S) -> Option<usize> = S::peek_row_group_index;
        let _: fn(&S) -> MemoryUsage = S::memory_usage;
        let _: fn() -> RequestId = RequestId::fresh;
        let _ = (
            IoIntent::Required,
            RangeKind::ColumnChunk,
            SkipReason::OffsetSkipped,
        );
        let _: Option<(IoFetch, FetchId, &dyn ReadAt, &dyn AsyncReadAt)> = None;
        let _: fn(IoHints, IoBudget) -> IoScheduler = IoScheduler::new;
        let _: Option<IoFuture<u64>> = None;

        // Filters and pruning.
        let _: Option<(ColumnSelector, Predicate, ColumnCondition, ScalarValue)> = None;
        let _: fn(&'static str) -> ColumnSelector = col;
        let _: Option<(&dyn ColumnFilter, &dyn BatchFilter)> = None;
        let _: Option<(&dyn DynamicFilter, &dyn PageIndexProvider)> = None;
        type IndexTargets<'a> = &'a [(usize, usize, PageIndexKind)];
        let _: fn(&ParquetFile, IndexTargets, IndexErrorPolicy) -> Result<PageIndexLoader> =
            ParquetFile::page_index_loader;
        type BloomTargets<'a> = &'a [(usize, usize)];
        let _: fn(&ParquetFile, BloomTargets) -> Result<BloomFilterLoader> =
            ParquetFile::bloom_filter_loader;
        // These helpers are available through the `reader` module.
        let _: Option<(
            reader::BloomFilterLoader,
            reader::StatisticsConverter<'_>,
            reader::StatisticsTrustPolicy,
        )> = None;
        let _: Option<(
            reader::Column<'_>,
            reader::ColumnsIter<'_>,
            reader::RowGroupsIter<'_>,
            reader::ColumnChunksIter<'_>,
            reader::RowGroupChunksIter<'_>,
        )> = None;
        let _ = reader::check_bloom_filter;
    }
}
