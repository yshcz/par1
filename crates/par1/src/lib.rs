//! par1 is a standalone [Apache Parquet] implementation in Rust.
//!
//! # Overview
//!
//! All read and write APIs operate on columnar batches over synchronous or
//! asynchronous [I/O](#io-and-storage).
//!
//! | Representation | API | Crate |
//! |---|---|---|
//! | Typed Rust structs | [Rust structs](#rust-structs) | `par1` |
//! | Native columnar batches (`IrBatch`) | [Native columnar batches](#native-columnar-batches) | `par1` |
//! | `arrow-rs` `RecordBatch` | [Apache Arrow interoperability](#apache-arrow-interoperability) | [`par1-arrow`] |
//!
//! Reading and writing are [opt-in](#feature-flags). The examples below use
//! `full` to enable both, along with derive macros and compression codecs.
//!
//! ```toml
//! [dependencies]
//! par1 = { version = "0.2.0", features = ["full"] }
//! ```
//!
//! # Rust structs
//!
//! Derive [`ParquetRow`] to write and read the same Rust struct. This example
//! writes a Parquet file in memory and reads it back as a `Vec<Event>`.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer", feature = "derive"))]
//! # fn main() -> par1::Result<()> {
//! use par1::ParquetRow;
//!
//! #[derive(Debug, PartialEq, ParquetRow)]
//! struct Event {
//!     id: i64,
//!     city: String,
//! }
//!
//! let events = vec![
//!     Event { id: 1, city: "Seoul".into() },
//!     Event { id: 2, city: "Tokyo".into() },
//! ];
//!
//! let bytes = par1::write_to_bytes(&events)?;
//! let decoded = par1::read_from_bytes::<Event>(bytes)?;
//! assert_eq!(decoded, events);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer", feature = "derive")))]
//! # fn main() {}
//! ```
//!
//! For files on disk, use [`write_file`] and [`read_file`]. To process one
//! batch at a time, use [`RowReader`] and [`RowWriter`].
//!
//! ## Filtering and borrowing rows
//!
//! The fields of the target struct determine which columns are projected.
//! Using the events above, this example filters on `id` while projecting only
//! `city`. Importing [`ParquetRowView`] exposes `reader` and `reader_with`
//! (and their async equivalents) on derived structs. Borrowed fields such as
//! `&str` remain valid until the next batch is read; values retained across
//! batches must be copied.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer", feature = "derive"))]
//! # fn main() -> par1::Result<()> {
//! # #[derive(par1::ParquetRow)]
//! # struct Event { id: i64, city: String }
//! # let events = vec![
//! #     Event { id: 1, city: "Seoul".into() },
//! #     Event { id: 2, city: "Tokyo".into() },
//! # ];
//! use par1::{ParquetRead, ParquetRowView, ScanOptions};
//!
//! #[derive(ParquetRead)]
//! struct City<'a> {
//!     city: &'a str,
//! }
//!
//! let bytes = par1::write_to_bytes(&events)?;
//! let options = ScanOptions::new().with_filter(Event::cols().id.gt(1));
//! let mut reader = City::reader_with(bytes, options)?;
//!
//! let mut cities = Vec::new();
//! while let Some(batch) = reader.next_batch()? {
//!     for row in batch {
//!         cities.push(row?.city.to_owned());
//!     }
//! }
//! assert_eq!(cities, ["Tokyo"]);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer", feature = "derive")))]
//! # fn main() {}
//! ```
//!
//! For owned row types, [`RowReader`] implements [`Iterator`] directly.
//! Borrowed views are read per batch via [`RowReader::next_batch`], which
//! recycles batch buffers on the next call.
//!
//! # Native columnar batches
//!
//! [`ParquetReader`] yields one [`ir::IrBatch`] per iteration, which
//! [`ParquetWriter`] accepts directly. This example copies only the `id`
//! column for rows with `score >= 90` into a new Parquet file.
//!
//! ```no_run
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # fn main() -> par1::Result<()> {
//! use std::fs::File;
//! use par1::{Columns, ParquetReader, ParquetWriter, ScanOptions, col};
//!
//! let options = ScanOptions::new()
//!     .with_columns(Columns::names(["id"]))
//!     .with_filter(col("score").ge(90i64));
//!
//! let reader = ParquetReader::open_with(File::open("scores.parquet")?, options)?;
//! let mut writer = ParquetWriter::try_new(
//!     File::create("selected.parquet")?,
//!     reader.schema().clone(),
//! )?;
//! for batch in reader {
//!     writer.write(&batch?)?;
//! }
//! writer.finish()?;
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer")))]
//! # fn main() {}
//! ```
//!
//! To reuse a file's footer and schema, open a [`ParquetFile`] once and call
//! [`ParquetFile::scan`] with different [`ScanOptions`]. For parallel reads,
//! give each scan a separate set of [`Rows::row_groups`]. For parallel writes,
//! use [`ParquetWriter::column_encoders`].
//!
//! ## Original row positions
//!
//! Rows and row groups are numbered from zero in the original file.
//! Filtering or reading groups out of order preserves those numbers.
//!
//! - Use [`Rows::exclude_indices`] to skip known positions, such as deleted rows.
//! - Use [`row_number`] or [`row_group_index`] in a filter without adding a
//!   column to the output.
//! - Add a [`VirtualColumn`] to include positions in each batch.
//!
//! Before polling, [`ParquetScan::planned_row_range`] gives a single range
//! covering the selected rows, including any gaps.
//!
//! # Apache Arrow interoperability
//!
//! The [reader][Arrow reader] and [writer][Arrow writer] in [`par1-arrow`]
//! mirror the native API using `arrow-rs` `RecordBatch` values. [Zero-copy
//! conversion] wraps decoded native buffers in Arrow arrays without copying
//! the column data. The native reader and writer have no Arrow dependency.
//!
//! See the [`par1-arrow`] documentation for [reading][Arrow reading] and
//! [writing][Arrow writing] `RecordBatch` examples (including column-parallel
//! encoding).
//!
//! # I/O and storage
//!
//! | I/O | Read from | Write to |
//! |---|---|---|
//! | Synchronous | [`ReadAt`] (e.g. [`std::fs::File`] or `bytes::Bytes`) | [`std::io::Write`] |
//! | Asynchronous | [`AsyncReadAt`] | [`AsyncWriteSink`] |
//! | [`par1-object-store`] | [`ObjectStoreReader`] | [`ObjectStoreWriter`] |
//!
//! Async readers and writers are runtime-agnostic. [`par1-object-store`]
//! implements [`AsyncReadAt`] and [`AsyncWriteSink`] over `object_store`.
//! [`ParquetScan`] performs no I/O itself and can be driven directly by a
//! custom I/O loop instead of the built-in sync or async drivers.
//!
//! # Feature flags
//!
//! No features are enabled by default (only [`format`](mod@format), [`io`],
//! and [`ir`] are included). Enable `full` or individual features from the
//! table below.
//!
//! | Feature | Enables |
//! |---|---|
//! | `full` | `reader`, `writer`, `row`, `codecs`, and `derive` |
//! | `reader` | Sync, async, and pull-driven reader APIs (plus row readers when `row` is enabled) |
//! | `writer` | Sequential and column-parallel writer APIs (plus row writers when `row` is enabled) |
//! | `row` | Typed row mapping, codecs, and predicates (`par1-row`) |
//! | `derive` | `row` and the [`ParquetRow`], [`ParquetRead`], [`ParquetWrite`], and [`ParquetSchema`] derive macros |
//! | `uuid` | `row` plus `uuid::Uuid` mapping (`IrType::Uuid`, opt-in, excluded from `full`) |
//! | `jiff` | `row` plus `jiff` civil and UTC timestamp mapping (opt-in, excluded from `full`) |
//! | `chrono` | `row` plus `chrono` naive and UTC datetime mapping (opt-in, excluded from `full`) |
//! | `codecs` | `snap`, `brotli`, `lz4`, `zstd`, and `flate2-zlib-rs` |
//! | `snap` | `SNAPPY` |
//! | `zstd` | `ZSTD` |
//! | `lz4` | `LZ4_RAW` and `LZ4` |
//! | `brotli` | `BROTLI` |
//! | `flate2-zlib-rs` | `GZIP` with the `zlib-rs` backend |
//! | `flate2-rust_backend` | `GZIP` with the pure-Rust backend |
//! | `kernel` | Direct re-export of `par1-kernel` (low-level, opt-in, excluded from `full`) |
//! | `compress` | Direct re-export of `par1-compress` (low-level, opt-in, excluded from `full`; use `codecs` or individual codec flags for compressed files) |
//!
//! Decoding or encoding a page compressed with a disabled codec returns an
//! error. Apache Arrow and `object_store` integrations are provided by the
//! separate [`par1-arrow`] and [`par1-object-store`] crates rather than
//! feature flags on `par1`.
//!
//! Parquet Modular Encryption, `ALP`, Variant, and
//! content-defined chunking are currently unsupported.
//!
//! # Modules
//!
//! | Module | Feature | Contents |
//! |---|---|---|
//! | [`row`] | `row` | Rust type mappings, [column codecs](row::column), typed filters, and row I/O |
//! | [`reader`] | `reader` | Parquet scans, decoding, pruning, and filter pushdown |
//! | [`writer`] | `writer` | Sequential and column-parallel encoding and file framing |
//! | [`io`] | default | Storage traits and [`IoHints`] |
//! | [`ir`] | default | Immutable batches, columns, schemas, and bitmaps |
//! | [`format`](mod@format) | default | Parquet wire types, Thrift Compact Protocol, metadata, and Bloom filters |
//! | [`kernel`] | `kernel` | Low-level encoding, decoding, compaction, dictionary, and statistics kernels |
//! | [`compress`] | `compress` | Low-level page compression, decompression, and reusable buffers |
//!
//! [Apache Parquet]: https://parquet.apache.org/
//! [`par1-arrow`]: https://docs.rs/par1-arrow
//! [Arrow reader]: https://docs.rs/par1-arrow/latest/par1_arrow/reader/
//! [Arrow writer]: https://docs.rs/par1-arrow/latest/par1_arrow/writer/
//! [Arrow reading]: https://docs.rs/par1-arrow/latest/par1_arrow/#reading-arrow-record-batches
//! [Arrow writing]: https://docs.rs/par1-arrow/latest/par1_arrow/#writing-arrow-record-batches
//! [Zero-copy conversion]: https://docs.rs/par1-arrow/latest/par1_arrow/convert/
//! [`par1-object-store`]: https://docs.rs/par1-object-store
//! [`ObjectStoreReader`]: https://docs.rs/par1-object-store/latest/par1_object_store/struct.ObjectStoreReader.html
//! [`ObjectStoreWriter`]: https://docs.rs/par1-object-store/latest/par1_object_store/struct.ObjectStoreWriter.html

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
pub use par1_format::geospatial::{BoundingBox, GeospatialStatistics};
pub use par1_io as io;
pub use par1_io::{AsyncReadAt, AsyncWriteSink, IoFuture, IoHints, ReadAt, WriteFuture};
pub use par1_ir as ir;
pub use par1_ir::pred::{
    Collation, ColumnPredicate, ColumnSelector, ColumnStep, FilterExpr, FloatComparison,
    PredicateSemantics, ScalarValue, ValuePredicate, col, row_group_index, row_number,
};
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
    Encoding, FileMetadata, FileProperties, GeoStatsAccumulator, GzipLevel, KeyValue, PageIndexSet,
    ParquetWriter, RowGroupMetadata, RowGroupWriter, SchemaDescriptor, SortingColumn,
    StatisticsLevel, WriteLeaf, WriteMetrics, WriteOptions, ZstdLevel,
};
// The reader.
#[cfg(feature = "reader")]
pub use reader::{
    AdaptiveFeedback, AsyncParquetReader, BatchFilter, BloomFilterLoader, ColumnChunk,
    ColumnFilter, Columns, CompiledCondition, DynamicPredicate, DynamicPredicateSource, FetchId,
    FetchPolicy, FilterOrder, FooterMode, FooterOptions, GroupRows, IndexErrorPolicy,
    IntoGroupRows, IoBudget, IoFetch, IoIntent, IoRequest, IoScheduler, LeafMapping, MemoryUsage,
    MetadataLoader, OpenOptions, PageIndexKind, PageIndexLoader, PageIndexPolicy,
    PageIndexProvider, ParquetFile, ParquetFooter, ParquetReader, ParquetScan, PredicateSnapshot,
    PruningOptions, RangeKind, RequestId, RowGroup, Rows, RowsBuilder, ScanFilter, ScanMetrics,
    ScanOptions, ScanPoll, SchemaOptions, SharedPageIndex, SkipReason, SparsePageIndex,
    StatisticsConverter, StatisticsTrustPolicy, Utf8Mode, VirtualColumn, check_bloom_filter,
    geography_bbox_may_intersect, geometry_bbox_may_intersect, prune_row_groups_by_bbox,
    row_group_may_match_bbox,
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
        type GeoStatsFn = fn(&ColumnDescriptor) -> Option<Box<dyn GeoStatsAccumulator>>;
        let _: fn(Opts, GeoStatsFn) -> Opts = Opts::with_geo_stats::<GeoStatsFn>;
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
        let _: fn(&Opts) -> bool = Opts::has_custom_geo_stats;
        let _: Option<&dyn GeoStatsAccumulator> = None;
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
        let _: fn(&ParquetFooter, std::ops::Range<u64>) -> Result<Vec<usize>> =
            ParquetFooter::row_groups_in_byte_range;
        let _: fn(&ParquetFile, usize) -> Result<RowGroup<'_>> = ParquetFile::row_group;
        let _: fn(&RowGroup<'_>) -> Option<i64> = |rg| rg.total_compressed_size();
        let _: fn(&RowGroup<'_>) -> Result<i64> = |rg| rg.row_index_offset();
        let _: for<'a> fn(&'a RowGroup<'a>, &'static str) -> Result<ColumnChunk<'a>> =
            |rg, sel| rg.column(sel);
        let _: fn(&ParquetFile) -> &LeafMapping = ParquetFile::leaf_mapping;
        let _: fn(&ParquetFile) -> u64 = ParquetFile::file_size;
        let _: fn(&ParquetFile, &ir::IrSchema) -> Result<ParquetFile> =
            ParquetFile::with_schema_hint;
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
        let _: fn(O, VirtualColumn) -> O = O::with_virtual_column;
        let _: fn(O, Vec<VirtualColumn>) -> O = O::with_virtual_columns;
        let _: fn(O, [VirtualColumn; 0]) -> O = O::with_virtual_columns;
        let _: fn(&'static str, i64) -> VirtualColumn = VirtualColumn::row_number_with_offset;
        let _: fn(&VirtualColumn) -> &ir::IrField = VirtualColumn::field;
        let _: fn(&VirtualColumn) -> Option<i64> = VirtualColumn::row_number_offset;
        let _: fn(O, Rows) -> O = O::with_rows;
        let _: fn(O, ScanFilter) -> O = O::with_filter;
        let _: fn(O, ColumnPredicate) -> O = O::with_filter;
        let _: fn(O, DynamicPredicate) -> O = O::with_filter;
        let _: fn(O, FilterOrder) -> O = O::with_filter_order;
        let _: fn(O, PredicateSemantics) -> O = O::with_predicate_semantics;
        let _: fn(O, FloatComparison) -> O = O::with_float_comparison;
        let _: fn(O, Collation) -> O = O::with_collation;
        let _: fn(&O) -> PredicateSemantics = O::predicate_semantics;
        let _: fn(&O) -> FloatComparison = O::float_comparison;
        let _: fn(&O) -> Collation = O::collation;
        let _: fn(O, PruningOptions) -> O = O::with_pruning;
        let _: fn(O, FetchPolicy) -> O = O::with_fetch_policy;
        let _ = (
            FetchPolicy::Adaptive,
            FetchPolicy::Eager,
            FetchPolicy::FilterFirst,
        );
        let _: fn(FilterExpr) -> ScanFilter = ScanFilter::expr;
        let _: fn(&'static str, std::sync::Arc<dyn DynamicPredicateSource>) -> ScanFilter =
            ScanFilter::dynamic;
        let _: fn(&'static str, std::sync::Arc<dyn ColumnFilter>) -> ScanFilter =
            ScanFilter::column;
        let _: fn(Columns, std::sync::Arc<dyn BatchFilter>) -> ScanFilter = ScanFilter::batch;
        let _: fn(&FilterExpr) -> Option<&ColumnPredicate> = FilterExpr::as_predicate;
        let _: fn(O, IoHints) -> O = O::with_io_hints;
        let _: fn(O, AdaptiveFeedback) -> O = O::with_adaptive_feedback;
        let _: fn() -> Rows = Rows::all;
        let _: fn(std::ops::Range<u64>) -> Rows = Rows::exclude_range;
        let _: fn(std::ops::RangeFull) -> Rows = Rows::exclude_range;
        let _: fn([u64; 0]) -> Rows = Rows::exclude_indices;
        let _: fn([std::ops::Range<u64>; 0]) -> Rows = Rows::exclude_ranges;
        let _: fn(ir::BitBuf) -> Rows = Rows::exclude_mask;
        let _: fn() -> RowsBuilder = Rows::builder;
        let _: fn() -> GroupRows = GroupRows::all;
        let _: fn(std::ops::Range<usize>) -> GroupRows = GroupRows::exclude_range;
        let _: fn(std::ops::RangeFull) -> GroupRows = GroupRows::exclude_range;
        let _: fn([usize; 0]) -> GroupRows = GroupRows::exclude_indices;
        let _: fn([std::ops::Range<usize>; 0]) -> GroupRows = GroupRows::exclude_ranges;
        let _: fn(ir::BitBuf) -> GroupRows = GroupRows::exclude_mask;
        fn assert_into_group_rows<T: IntoGroupRows>() {}
        assert_into_group_rows::<GroupRows>();

        // `ParquetScan`
        type S = ParquetScan;
        let _: fn(&mut S, &mut Vec<IoRequest>) = S::drain_requests;
        let _: fn(&mut S, RequestId, _) -> Result<()> = S::complete;
        let _: fn(&mut S) -> Result<ScanPoll<ir::IrBatch>> = S::poll_batch;
        let _: fn(&mut S, &mut Option<ir::IrBatch>) -> Result<ScanPoll<()>> = S::poll_batch_into;
        let _: fn(&S) -> Option<usize> = S::peek_row_group_index;
        let _: fn(&S) -> Result<Option<std::ops::Range<u64>>> = S::planned_row_range;
        let _: fn(&S) -> &AdaptiveFeedback = S::adaptive_feedback;
        let _: fn(&mut AdaptiveFeedback, &AdaptiveFeedback) = AdaptiveFeedback::merge;
        let _: fn(&Reader) -> &AdaptiveFeedback = ParquetReader::adaptive_feedback;
        let _: fn(&AsyncReader) -> &AdaptiveFeedback = AsyncParquetReader::adaptive_feedback;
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
        let _: Option<(
            ColumnSelector,
            ValuePredicate,
            ColumnPredicate,
            FilterExpr,
            ScalarValue,
            PredicateSnapshot,
        )> = None;
        let _: fn(&ParquetFile, &ColumnSelector, &[VirtualColumn]) -> Result<ir::IrType> =
            ParquetFile::filter_value_type;
        let _: fn(u64, Option<ValuePredicate>) -> PredicateSnapshot = PredicateSnapshot::new;
        let _: fn(PredicateSnapshot, bool) -> PredicateSnapshot =
            PredicateSnapshot::with_null_allowed;
        let _: fn(&ir::IrType, &ValuePredicate, bool) -> Result<CompiledCondition> =
            CompiledCondition::compile;
        let _: fn(&CompiledCondition) -> bool = CompiledCondition::passes_null;
        let _: fn(
            &CompiledCondition,
            &ir::IrColumn,
            Option<ir::BitSlice<'_>>,
        ) -> Result<ir::BitBuf> = CompiledCondition::evaluate;
        let _: fn(&'static str) -> ColumnSelector = col;
        let _: fn() -> ColumnSelector = row_number;
        let _: fn() -> ColumnSelector = row_group_index;
        let _: Option<(&dyn ColumnFilter, &dyn BatchFilter)> = None;
        let _: Option<(
            &dyn DynamicPredicateSource,
            DynamicPredicate,
            &dyn PageIndexProvider,
        )> = None;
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
        let _: fn(&BoundingBox, &BoundingBox) -> bool = geometry_bbox_may_intersect;
        let _: fn(&BoundingBox, &BoundingBox) -> bool = geography_bbox_may_intersect;
        let _: fn(
            &ColumnChunk<'_>,
            &format::schema::ColumnDescriptor,
            &BoundingBox,
            bool,
        ) -> Result<bool> = row_group_may_match_bbox;
        let _: fn(&ParquetFile, &'static str, &BoundingBox, bool) -> Result<Vec<bool>> =
            prune_row_groups_by_bbox;
        type GeoStatsList = Vec<Option<GeospatialStatistics>>;
        let _: fn(&StatisticsConverter<'_>, &[usize]) -> Result<GeoStatsList> =
            |c, rgs| c.row_group_geospatial_statistics(rgs);
        type BboxKeepFn =
            for<'a> fn(&StatisticsConverter<'a>, &[usize], &BoundingBox, bool) -> Result<Vec<bool>>;
        let _: BboxKeepFn = |c, rgs, q, n| c.row_group_bbox_may_intersect(rgs, q, n);
    }
}
