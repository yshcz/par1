//! A standalone [Apache Parquet] implementation in Rust using native columnar
//! batches, with zero Arrow or async-runtime dependencies (and zero proc-macro
//! dependencies unless the `derive` feature, included in `full`, is enabled).
//!
//! `par1` provides a Parquet writer ([`ParquetWriter`], [`AsyncParquetWriter`],
//! [`ColumnEncoder`]) and a runtime-agnostic Parquet reader ([`ParquetReader`],
//! [`AsyncParquetReader`], [`FileDecoder`], [`RowGroupDecoder`]), built on its
//! own Thrift wire format, encoding kernels, and page compression layer.
//!
//! Ecosystem integrations live in separate, independently versioned crates so
//! external breaking releases do not force core `par1` upgrades:
//!
//! - `par1-arrow`: Arrow `RecordBatch` reader/writer adapters and schema mapping.
//! - `par1-compat`: conversions and writer wrappers using `arrow-rs` `parquet`
//!   types.
//! - `par1-object-store`: `AsyncReadAt` and `AsyncWriteSink` adapters for
//!   `object_store`.
//!
//! # Writing native batches
//!
//! With `writer` and `snap`, write [`ir::IrBatch`] values directly:
//!
//! ```
//! # #[cfg(all(feature = "writer", feature = "snap"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use par1::ir::{IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType};
//! use par1::writer::{Compression, ParquetWriter, WriteOptions};
//!
//! let schema = Arc::new(IrSchema::new(vec![IrField::new("id", IrType::Int64, false)]));
//! let column = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2, 3]), 0, 3, None)?;
//! let batch = IrBatch::try_new(Arc::clone(&schema), vec![column], 3)?;
//! let options = WriteOptions::new().with_compression(Compression::SNAPPY);
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new_with(&mut file, schema, options)?;
//! writer.write(&batch)?;
//! assert_eq!(writer.finish()?.file_metadata().num_rows(), 3);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "writer", feature = "snap")))]
//! # fn main() {}
//! ```
//!
//! For parallel column encoding across threads, obtain per-leaf
//! [`ColumnEncoder`]s via [`ParquetWriter::column_encoders`] (or
//! [`AsyncParquetWriter::column_encoders`]), encode [`WriteLeaf`] values in
//! parallel, assemble each row group with [`ParquetWriter::write_row_group`]
//! or [`ParquetWriter::begin_row_group`], and reuse buffers via
//! [`ColumnEncoder::recycle`].
//!
//! # Reading native batches
//!
//! [`ParquetReader`] (with `reader`) drives a [`ReadAt`] source as an
//! iterator of [`ir::IrBatch`] values; [`AsyncParquetReader`] drives any
//! [`AsyncReadAt`] source asynchronously:
//!
//! ```no_run
//! # #[cfg(feature = "reader")]
//! # fn main() -> par1::Result<()> {
//! for batch in par1::reader::ParquetReader::open(std::fs::File::open("data.parquet")?)? {
//!     println!("{} rows", batch?.num_rows());
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "reader"))]
//! # fn main() {}
//! ```
//!
//! Opening a file ([`PreparedMetadata`]) is separate from configuring a read
//! ([`ReadOptions`]: columns, row groups, offset and limit, batch size), so
//! that metadata read once serves many reads. [`FileDecoder`], which
//! [`ParquetReader`] and [`AsyncParquetReader`] drive, decouples I/O
//! scheduling from decoding so callers with their own I/O loop can drive it
//! directly and decode each [`RowGroupDecoder`] on demand.
//!
//! The reader supports filter pushdown and row-group and page pruning.
//! Virtual columns return [`ParquetErrorKind::NYI`] when configured; unsupported
//! encodings such as `ALP` return it when decoded.
//!
//! # Unsupported input
//!
//! A column type or a writer option that is not implemented yet makes
//! [`ParquetWriter::try_new`] / [`AsyncParquetWriter::try_new`] and
//! [`ColumnEncoder::try_new`] return [`ParquetErrorKind::NYI`].
//!
//! # Modules
//!
//! - [`writer`]: sync and async Parquet writer supporting both sequential
//!   batch encoding and parallel chunk assembly ([`ParquetWriter`],
//!   [`AsyncParquetWriter`], [`RowGroupWriter`], [`AsyncRowGroupWriter`],
//!   [`ColumnEncoder`]).
//! - [`reader`]: runtime-agnostic Parquet decoder with sync and async readers
//!   ([`ParquetReader`], [`AsyncParquetReader`], [`FileDecoder`],
//!   [`RowGroupDecoder`]).
//! - [`row`]: typed row mapping, column codecs ([`row::column`]), and
//!   compile-time predicate handles re-exported from `par1-row`, including
//!   typed row reader/writer drivers when paired with `reader` / `writer`
//!   (`derive` enables `#[derive(ParquetRow)]`, `#[derive(ParquetRead)]`,
//!   `#[derive(ParquetWrite)]`, and `#[derive(ParquetSchema)]`).
//! - [`io`]: runtime-agnostic [`ReadAt`], [`AsyncReadAt`], and
//!   [`AsyncWriteSink`] storage traits re-exported from `par1-io`.
//! - [`ir`]: native columnar batch, column, schema, and bitmap types.
//! - [`kernel`]: encoding, decoding, compaction, dictionary, and byte
//!   statistics kernels (`PLAIN`, `RLE`, bit packing, `DELTA_*`,
//!   `BYTE_STREAM_SPLIT`).
//! - [`compress`]: page compression, decompression, and reusable segment
//!   buffers.
//! - [`format`](mod@format): Parquet wire types, Thrift Compact Protocol
//!   encoding/decoding, page headers, metadata, and bloom filters.
//!
//! # Feature flags
//!
//! No features are enabled by default. Only [`format`](mod@format), [`io`],
//! and [`ir`] are always available; `reader`, `writer`, `row`, `kernel`, and
//! `compress` are opt-in. Every feature works without pulling in external
//! columnar frameworks or an async runtime. For all runtime capabilities
//! without proc-macro dependencies, enable `["reader", "writer", "codecs"]`
//! (plus `"row"` if needed) instead of `full`.
//!
//! | Feature | Enables |
//! |---|---|
//! | `full` | `reader`, `writer`, `row`, `codecs`, and `derive` |
//! | `reader` | Native file, metadata, and row-group reader APIs (plus row readers when `row` is enabled) |
//! | `writer` | Native sequential and column-parallel writer APIs (plus row writers when `row` is enabled) |
//! | `row` | Typed row mapping, codecs, and predicates (`par1-row`) |
//! | `kernel` | Direct re-export of `par1-kernel` |
//! | `compress` | Direct re-export of `par1-compress` |
//! | `derive` | `row` plus `#[derive(ParquetRow, ParquetRead, ParquetWrite, ParquetSchema)]` |
//! | `uuid` | `row` plus `uuid::Uuid` mapping (`IrType::Uuid`) — opt-in, excluded from `full` |
//! | `jiff` | `row` plus `jiff` civil and UTC timestamp mapping — opt-in, excluded from `full` |
//! | `chrono` | `row` plus `chrono` naive and UTC datetime mapping — opt-in, excluded from `full` |
//! | `codecs` | `snap`, `brotli`, `lz4`, `zstd`, and `flate2-zlib-rs` |
//! | `snap` | `SNAPPY` |
//! | `zstd` | `ZSTD` |
//! | `lz4` | `LZ4_RAW` and `LZ4` |
//! | `brotli` | `BROTLI` |
//! | `flate2-zlib-rs` | `GZIP` with the `zlib-rs` backend |
//! | `flate2-rust_backend` | `GZIP` with the Rust backend |
//!
//! Writing or reading with a codec whose feature is disabled returns an
//! error. Encryption is not implemented yet.
//!
//! [Apache Parquet]: https://parquet.apache.org/

#![forbid(unsafe_code)]
// Without optional modules enabled, intra-doc links to their items have no target.
#![cfg_attr(
    not(all(
        feature = "writer",
        feature = "reader",
        feature = "row",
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
#[cfg(feature = "kernel")]
pub use par1_kernel as kernel;
#[cfg(feature = "reader")]
pub use par1_reader as reader;
#[cfg(feature = "row")]
pub use par1_row as row;
#[cfg(all(feature = "row", any(feature = "reader", feature = "derive")))]
pub use par1_row::ParquetRowView;
#[cfg(all(feature = "row", feature = "reader"))]
pub use par1_row::{AsyncRowReader, RowReader, for_each_row, read_file, read_from_bytes};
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
    CompressionCodec, DataPageVersion, DeltaBinaryPackedOptions, EncodedChunk, Encoding, GzipLevel,
    KeyValue, ParquetMetaData, ParquetWriter, RowGroupMetaData, RowGroupWriter, SchemaDescriptor,
    SortingColumn, StatisticsLevel, WriteLeaf, WriteMetrics, WriteOptions, ZstdLevel,
};
// The reader.
#[cfg(feature = "reader")]
pub use reader::{
    AsyncParquetReader, BatchFilter, BloomFilterLoader, ColumnFilter, ColumnPred, ColumnTarget,
    DecodeMetrics, DynamicFilter, FetchId, FetchPolicy, FieldMatching, FileDecoder, Filter,
    FilterMetrics, FilterOrder, IoBudget, IoFetch, IoIntent, IoRequest, IoScheduler, LeafMapping,
    MemoryUsage, MetadataDecoder, OpenOptions, PageIndexLoader, PageIndexPolicy, PageIndexProvider,
    ParquetPageIndex, ParquetReader, PollDecode, PreparedMetadata, Projection, PruningOptions,
    RangeKind, ReadOptions, RequestId, RowGroupDecoder, RowGroupReport, RowGroupSpec, RowSelection,
    RowSelector, ScalarValue, SchemaOptions, SkipReason, StatisticsConverter,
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
        let _: fn(&ParquetWriter<Sink>) -> &[RowGroupMetaData] = ParquetWriter::row_groups;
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
        let _: fn(ParquetWriter<Sink>) -> Result<ParquetMetaData> = ParquetWriter::finish;
        let _: fn(ParquetWriter<Sink>) -> Result<(ParquetMetaData, Sink)> =
            ParquetWriter::finish_into_inner;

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
        let _: fn(File, ReadOptions) -> Result<Reader> = ParquetReader::open_with;
        let _: fn(&File, OpenOptions) -> Result<PreparedMetadata> = ParquetReader::open_metadata;
        let _: fn(&dyn ReadAt, OpenOptions) -> Result<PreparedMetadata> =
            |source, options| ParquetReader::open_metadata(source, options);
        let _: fn(File, PreparedMetadata, ReadOptions) -> Result<Reader> =
            ParquetReader::from_metadata;
        let _: fn(File, FileDecoder) -> Reader = ParquetReader::from_decoder;
        let _: fn(&Reader) -> &PreparedMetadata = ParquetReader::metadata;
        let _: fn(&Reader) -> DecodeMetrics = ParquetReader::metrics;
        let _: fn(Reader) -> File = ParquetReader::into_inner;
        type AsyncReader = AsyncParquetReader<Box<dyn AsyncReadAt>>;
        let _: fn(Box<dyn AsyncReadAt>, PreparedMetadata, ReadOptions) -> Result<AsyncReader> =
            AsyncParquetReader::from_metadata;
        let _: fn(Box<dyn AsyncReadAt>, FileDecoder) -> AsyncReader =
            AsyncParquetReader::from_decoder;
        let _: fn(&AsyncReader) -> &PreparedMetadata = AsyncParquetReader::metadata;
        let _: fn(&AsyncReader) -> DecodeMetrics = AsyncParquetReader::metrics;
        let _: fn(AsyncReader) -> Box<dyn AsyncReadAt> = AsyncParquetReader::into_inner;

        // `PreparedMetadata`
        let _: fn(&PreparedMetadata) -> &LeafMapping = PreparedMetadata::leaf_mapping;
        let _: fn(&PreparedMetadata) -> u64 = PreparedMetadata::file_size;
        let _: fn(_, u64, SchemaOptions) -> Result<PreparedMetadata> = PreparedMetadata::try_new;
        let _: fn(u64, OpenOptions) -> MetadataDecoder = MetadataDecoder::new;
        let _ = (
            OpenOptions::new(),
            SchemaOptions::new(),
            Utf8Mode::Strict,
            FieldMatching::Name,
            PageIndexPolicy::Skip,
            ParquetPageIndex::default(),
            IoHints::LOCAL,
            IoBudget::new(),
        );

        // `ReadOptions`
        type O = ReadOptions;
        let _: fn() -> O = O::new;
        let _: fn(O, Projection) -> O = O::with_projection;
        let _: fn(O, Vec<VirtualColumn>) -> O = O::with_virtual_columns;
        let _: fn(O, Vec<RowGroupSpec>) -> O = O::with_row_group_specs;
        let _: fn(O, Filter) -> O = O::with_filter;
        let _: fn(O, FilterOrder) -> O = O::with_filter_order;
        let _: fn(O, PruningOptions) -> O = O::with_pruning;
        let _: fn(O, FetchPolicy) -> O = O::with_fetch_policy;
        let _: fn(O, IoHints) -> O = O::with_io_hints;
        let _: fn(PreparedMetadata, O) -> Result<FileDecoder> = FileDecoder::try_new;
        let _: fn(usize) -> RowSelection = RowSelection::all;
        let _: fn(Vec<RowSelector>) -> RowSelection = RowSelection::from_selectors;

        // `FileDecoder` and `RowGroupDecoder`
        type D = FileDecoder;
        let _: fn(&mut D, &mut Vec<IoRequest>) = D::drain_requests;
        let _: fn(&mut D, RequestId, _) -> Result<()> = D::complete;
        let _: fn(&mut D) -> Result<PollDecode<RowGroupDecoder>> = D::poll_row_group;
        let _: fn(&mut D, RowGroupReport) = D::report_row_group;
        let _: fn(&D) -> MemoryUsage = D::memory_usage;
        let _: fn(RowGroupDecoder) -> RowGroupReport = RowGroupDecoder::into_report;
        let _: fn(&FilterMetrics) -> u64 = FilterMetrics::rows_dropped;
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
        let _: Option<(ColumnTarget, ColumnPred, ScalarValue)> = None;
        let _: Option<(&dyn ColumnFilter, &dyn BatchFilter)> = None;
        let _: Option<(&dyn DynamicFilter, &dyn PageIndexProvider)> = None;
        type Targets<'a> = &'a [(usize, usize)];
        let _: fn(&PreparedMetadata, Targets, bool, bool) -> Result<PageIndexLoader> =
            PageIndexLoader::new;
        // These helpers are available through the `reader` module.
        let _: Option<(
            reader::BloomFilterLoader,
            reader::StatisticsConverter,
            reader::StatisticsTrustPolicy,
        )> = None;
        let _ = reader::check_bloom_filter;
    }
}
