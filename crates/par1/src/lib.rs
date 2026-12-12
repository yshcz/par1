//! An [Apache Parquet] implementation in Rust with [Apache Arrow]-compatible
//! columnar batches and optional `arrow-rs` adapters.
//!
//! `par1` provides a Parquet writer ([`ParquetWriter`], [`RowGroupWriter`],
//! [`ColumnEncoder`]) and a Parquet reader ([`ParquetReader`],
//! [`AsyncParquetReader`], [`FileDecoder`], [`RowGroupDecoder`]), built on its
//! own Thrift wire format, encoding kernels, and page compression layer.
//!
//! For codebases interoperating with the arrow-rs [`parquet`] crate, the opt-in
//! `compat` feature provides low-overhead metadata and property conversions,
//! along with writer wrappers using `parquet`'s types (converting only at file
//! and row-group boundaries, never per batch or value).
//!
//! # Writing native batches
//!
//! With `writer` and `snap`, write [`ir::IrBatch`] values directly:
//!
//! ```
//! # #[cfg(all(feature = "writer", feature = "snap"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//! use par1::ir::{IrBatch, IrColumn};
//! use par1::ir::column::{ColumnData, Values};
//! use par1::ir::schema::{DataType, Field, Schema};
//! use par1::writer::{Compression, ParquetWriter, WriteOptions};
//!
//! let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
//! let column = IrColumn::new(ColumnData::Int64(Values::Owned(vec![1, 2, 3])), 0, 3, None)?;
//! let batch = IrBatch::new(Arc::clone(&schema), vec![column], 3)?;
//! let options = WriteOptions::new().with_compression(Compression::SNAPPY);
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new_with(&mut file, schema, options)?;
//! writer.write(&batch)?;
//! assert_eq!(writer.finish()?.file_metadata.num_rows, 3);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "writer", feature = "snap")))]
//! # fn main() {}
//! ```
//!
//! # Writing Arrow record batches
//!
//! With `arrow` and `writer`, `arrow::writer::ParquetWriter` writes
//! [`RecordBatch`]es sequentially to any
//! [`std::io::Write`] sink and splits row groups according to
//! [`WriteOptions`] (compression, encodings, Data Page v1/v2, statistics,
//! Page Indexes, Bloom Filters, and optional per-page CRC-32 checksums).
//!
//! ```
//! # #[cfg(all(feature = "arrow", feature = "writer", feature = "snap"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use par1::arrow::writer::{Compression, ParquetWriter, WriteOptions};
//!
//! let schema = Arc::new(Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, true),
//! ]));
//!
//! let batch = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![
//!         Arc::new(Int64Array::from(vec![1, 2, 3])),
//!         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//!     ],
//! )?;
//!
//! let options = WriteOptions::new().with_compression(Compression::SNAPPY);
//!
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new_with(&mut file, schema, options)?;
//! writer.write(&batch)?;
//! let metadata = writer.finish()?;
//!
//! assert_eq!(metadata.file_metadata.num_rows, 3);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "arrow", feature = "writer", feature = "snap")))]
//! # fn main() {}
//! ```
//!
//! # Encoding columns in parallel
//!
//! `ParquetWriter` encodes sequential batches one column after another. To
//! encode Arrow columns on several threads, use the same
//! `arrow::writer::ParquetWriter` to assemble pre-encoded chunks without
//! allocating internal encoder buffers:
//!
//! - Once per file, take one [`ColumnEncoder`] per leaf column from
//!   [`ParquetWriter::column_encoders`]. Keep them until the file is finished:
//!   an encoder reuses its buffers and remembers from one row group to the next
//!   whether dictionary encoding paid off for its column.
//! - For each batch, split every column into its leaves with
//!   `arrow::LeafColumn::compute` and pass each leaf to the encoder of that
//!   column. Encoders are independent and `Send`.
//! - For each row group, take the [`EncodedChunk`] of every encoder, write them
//!   with [`ParquetWriter::write_row_group`] or [`RowGroupWriter::append`], and
//!   hand each chunk back to its encoder.
//!
//! When assembling chunks directly, the caller decides where a row group ends,
//! for example from [`ColumnEncoder::estimated_chunk_size`].
//!
//! ```
//! # #[cfg(all(feature = "arrow", feature = "writer"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # use std::sync::Arc;
//! # use arrow_array::{Int64Array, RecordBatch, StringArray};
//! # use arrow_schema::{DataType, Field, Schema};
//! use par1::arrow::{LeafColumn, writer::ParquetWriter};
//!
//! # let schema = Arc::new(Schema::new(vec![
//! #     Field::new("id", DataType::Int64, false),
//! #     Field::new("name", DataType::Utf8, true),
//! # ]));
//! # let batch = RecordBatch::try_new(
//! #     Arc::clone(&schema),
//! #     vec![
//! #         Arc::new(Int64Array::from(vec![1, 2, 3])),
//! #         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//! #     ],
//! # )?;
//! # let batches = [batch.clone(), batch];
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut file, Arc::clone(&schema))?;
//! let mut encoders = writer.column_encoders()?;
//!
//! // This example writes each batch as one row group.
//! for batch in &batches {
//!     let mut leaves = Vec::with_capacity(encoders.len());
//!     for (field, column) in schema.fields().iter().zip(batch.columns()) {
//!         leaves.extend(LeafColumn::compute(field, column)?);
//!     }
//!
//!     let mut chunks = std::thread::scope(|scope| {
//!         let threads: Vec<_> = encoders
//!             .iter_mut()
//!             .zip(&leaves)
//!             .map(|(encoder, leaf)| {
//!                 scope.spawn(move || {
//!                     encoder.write(leaf)?;
//!                     encoder.finish_chunk()
//!                 })
//!             })
//!             .collect();
//!
//!         threads
//!             .into_iter()
//!             .map(|thread| thread.join().expect("the encoder does not panic"))
//!             .collect::<Result<Vec<_>, _>>()
//!     })?;
//!
//!     writer.write_row_group(&mut chunks)?;
//!     for (encoder, chunk) in encoders.iter_mut().zip(chunks) {
//!         encoder.recycle(chunk);
//!     }
//! }
//!
//! let metadata = writer.finish()?;
//! assert_eq!(metadata.num_row_groups(), 2);
//! assert_eq!(metadata.file_metadata.num_rows, 6);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "arrow", feature = "writer")))]
//! # fn main() {}
//! ```
//!
//! # Reading native or Arrow batches
//!
//! [`ParquetReader`] (with `reader`) drives a [`ReadAt`] source as an
//! iterator of [`ir::IrBatch`] values:
//!
//! ```no_run
//! # #[cfg(feature = "reader")]
//! # fn main() -> par1::Result<()> {
//! for batch in par1::reader::ParquetReader::open(std::fs::File::open("data.parquet")?)? {
//!     println!("{} rows", batch?.row_count());
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "reader"))]
//! # fn main() {}
//! ```
//!
//! With `arrow` and `reader`, use the separate adapter for [`RecordBatch`]es:
//!
//! ```no_run
//! # #[cfg(all(feature = "arrow", feature = "reader"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! for batch in par1::arrow::reader::ParquetReader::open(std::fs::File::open("data.parquet")?)? {
//!     let batch = batch?;
//!     println!("{} rows", batch.num_rows());
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "arrow", feature = "reader")))]
//! # fn main() {}
//! ```
//!
//! Opening a file ([`PreparedMetadata`]) is separate from configuring a read
//! ([`ReadOptions`]: columns, row groups, offset and limit, batch size), so
//! that metadata read once serves many reads. [`FileDecoder`], which
//! [`ParquetReader`] drives, decouples I/O scheduling from decoding so callers
//! with their own I/O loop can drive it directly and decode each
//! [`RowGroupDecoder`] on demand.
//!
//! The reader supports filter pushdown and row-group and page pruning.
//! Virtual columns return [`ParquetError::NYI`] when configured; unsupported
//! encodings such as `ALP` return it when decoded.
//!
//! # Unsupported input
//!
//! A column type or a writer option that is not implemented yet makes
//! [`ParquetWriter::try_new`] and [`ParquetWriter::column_encoders`] return
//! [`ParquetError::NYI`].
//!
//! # Modules
//!
//! - [`writer`]: sequential and column-parallel Parquet writer
//!   ([`ParquetWriter`], [`RowGroupWriter`], [`ColumnEncoder`]).
//! - [`reader`]: runtime-agnostic Parquet decoder and synchronous reader
//!   ([`ParquetReader`], [`FileDecoder`], [`RowGroupDecoder`]).
//! - [`arrow`]: Arrow reader and writer adapters (`arrow::reader`,
//!   `arrow::writer`), bidirectional Arrow ↔ Parquet schema conversion, nested
//!   level computation, and leaf column splitting.
//! - [`ir`]: native columnar batch, column, schema, and bitmap types.
//! - [`kernel`]: encoding, decoding, compaction, dictionary, and byte
//!   statistics kernels (`PLAIN`, `RLE`, bit packing, `DELTA_*`,
//!   `BYTE_STREAM_SPLIT`).
//! - [`compress`]: page compression, decompression, and reusable segment
//!   buffers.
//! - [`format`](mod@format): Parquet wire types, Thrift Compact Protocol
//!   serialization/decoding, page headers, bloom filters, and file framing.
//! - `compat` (feature `compat`): conversions and writer wrappers for
//!   interoperating with the arrow-rs [`parquet`] crate.
//!
//! # Feature flags
//!
//! No features are enabled by default. `format`, `ir`, `kernel`, and
//! `compress` are always available. Features only add APIs: enabling `arrow`
//! never changes the types under `reader`, `writer`, or the crate root.
//!
//! | Feature | Enables |
//! |---|---|
//! | `full` | `reader`, `writer`, `codecs`, and `arrow`; excludes `compat` |
//! | `reader` | Native file, metadata, and row-group reader APIs |
//! | `writer` | Native sequential and column-parallel writer APIs |
//! | `arrow` | Arrow schema and batch conversion; adds `arrow::reader` or `arrow::writer` with the corresponding feature |
//! | `codecs` | `snap`, `brotli`, `lz4`, `zstd`, and `flate2-zlib-rs` |
//! | `snap` | `SNAPPY` |
//! | `zstd` | `ZSTD` |
//! | `lz4` | `LZ4_RAW` and `LZ4` |
//! | `brotli` | `BROTLI` |
//! | `flate2-zlib-rs` | `GZIP` with the `zlib-rs` backend |
//! | `flate2-rust_backend` | `GZIP` with the Rust backend |
//! | `compat` | The `compat` module and a dependency on `parquet`; implies `arrow` and `writer` |
//!
//! Writing or reading with a codec whose feature is disabled returns an
//! error. Encryption is not implemented yet.
//!
//! [Apache Parquet]: https://parquet.apache.org/
//! [Apache Arrow]: https://arrow.apache.org/
//! [`parquet`]: https://docs.rs/parquet/60.2.0/parquet/
//! [`RecordBatch`]: https://docs.rs/arrow-array/60.2.0/arrow_array/struct.RecordBatch.html

// Without the writer or the reader, the links to their types have no target.
#![cfg_attr(
    not(all(feature = "arrow", feature = "writer", feature = "reader")),
    allow(rustdoc::broken_intra_doc_links)
)]

#[cfg(feature = "arrow")]
pub use par1_arrow as arrow;
#[cfg(feature = "compat")]
pub use par1_compat as compat;
pub use par1_compress as compress;
pub use par1_format as format;
pub use par1_format::errors::{ParquetError, Result};
pub use par1_ir as ir;
pub use par1_kernel as kernel;
#[cfg(feature = "reader")]
pub use par1_reader as reader;
#[cfg(feature = "writer")]
pub use par1_writer as writer;
// The writer and the types of the format that its API takes and returns.
#[cfg(feature = "writer")]
pub use writer::{
    AsyncParquetWriter, AsyncRowGroupWriter, AsyncWriteSink, BloomFilterOptions,
    BloomFilterPosition, BrotliLevel, ColumnCloseResult, ColumnDescriptor, ColumnEncoder,
    ColumnOptions, ColumnPath, Compression, CompressionCodec, DataPageVersion,
    DeltaBinaryPackedOptions, EncodedChunk, Encoding, GzipLevel, IrLeaf, KeyValue, ParquetMetaData,
    ParquetWriter, RowGroupMetaData, RowGroupWriter, SchemaDescriptor, SortingColumn,
    StatisticsLevel, WriteFuture, WriteMetrics, WriteOptions, ZstdLevel,
};
// The reader.
#[cfg(feature = "reader")]
pub use reader::{
    AsyncParquetReader, AsyncReadAt, BatchFilter, BloomFilterLoader, ColumnFilter, ColumnPred,
    ColumnTarget, DecodeMetrics, DynamicFilter, FetchId, FetchPolicy, FieldMatching, FileDecoder,
    Filter, FilterMetrics, FilterOrder, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest,
    IoScheduler, LeafMapping, MemoryUsage, MetadataDecoder, OpenOptions, PageIndexLoader,
    PageIndexPolicy, PageIndexProvider, ParquetPageIndex, ParquetReader, PollDecode,
    PreparedMetadata, Projection, PruningOptions, RangeKind, ReadAt, ReadOptions, RequestId,
    RowGroupDecoder, RowGroupReport, RowGroupSpec, RowSelection, RowSelector, ScalarValue,
    SchemaOptions, SkipReason, StatisticsConverter, StatisticsTrustPolicy, Utf8Mode, VirtualColumn,
    check_bloom_filter,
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

        // `WriteOptions`
        let _: fn() -> Opts = Opts::new;
        let _: fn(&Opts) -> Result<()> = Opts::validate;
        let _: fn(Opts, DataPageVersion) -> Opts = Opts::with_data_page_version;
        let _: fn(Opts, BloomFilterPosition) -> Opts = Opts::with_bloom_filter_position;
        let _: fn(Opts, Vec<SortingColumn>) -> Opts = Opts::with_sorting_columns;
        let _: fn(Opts, SchemaDescriptor) -> Opts = Opts::with_parquet_schema;
        let _: fn(Opts, DeltaBinaryPackedOptions) -> Opts = Opts::with_delta_binary_packed;
        let _: fn(Opts, Encoding) -> Opts = Opts::with_encoding;
        let _: fn(Opts, Compression) -> Opts = Opts::with_compression;
        let _: fn(Opts, StatisticsLevel) -> Opts = Opts::with_statistics;
        let _: fn(Opts, Option<BloomFilterOptions>) -> Opts = Opts::with_bloom_filter;
        let _: fn(Opts, ColumnPath, Col) -> Opts = Opts::with_column;
        let _: fn(&Opts) -> DataPageVersion = Opts::data_page_version;
        let _: fn(&Opts) -> BloomFilterPosition = Opts::bloom_filter_position;
        let _: fn(&Opts) -> &[KeyValue] = Opts::key_value_metadata;
        let _: fn(&Opts) -> &[SortingColumn] = Opts::sorting_columns;
        let _: fn(&Opts, &ColumnPath) -> usize = Opts::column_data_page_bytes;
        let _: fn(&Opts, &ColumnPath) -> Option<DeltaBinaryPackedOptions> =
            Opts::column_delta_binary_packed;
        let _: fn(&Opts, &ColumnPath) -> Option<Encoding> = Opts::column_encoding;
        let _: fn(&Opts, &ColumnPath) -> Compression = Opts::column_compression;
        let _: fn(&Opts, &ColumnPath) -> StatisticsLevel = Opts::column_statistics;
        let _: fn(&Opts, &ColumnPath) -> Option<BloomFilterOptions> = Opts::column_bloom_filter;

        // `ColumnOptions` and sub-options.
        let _: fn() -> Col = Col::new;
        let _: fn(Col, Encoding) -> Col = Col::with_encoding;
        let _: fn(Col, Compression) -> Col = Col::with_compression;
        let _: fn(Col, StatisticsLevel) -> Col = Col::with_statistics;
        let _: fn(Col, Option<BloomFilterOptions>) -> Col = Col::with_bloom_filter;
        let _: fn(Col, DeltaBinaryPackedOptions) -> Col = Col::with_delta_binary_packed;
        let _: fn() -> BloomFilterOptions = BloomFilterOptions::new;
        let _: fn(BloomFilterOptions, f64) -> BloomFilterOptions = BloomFilterOptions::with_fpp;
        let _: fn(BloomFilterOptions, u64) -> BloomFilterOptions = BloomFilterOptions::with_ndv;
        let _: fn(usize, usize) -> DeltaBinaryPackedOptions = DeltaBinaryPackedOptions::new;
        let _ = Compression::ZSTD(ZstdLevel::default());
        let _ = Compression::GZIP(GzipLevel::default());
        let _ = Compression::BROTLI(BrotliLevel::default());

        // `ParquetWriter` and `RowGroupWriter`
        let _: fn(Sink, _) -> Result<ParquetWriter<Sink>> = ParquetWriter::try_new;
        let _: fn(Sink, _, Opts) -> Result<ParquetWriter<Sink>> = ParquetWriter::try_new_with;
        let _: fn(&ParquetWriter<Sink>) -> Result<Vec<ColumnEncoder>> =
            ParquetWriter::column_encoders;
        let _: fn(&ParquetWriter<Sink>) -> &[RowGroupMetaData] = ParquetWriter::row_groups;
        let _: fn(&ParquetWriter<Sink>) -> WriteMetrics = ParquetWriter::metrics;
        let _: fn(&mut ParquetWriter<Sink>, String, Option<String>) =
            ParquetWriter::append_metadata;
        let _: fn(&mut ParquetWriter<Sink>, &ir::IrBatch) -> Result<()> = ParquetWriter::write;
        let _: fn(&mut ParquetWriter<Sink>) -> Result<()> = ParquetWriter::flush_row_group;
        let _: fn(&mut ParquetWriter<Sink>, &mut [EncodedChunk]) -> Result<()> =
            ParquetWriter::write_row_group;
        let _: for<'a> fn(&'a mut ParquetWriter<Sink>) -> Result<RowGroupWriter<'a, Sink>> =
            ParquetWriter::begin_row_group;
        let _: fn(&mut RowGroupWriter<'_, Sink>, &mut EncodedChunk) -> Result<()> =
            |rg, chunk| rg.append(chunk);
        let _: fn(RowGroupWriter<'_, Sink>) -> Result<()> = |rg| rg.finish();
        let _: fn(ParquetWriter<Sink>) -> Result<ParquetMetaData> = ParquetWriter::finish;
        let _: fn(ParquetWriter<Sink>) -> Result<(ParquetMetaData, Sink)> =
            ParquetWriter::finish_into_inner;

        // `AsyncParquetWriter`, `AsyncRowGroupWriter`, and `AsyncWriteSink`
        type AsyncSink = Box<dyn AsyncWriteSink>;
        let _: fn(AsyncSink, _) -> Result<AsyncParquetWriter<AsyncSink>> =
            AsyncParquetWriter::try_new;
        let _: fn(AsyncSink, _, Opts) -> Result<AsyncParquetWriter<AsyncSink>> =
            AsyncParquetWriter::try_new_with;
        let _: for<'a> fn(
            &'a mut AsyncParquetWriter<AsyncSink>,
        ) -> Result<AsyncRowGroupWriter<'a, AsyncSink>> = AsyncParquetWriter::begin_row_group;
        let _: Option<WriteFuture<'_, ()>> = None;

        // `ColumnEncoder`
        let _: fn(&_, Arc<ColumnDescriptor>, &Opts) -> Result<ColumnEncoder> =
            ColumnEncoder::try_new;
        let _: fn(&_, &SchemaDescriptor, &Opts) -> Result<Vec<ColumnEncoder>> =
            ColumnEncoder::try_new_for_schema;
        let _: fn(&ColumnEncoder) -> &Arc<ColumnDescriptor> = ColumnEncoder::column_descr;
        let _: fn(&mut ColumnEncoder, &IrLeaf) -> Result<()> = ColumnEncoder::write;
        let _: fn(&mut ColumnEncoder) -> Result<EncodedChunk> = ColumnEncoder::finish_chunk;
        let _: fn(&mut ColumnEncoder, EncodedChunk) = ColumnEncoder::recycle;

        // `EncodedChunk`
        let _: fn(&EncodedChunk) -> Option<&ColumnCloseResult> = EncodedChunk::close_result;
        let _: fn(&mut EncodedChunk) -> Result<ColumnCloseResult> = EncodedChunk::take_close;

        // The descriptor through a re-exported module.
        let _: fn(&Arc<ColumnDescriptor>) -> &format::schema::ColumnDescriptor = |d| d;
        let _: Option<ParquetError> = None;
    }

    #[cfg(feature = "arrow")]
    #[test]
    fn arrow_writer_api_is_separate() {
        use arrow_array::RecordBatch;
        use arrow_schema::SchemaRef;

        use crate::arrow::{LeafColumn, Levels, writer as adapter};
        type ArrowWriter = adapter::ParquetWriter<Vec<u8>>;
        let _: fn(Vec<u8>, SchemaRef) -> Result<ArrowWriter> = ArrowWriter::try_new;
        let _: fn(Vec<u8>, SchemaRef, adapter::WriteOptions) -> Result<ArrowWriter> =
            ArrowWriter::try_new_with;
        let _: fn(&mut ArrowWriter, &RecordBatch) -> Result<()> = ArrowWriter::write;
        let _: fn(&mut adapter::ColumnEncoder, &LeafColumn) -> Result<()> =
            adapter::ColumnEncoder::write;
        let _: fn(&_, &_) -> Result<Vec<LeafColumn>> = LeafColumn::compute;
        let _: fn(&LeafColumn) -> Option<&Arc<Levels>> = LeafColumn::levels;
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

        // `ParquetReader`
        let _: fn(File) -> Result<Reader> = ParquetReader::open;
        let _: fn(File, ReadOptions) -> Result<Reader> = ParquetReader::open_with;
        let _: fn(&File, OpenOptions) -> Result<PreparedMetadata> =
            ParquetReader::<File>::open_metadata;
        let _: fn(File, PreparedMetadata, ReadOptions) -> Result<Reader> =
            ParquetReader::from_metadata;
        let _: fn(File, FileDecoder) -> Reader = ParquetReader::from_decoder;
        let _: fn(&Reader) -> &PreparedMetadata = ParquetReader::metadata;
        let _: fn(&Reader) -> DecodeMetrics = ParquetReader::metrics;
        let _: fn(Reader) -> File = ParquetReader::into_inner;

        // `AsyncParquetReader`
        type AsyncSource = Box<dyn AsyncReadAt>;
        type AsyncReader = AsyncParquetReader<AsyncSource>;
        let _: fn(AsyncSource, FileDecoder) -> AsyncReader = AsyncParquetReader::from_decoder;
        let _: fn(&AsyncReader) -> &PreparedMetadata = AsyncParquetReader::metadata;
        let _: fn(&AsyncReader) -> DecodeMetrics = AsyncParquetReader::metrics;
        let _: fn(AsyncReader) -> AsyncSource = AsyncParquetReader::into_inner;

        // `PreparedMetadata`
        let _: fn(&PreparedMetadata) -> &LeafMapping = PreparedMetadata::leaf_mapping;
        let _: fn(&PreparedMetadata) -> u64 = PreparedMetadata::file_size;
        let _: fn(_, u64, SchemaOptions) -> Result<PreparedMetadata> = PreparedMetadata::try_new;
        let _: fn(u64, OpenOptions) -> MetadataDecoder = MetadataDecoder::new;
        let _ = (
            SchemaOptions::default(),
            Utf8Mode::Strict,
            FieldMatching::Name,
            PageIndexPolicy::Skip,
            ParquetPageIndex::default(),
            IoHints::LOCAL,
            IoBudget::default(),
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
