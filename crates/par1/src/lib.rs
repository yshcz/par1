//! An [Apache Parquet] implementation in Rust with native columnar batches
//! and optional [Apache Arrow] adapters.
//!
//! `par1` provides a Parquet writer ([`ParquetWriter`], [`FileWriter`],
//! [`ColumnEncoder`]) and a runtime-agnostic Parquet reader ([`ParquetReader`],
//! [`FileDecoder`], [`RowGroupDecoder`]), built on its own Thrift wire format,
//! encoding kernels, and page compression layer.
//!
//! For codebases interoperating with the arrow-rs [`parquet`] crate, the opt-in
//! `compat` feature provides low-overhead metadata and property conversions,
//! along with writer wrappers using `parquet`'s types (converting only at file
//! and row-group boundaries, never per batch or value).
//!
//! # Writing record batches
//!
//! [`ParquetWriter`] writes [`RecordBatch`]es sequentially to any
//! [`std::io::Write`] sink and splits row groups according to
//! [`WriterProperties`] (compression, encodings, Data Page v1/v2, statistics,
//! Page Indexes, Bloom Filters, and optional per-page CRC-32 checksums).
//!
//! ```
//! # #[cfg(all(feature = "arrow", feature = "writer", feature = "snap"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use par1::{Compression, ParquetWriter, WriterProperties};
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
//! let props = WriterProperties::builder()
//!     .set_compression(Compression::SNAPPY)
//!     .build();
//!
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut file, schema, Some(props))?;
//! writer.write(&batch)?;
//! let metadata = writer.close()?;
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
//! [`ParquetWriter`] encodes one column after another. To encode columns on
//! several threads, use [`FileWriter`], which only assembles the file and
//! leaves the encoding to the caller:
//!
//! - Once per file, take one [`ColumnEncoder`] per leaf column from
//!   [`FileWriter::column_encoders`]. Keep them until the file is closed: an
//!   encoder reuses its buffers and remembers from one row group to the next
//!   whether dictionary encoding paid off for its column.
//! - For each batch, split every column into its leaves with
//!   [`LeafColumn::compute`] and pass each leaf to the encoder of that
//!   column. Encoders are independent and `Send`.
//! - For each row group, take the [`EncodedChunk`] of every encoder, append
//!   the chunks in column order, and hand each chunk back to its encoder.
//!
//! [`FileWriter`] does not split row groups. The caller decides where a row
//! group ends, for example from [`ColumnEncoder::estimated_chunk_size`].
//!
//! ```
//! # #[cfg(all(feature = "arrow", feature = "writer"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # use std::sync::Arc;
//! # use arrow_array::{Int64Array, RecordBatch, StringArray};
//! # use arrow_schema::{DataType, Field, Schema};
//! use par1::{FileWriter, LeafColumn};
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
//! let mut writer = FileWriter::try_new(&mut file, Arc::clone(&schema), None)?;
//! let mut encoders = writer.column_encoders()?;
//!
//! // This example writes each batch as one row group.
//! for batch in &batches {
//!     let mut leaves = Vec::with_capacity(encoders.len());
//!     for (field, column) in schema.fields().iter().zip(batch.columns()) {
//!         leaves.extend(LeafColumn::compute(field, column)?);
//!     }
//!
//!     let chunks = std::thread::scope(|scope| {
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
//!     writer.start_row_group()?;
//!     for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
//!         writer.append_chunk(&mut chunk)?;
//!         encoder.recycle(chunk);
//!     }
//!     writer.close_row_group()?;
//! }
//!
//! let metadata = writer.close()?;
//! assert_eq!(metadata.num_row_groups(), 2);
//! assert_eq!(metadata.file_metadata.num_rows, 6);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "arrow", feature = "writer")))]
//! # fn main() {}
//! ```
//!
//! # Reading record batches
//!
//! [`ParquetReader`] (with the `reader` feature) reads a file from a
//! [`ReadAt`] source (a [`std::fs::File`], `bytes::Bytes`, ...) as an
//! iterator of [`RecordBatch`]es:
//!
//! ```no_run
//! # #[cfg(all(feature = "arrow", feature = "reader"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! for batch in par1::ParquetReader::open(std::fs::File::open("data.parquet")?)? {
//!     let batch = batch?;
//!     println!("{} rows", batch.num_rows());
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "arrow", feature = "reader")))]
//! # fn main() {}
//! ```
//!
//! Opening a file ([`ReaderMetadata`]) is separate from configuring a read
//! ([`FileDecoderBuilder`]: columns, row groups, offset and limit, batch size), so
//! that metadata read once serves many reads. [`FileDecoder`], which
//! [`ParquetReader`] drives, decouples I/O scheduling from decoding so callers
//! with their own I/O loop can drive it directly and decode each
//! [`RowGroupDecoder`] on demand.
//!
//! Filters, virtual columns, and settings not built yet return
//! [`ParquetError::NYI`] when the read is built, and unsupported encodings
//! (such as `ALP`) when decoded. The statistics converter and the bloom filter
//! loader and probe are not built yet either: they are in the `reader` module
//! only, not at the root.
//!
//! # Unsupported input
//!
//! A column type or a writer property that is not implemented yet makes
//! [`ParquetWriter::try_new`] and [`FileWriter::column_encoders`] return
//! [`ParquetError::NYI`].
//!
//! # Modules
//!
//! - [`writer`]: sequential and column-parallel Parquet writer
//!   ([`ParquetWriter`], [`FileWriter`], [`ColumnEncoder`]).
//! - [`reader`]: runtime-agnostic Parquet decoder and synchronous reader
//!   ([`ParquetReader`], [`FileDecoder`], [`RowGroupDecoder`]).
//! - [`arrow`]: bidirectional Arrow ↔ Parquet schema conversion, nested level
//!   computation, and leaf column splitting.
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
//! | Feature | Default | Enables |
//! |---|---|---|
//! | `arrow` | yes | Arrow types in the enabled reader and writer APIs; without it, use native [`ir`] schemas and batches |
//! | `writer` | yes | The writer: `ParquetWriter`, `FileWriter`, `ColumnEncoder`, `EncodedChunk`, `WriterProperties` |
//! | `reader` | yes | The reader: `ParquetReader`, `ReaderMetadata`, `FileDecoderBuilder`, `FileDecoder`, `RowGroupDecoder` |
//! | `snap` | yes | `SNAPPY` |
//! | `zstd` | yes | `ZSTD` |
//! | `lz4` | yes | `LZ4_RAW` and `LZ4` |
//! | `brotli` | yes | `BROTLI` |
//! | `flate2-zlib-rs` | yes | `GZIP`, with the `zlib-rs` backend of `flate2` |
//! | `flate2-rust_backend` | no | `GZIP`, with the Rust backend of `flate2` |
//! | `compat` | no | The `compat` module and a dependency on `parquet`; implies `arrow` and `writer` |
//!
//! Native callers should use `native_reader` and `native_writer` to keep
//! their APIs stable if another dependency enables `arrow` through Cargo
//! feature unification.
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

#[cfg(all(feature = "reader", feature = "arrow"))]
pub use par1_arrow::reader;
#[cfg(all(feature = "writer", feature = "arrow"))]
pub use par1_arrow::writer;
#[cfg(feature = "arrow")]
pub use par1_arrow::{self as arrow, LeafColumn};
#[cfg(feature = "compat")]
pub use par1_compat as compat;
pub use par1_compress as compress;
pub use par1_format as format;
pub use par1_format::errors::{ParquetError, Result};
pub use par1_ir as ir;
pub use par1_kernel as kernel;
#[cfg(feature = "reader")]
pub use par1_reader as native_reader;
#[cfg(all(feature = "reader", not(feature = "arrow")))]
pub use par1_reader as reader;
#[cfg(feature = "writer")]
pub use par1_writer as native_writer;
#[cfg(all(feature = "writer", not(feature = "arrow")))]
pub use par1_writer::{self as writer, IrLeaf};
// The writer and the types of the format that its API takes and returns.
#[cfg(feature = "writer")]
pub use writer::{
    BloomFilterPosition, BloomFilterProperties, BloomFilterPropertiesBuilder, BrotliLevel,
    ColumnCloseResult, ColumnDescriptor, ColumnEncoder, ColumnPath, Compression, CompressionCodec,
    DeltaBinaryPackedEncoderOptions, EnabledStatistics, EncodedChunk, Encoding, FileWriter,
    GzipLevel, KeyValue, ParquetMetaData, ParquetWriter, ParquetWriterOptions, RowGroupMetaData,
    SchemaDescriptor, SortingColumn, WriterProperties, WriterPropertiesBuilder, WriterVersion,
    ZstdLevel,
};
// The reader.
#[cfg(all(feature = "reader", feature = "arrow"))]
pub use reader::{ArrayEvaluator, BatchEvaluator};
#[cfg(feature = "reader")]
pub use reader::{
    AsyncReadAt, ColumnPredicate, ColumnTarget, DecodeMetrics, DynamicColumnFilter, FetchPolicy,
    FieldMatching, FileDecoder, FileDecoderBuilder, Filter, FilterMetrics, FilterOrder, IoBudget,
    IoFuture, IoHints, IoIntent, IoRequest, IoScheduler, LeafMapping, MemoryUsage, MetadataDecoder,
    OpenConfig, PageIndexLoader, PageIndexPolicy, PageIndexProvider, ParquetPageIndex,
    ParquetReader, PhysicalRead, PhysicalReadId, PollDecode, Projection, PruningOptions, RangeKind,
    ReadAt, ReaderMetadata, RequestId, RowGroupDecoder, RowGroupReport, RowGroupSpec, RowSelection,
    RowSelector, ScalarValue, SchemaOptions, SkipReason, Utf8Mode, VirtualColumn,
};
#[cfg(all(feature = "reader", not(feature = "arrow")))]
pub use reader::{IrBatchEvaluator, IrColumnEvaluator};

#[cfg(all(test, feature = "writer", feature = "arrow"))]
mod tests {
    use std::sync::Arc;

    use crate::*;

    /// Every par1 type in a signature of the writer's API is named at the
    /// root: each method is coerced to a function pointer whose type names
    /// them through `crate::`. Arrow's types are left to inference (`_`).
    #[test]
    fn root_names_the_writer_api() {
        type Props = WriterProperties;
        type Builder = WriterPropertiesBuilder;
        type Sink = Vec<u8>;

        // `WriterProperties`
        let _: fn() -> Props = Props::new;
        let _: fn() -> Builder = Props::builder;
        let _: fn(Props) -> Builder = Props::into_builder;
        let _: fn(&Props, &ColumnPath) -> usize = Props::column_data_page_size_limit;
        let _: fn(&Props) -> BloomFilterPosition = Props::bloom_filter_position;
        let _: fn(&Props) -> WriterVersion = Props::writer_version;
        let _: fn(&Props) -> Option<&Vec<KeyValue>> = Props::key_value_metadata;
        let _: fn(&Props) -> Option<&Vec<SortingColumn>> = Props::sorting_columns;
        let _: fn(&Props, &ColumnPath) -> Option<DeltaBinaryPackedEncoderOptions> =
            Props::delta_binary_packed_encoder_options;
        let _: fn(&Props, &ColumnPath) -> Option<Encoding> = Props::encoding;
        let _: fn(&Props, &ColumnPath) -> Compression = Props::compression;
        let _: fn(&Props, &ColumnPath) -> EnabledStatistics = Props::statistics_enabled;
        let _: for<'a> fn(&'a Props, &ColumnPath) -> Option<&'a BloomFilterProperties> =
            Props::bloom_filter_properties;

        // `WriterPropertiesBuilder`
        let _: fn(Builder) -> Props = Builder::build;
        let _: fn(Builder, WriterVersion) -> Builder = Builder::set_writer_version;
        let _: fn(Builder, BloomFilterPosition) -> Builder = Builder::set_bloom_filter_position;
        let _: fn(Builder, Option<Vec<KeyValue>>) -> Builder = Builder::set_key_value_metadata;
        let _: fn(Builder, Option<Vec<SortingColumn>>) -> Builder = Builder::set_sorting_columns;
        let _: fn(Builder, DeltaBinaryPackedEncoderOptions) -> Builder =
            Builder::set_delta_binary_packed_encoder_options;
        let _: fn(Builder, Encoding) -> Builder = Builder::set_encoding;
        let _: fn(Builder, Compression) -> Builder = Builder::set_compression;
        let _: fn(Builder, EnabledStatistics) -> Builder = Builder::set_statistics_enabled;
        let _: fn(Builder, BloomFilterProperties) -> Builder = Builder::set_bloom_filter_properties;
        let _: fn(Builder, ColumnPath, Encoding) -> Builder = Builder::set_column_encoding;
        let _: fn(Builder, ColumnPath, Compression) -> Builder = Builder::set_column_compression;
        let _: fn(Builder, ColumnPath, EnabledStatistics) -> Builder =
            Builder::set_column_statistics_enabled;
        let _: fn(Builder, ColumnPath, BloomFilterProperties) -> Builder =
            Builder::set_column_bloom_filter_properties;
        let _: fn(Builder, ColumnPath, DeltaBinaryPackedEncoderOptions) -> Builder =
            Builder::set_column_delta_binary_packed_encoder_options;

        // What those take.
        let _: fn() -> BloomFilterPropertiesBuilder = BloomFilterProperties::builder;
        let _: fn(BloomFilterPropertiesBuilder) -> Result<BloomFilterProperties> =
            BloomFilterPropertiesBuilder::try_build;
        let _: fn(usize, usize) -> Result<DeltaBinaryPackedEncoderOptions> =
            DeltaBinaryPackedEncoderOptions::try_new;
        let _ = Compression::ZSTD(ZstdLevel::default());
        let _ = Compression::GZIP(GzipLevel::default());
        let _ = Compression::BROTLI(BrotliLevel::default());

        // `ParquetWriterOptions`
        let _: fn() -> ParquetWriterOptions = ParquetWriterOptions::new;
        let _: fn(ParquetWriterOptions, Props) -> ParquetWriterOptions =
            ParquetWriterOptions::with_properties;
        let _: fn(ParquetWriterOptions, SchemaDescriptor) -> ParquetWriterOptions =
            ParquetWriterOptions::with_parquet_schema;

        // `ParquetWriter`
        let _: fn(Sink, _, Option<Props>) -> Result<ParquetWriter<Sink>> = ParquetWriter::try_new;
        let _: fn(Sink, _, ParquetWriterOptions) -> Result<ParquetWriter<Sink>> =
            ParquetWriter::try_new_with_options;
        let _: fn(&ParquetWriter<Sink>) -> &[RowGroupMetaData] = ParquetWriter::flushed_row_groups;
        let _: fn(&mut ParquetWriter<Sink>, KeyValue) = ParquetWriter::append_key_value_metadata;
        let _: fn(&mut ParquetWriter<Sink>, &_) -> Result<()> = ParquetWriter::write;
        let _: fn(&mut ParquetWriter<Sink>) -> Result<ParquetMetaData> = ParquetWriter::finish;
        let _: fn(ParquetWriter<Sink>) -> Result<ParquetMetaData> = ParquetWriter::close;
        let _: fn(ParquetWriter<Sink>) -> Result<Sink> = ParquetWriter::into_inner;

        // `FileWriter`
        let _: fn(Sink, _, Option<Props>) -> Result<FileWriter<Sink>> = FileWriter::try_new;
        let _: fn(Sink, _, ParquetWriterOptions) -> Result<FileWriter<Sink>> =
            FileWriter::try_new_with_options;
        let _: fn(&FileWriter<Sink>) -> Result<Vec<ColumnEncoder>> = FileWriter::column_encoders;
        let _: fn(&mut FileWriter<Sink>, &mut EncodedChunk) -> Result<()> =
            FileWriter::append_chunk;
        let _: fn(&mut FileWriter<Sink>, KeyValue) = FileWriter::append_key_value_metadata;
        let _: fn(FileWriter<Sink>) -> Result<ParquetMetaData> = FileWriter::close;

        // `ColumnEncoder`
        let _: fn(&_, Arc<ColumnDescriptor>, &Props) -> Result<ColumnEncoder> =
            ColumnEncoder::try_new;
        let _: fn(&_, &SchemaDescriptor, &Props) -> Result<Vec<ColumnEncoder>> =
            ColumnEncoder::try_new_for_schema;
        let _: fn(&ColumnEncoder) -> &Arc<ColumnDescriptor> = ColumnEncoder::column_descr;
        let _: fn(&mut ColumnEncoder, &LeafColumn) -> Result<()> = ColumnEncoder::write;
        let _: fn(&mut ColumnEncoder) -> Result<EncodedChunk> = ColumnEncoder::finish_chunk;
        let _: fn(&mut ColumnEncoder, EncodedChunk) = ColumnEncoder::recycle;

        // `EncodedChunk`
        let _: fn(&EncodedChunk) -> Option<&ColumnCloseResult> = EncodedChunk::close_result;
        let _: fn(&mut EncodedChunk) -> Result<ColumnCloseResult> = EncodedChunk::take_close;

        // `LeafColumn`
        let _: fn(&_, &_) -> Result<Vec<LeafColumn>> = LeafColumn::compute;
        let _: fn(&LeafColumn) -> Option<&Arc<arrow::Levels>> = LeafColumn::levels;

        // The descriptor through a re-exported module.
        let _: fn(&Arc<ColumnDescriptor>) -> &format::schema::ColumnDescriptor = |d| d;
        let _: Option<ParquetError> = None;
    }
}

#[cfg(all(test, feature = "reader", feature = "arrow"))]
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
        let _: fn(File, FileDecoder) -> Reader = ParquetReader::from_decoder;
        let _: fn(&Reader) -> &ReaderMetadata = ParquetReader::metadata;
        let _: fn(&Reader) -> DecodeMetrics = ParquetReader::metrics;
        let _: fn(Reader) -> File = ParquetReader::into_inner;

        // `ReaderMetadata`
        let _: fn(&File, OpenConfig) -> Result<ReaderMetadata> = ReaderMetadata::open::<File>;
        let _: fn(&ReaderMetadata) -> &LeafMapping = ReaderMetadata::leaf_mapping;
        let _: fn(&ReaderMetadata) -> u64 = ReaderMetadata::file_size;
        let _: fn(_, u64, SchemaOptions) -> Result<ReaderMetadata> = ReaderMetadata::try_new;
        let _: fn(u64, OpenConfig) -> MetadataDecoder = MetadataDecoder::new;
        let _ = (
            SchemaOptions::default(),
            Utf8Mode::Strict,
            FieldMatching::Name,
            PageIndexPolicy::Skip,
            ParquetPageIndex::default(),
            IoHints::LOCAL,
            IoBudget::default(),
        );

        // `FileDecoderBuilder`
        type B = FileDecoderBuilder;
        let _: fn(ReaderMetadata) -> B = B::new;
        let _: fn(B, Projection) -> B = B::with_projection;
        let _: fn(B, Vec<VirtualColumn>) -> B = B::with_virtual_columns;
        let _: fn(B, Vec<RowGroupSpec>) -> B = B::with_row_group_specs;
        let _: fn(B, Filter) -> B = B::with_filter;
        let _: fn(B, FilterOrder) -> B = B::with_filter_order;
        let _: fn(B, PruningOptions) -> B = B::with_pruning;
        let _: fn(B, FetchPolicy) -> B = B::with_fetch_policy;
        let _: fn(B, IoHints) -> B = B::with_io_hints;
        let _: fn(B) -> Result<FileDecoder> = B::build;
        let _: fn(B, File) -> Result<Reader> = B::build_reader::<File>;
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
        let _: Option<(PhysicalRead, PhysicalReadId, &dyn ReadAt, &dyn AsyncReadAt)> = None;
        let _: fn(IoHints, IoBudget) -> IoScheduler = IoScheduler::new;
        let _: Option<IoFuture<u64>> = None;

        // Filters and pruning.
        let _: Option<(ColumnTarget, ColumnPredicate, ScalarValue)> = None;
        let _: Option<(&dyn ArrayEvaluator, &dyn BatchEvaluator)> = None;
        let _: Option<(&dyn DynamicColumnFilter, &dyn PageIndexProvider)> = None;
        type Targets<'a> = &'a [(usize, usize)];
        let _: fn(&ReaderMetadata, Targets, bool, bool) -> Result<PageIndexLoader> =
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
