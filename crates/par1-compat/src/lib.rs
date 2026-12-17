//! Conversions between par1 and the arrow-rs [`parquet`] crate (60.2.0),
//! and par1's writers with `parquet`'s types in their signatures.
//!
//! par1's types live in [`par1_format`] and its writer in
//! [`par1_arrow::writer`]; this crate is the only one of par1 that depends
//! on `parquet`. It serves code that holds `parquet`'s types: to convert
//! metadata, schemas, statistics, bloom filters and writer properties either
//! way, and to write files with par1 where `parquet::arrow::ArrowWriter`
//! was used. Code that calls only methods that [`ArrowWriter`] and
//! [`ArrowWriterOptions`] have ports by changing an import; see
//! [Writers](#writers) for what they lack.
//!
//! # Naming
//!
//! Every conversion is a plain function named after the native item:
//! `<item>_to_parquet` converts a native value to `parquet`'s,
//! `<item>_from_parquet` converts `parquet`'s value to the native one. A
//! physical type is `physical_type_*` and a schema node `schema_type_*`, to
//! tell the two `Type`s apart. The functions live in modules named after
//! those of [`par1_format`] (and [`properties`] for
//! `par1_arrow::writer::options`) and are all re-exported here.
//!
//! Inputs are taken by reference unless they are `Copy` (errors move). A
//! conversion that can fail returns the native
//! [`Result`](par1_format::errors::Result); `parquet`'s errors are
//! converted with [`error_from_parquet`], and a caller with `parquet`'s
//! signatures converts back with [`error_to_parquet`].
//!
//! A conversion that needs what the native value does not hold takes it as
//! an argument: statistics and column indexes take the physical type, a
//! column chunk the `parquet` column descriptor, a row group the `parquet`
//! schema descriptor (convert the schema once with
//! [`schema_descriptor_to_parquet`] and share its `Arc`), and writer
//! properties the schema whose leaf columns they are resolved for.
//!
//! # Writers
//!
//! [`ArrowWriter`], [`ArrowWriterOptions`], [`FileWriter`],
//! [`ColumnEncoder`] and [`EncodedChunk`] have the API of the writers of
//! `par1_arrow::writer` with `parquet`'s types: they take
//! `parquet::file::properties::WriterProperties` and `parquet`'s schema, and
//! return `parquet`'s errors and metadata. They write the same bytes as the
//! native writers given the converted properties.
//!
//! Compared with `parquet` 60.2.0's `parquet::arrow::ArrowWriter` and
//! `ArrowWriterOptions`, which they replace:
//!
//! - [`ArrowWriter`] has every inherent method of `parquet`'s but
//!   `into_serialized_writer` (par1 has no `SerializedFileWriter` or
//!   `ArrowRowGroupWriterFactory`), and does not implement arrow's
//!   `RecordBatchWriter`. It takes any `W: Write`, where `parquet`'s requires
//!   `W: Write + Send`. After a successful `finish`, `into_inner` returns the
//!   sink and `flushed_row_groups` still lists the row groups, where
//!   `parquet`'s writer returns an error and lists none.
//! - [`ArrowWriterOptions`] has every method of `parquet`'s but
//!   `with_page_store_factory`.
//! - `parquet`'s column-parallel API (`compute_leaves`, `ArrowLeafColumn`,
//!   `ArrowColumnWriter`, `ArrowColumnChunk`, `ArrowRowGroupWriterFactory`)
//!   has no counterpart with its names: [`FileWriter`], [`ColumnEncoder`],
//!   [`EncodedChunk`] and [`LeafColumn`] do that job with the native writer's
//!   API, so code using it must be rewritten, not re-imported.
//!
//! ```
//! use std::sync::Arc;
//!
//! use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray};
//! use bytes::Bytes;
//! use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
//! use parquet::file::properties::WriterProperties;
//! // Was `use parquet::arrow::ArrowWriter;`
//! use par1_compat::ArrowWriter;
//!
//! let batch = RecordBatch::try_from_iter([
//!     ("id", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef),
//!     ("name", Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef),
//! ])?;
//! let props = WriterProperties::builder()
//!     .set_max_row_group_row_count(Some(2))
//!     .build();
//!
//! let mut out = Vec::new();
//! let mut writer = ArrowWriter::try_new(&mut out, batch.schema(), Some(props))?;
//! writer.write(&batch)?;
//! let metadata = writer.close()?;
//! assert_eq!(metadata.num_row_groups(), 2);
//!
//! let read: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(out))?
//!     .build()?
//!     .collect::<Result<_, _>>()?;
//! assert_eq!(read.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
//! # Ok::<(), parquet::errors::ParquetError>(())
//! ```
//!
//! ## What the wrappers cost
//!
//! Conversions happen at creation, per flushed row group, and at close;
//! nothing is converted per batch or per value, and encoding runs in the
//! native writer. Over the native types, a caller pays:
//!
//! - At creation: the schema converted once more (the Arrow schema to the
//!   native Parquet schema, then that to `parquet`'s, O(nodes); or an explicit
//!   `parquet` schema to the native one), and the properties resolved for
//!   every leaf column (see [`properties`]).
//! - Per row group flushed by [`ArrowWriter`]: its metadata converted once
//!   (O(columns); see [`metadata`]) and kept, so that
//!   [`ArrowWriter::flushed_row_groups`] returns it without converting; and
//!   per call that may flush, a comparison of row group counts.
//!   [`FileWriter`] converts nothing per row group.
//! - At [`ArrowWriter::finish`], [`ArrowWriter::close`] and
//!   [`FileWriter::close`]: the file metadata, every row group again (the
//!   footer adds the locations of the page indexes and bloom filters) and the
//!   page index, each column index through `parquet`'s decoder; `finish`
//!   also clones the row groups to keep listing them.
//! - Per chunk of [`ColumnEncoder`]: an `Arc` clone of the descriptor;
//!   [`EncodedChunk::close_result`] converts the close result on its first
//!   call, and [`EncodedChunk::append_to_row_group`] converts it and copies
//!   the chunk bytes once more, as `parquet`'s writer requires.
//!
//! # Fidelity
//!
//! Each module says what does not carry over in each direction. In short:
//!
//! - Metadata ([`metadata`]): to `parquet`, a chunk's deprecated
//!   `file_offset`; from `parquet`, page encoding stats decoded as a mask,
//!   geospatial statistics, and what a native column index does not keep.
//! - Basic types ([`basic`]): a [`ConvertedType::_Unknown`] code, which
//!   `parquet` cannot hold.
//! - Writer properties ([`properties`]): `parquet`'s `write_batch_size`
//!   (dropped), content-defined chunking and encryption
//!   ([`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI)),
//!   settings of paths that are not leaf columns of the schema given, and
//!   what a builder remembers beyond its accessors.
//! - Column descriptors ([`schema`]): `repeated_ancestor_def_level`.
//!
//! # Features
//!
//! The codec features (`snap`, `brotli`, `lz4`, `zstd`,
//! `flate2-rust_backend`, `flate2-zlib-rs`, plus the `codecs` bundle) are
//! forwarded to `par1_arrow::writer`; none are enabled by default. `parquet` is
//! always built with its `encryption` feature, so that the encryption settings
//! of `parquet`'s writer properties are seen and rejected rather than dropped.
//!
//! [`ConvertedType::_Unknown`]: par1_format::types::ConvertedType::_Unknown

#![forbid(unsafe_code)]

pub mod basic;
pub mod bloom_filter;
mod column;
pub mod errors;
pub mod metadata;
pub mod properties;
pub mod schema;
pub mod statistics;
mod writer;

pub use basic::*;
pub use bloom_filter::*;
pub use column::{ColumnEncoder, EncodedChunk};
pub use errors::*;
pub use metadata::*;
pub use par1_arrow::writer::LeafColumn;
pub use properties::*;
pub use schema::*;
pub use statistics::*;
pub use writer::{ArrowWriter, ArrowWriterOptions, FileWriter};
