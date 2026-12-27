//! Per-leaf column encoding: [`ColumnEncoder`] drives level encoding, page
//! sizing, value/dictionary encoding, compression, bloom filtering, and
//! statistics collection to produce reusable [`EncodedChunk`]s.

mod bloom;
mod boolean;
mod byte;
mod chunk;
mod decimal;
pub(crate) mod dict_input;
mod dictionary;
mod encoding;
mod fixed;
mod flba;
pub(crate) mod input;
mod lifecycle;
mod metadata;
mod nested_write;
mod page;
mod primitive;
#[cfg(test)]
mod referred_tests;
pub(crate) mod store;
mod values;

use std::borrow::Cow;
use std::sync::Arc;

use crate::levels::{Levels, MAX_LEVEL};
use par1_ir::schema::{IrField, IrSchema, IrType};

use self::dict_input::keyed_values;
use crate::geospatial::{
    CrsMetadata, GeospatialColumn, GeospatialSchema, GeospatialState, accepts_observed_geospatial,
    validate_geospatial_storage,
};
use crate::leaf::{
    LeafColumnData, WriteLeaf, check_field, check_flat, incompatible, leaf_fields, types_compatible,
};
use par1_compress::{Compressor, SegmentBuf};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_format::types::{Compression, Encoding, PhysicalType};
use par1_ir::geospatial::ResolvedGeospatialType;

use crate::options::WriteOptions;

pub(crate) use chunk::ChunkSlice;
pub use chunk::EncodedChunk;

use bloom::ChunkHashes;
use boolean::BoolEncoder;
use byte::ByteArrayEncoder;
use byte::input::ByteKind;
use encoding::{check_encoding, fallback_encoding};
use flba::FlbaEncoder;
use metadata::{ChunkMetrics, MetadataSettings, PageCounts};
use nested_write::NestedConfig;
use page::PageWriter;
use store::ChunkStore;
use values::{Decision, Step, ValueEncoder};

/// Encodes the [`WriteLeaf`]s of one Parquet leaf column into
/// [`EncodedChunk`]s, one per row group.
///
/// An encoder is reused across row groups: [`Self::finish_chunk`] resets it
/// but keeps its buffers. Encoders are `Send`, so the columns of a row group
/// can be encoded on separate threads and the chunks appended in order with
/// [`ParquetWriter::write_row_group`](crate::ParquetWriter::write_row_group) or
/// [`RowGroupWriter::append`](crate::RowGroupWriter::append) (and their async
/// equivalents on [`AsyncParquetWriter`](crate::AsyncParquetWriter)).
///
/// Input that [`Self::write`] rejects as invalid leaves the encoder as it
/// was. After any other error the chunk is incomplete, and every later call
/// to [`Self::write`] or [`Self::finish_chunk`] returns an error.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
///
/// use par1_ir::{IrBuf, IrColumn, IrField, IrSchema, IrType};
/// use par1_writer::{IrColumnInput, ParquetWriter, shred_column};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let schema = Arc::new(IrSchema::new(vec![
///     IrField::new("id", IrType::Int64, false),
///     IrField::new("score", IrType::Int32, false),
/// ]));
/// let columns = [
///     IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64, 2, 3]), 0, 3, None)?,
///     IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(vec![10i32, 20, 30]), 0, 3, None)?,
/// ];
///
/// let mut out = Vec::new();
/// let mut writer = ParquetWriter::try_new(&mut out, Arc::clone(&schema))?;
/// let mut encoders = writer.column_encoders()?;
///
/// let mut leaves = Vec::with_capacity(encoders.len());
/// for (field, col) in schema.fields().iter().zip(&columns) {
///     leaves.extend(shred_column(field, IrColumnInput::new(col, field.data_type()))?);
/// }
///
/// let mut chunks = std::thread::scope(|scope| {
///     let handles: Vec<_> = encoders
///         .iter_mut()
///         .zip(&leaves)
///         .map(|(encoder, leaf)| {
///             scope.spawn(move || {
///                 encoder.write(leaf)?;
///                 encoder.finish_chunk()
///             })
///         })
///         .collect();
///     handles
///         .into_iter()
///         .map(|h| h.join().expect("column encoder thread panicked"))
///         .collect::<par1_writer::Result<Vec<_>>>()
/// })?;
///
/// writer.write_row_group(&mut chunks)?;
/// for (encoder, chunk) in encoders.iter_mut().zip(chunks) {
///     encoder.recycle(chunk);
/// }
///
/// let metadata = writer.finish()?;
/// assert_eq!(metadata.num_row_groups(), 1);
/// assert_eq!(metadata.num_rows(), 3);
/// # Ok(())
/// # }
/// ```
pub struct ColumnEncoder {
    descr: Arc<ColumnDescriptor>,
    /// The leaf field the encoder writes, whose type the leaves must have.
    field: IrField,
    /// Whether an error left the chunk incomplete.
    failed: bool,
    nullable: bool,
    /// For columns with repetition levels or definition levels above 1.
    nested: Option<NestedConfig>,
    values: Box<dyn ValueEncoder>,
    page: OpenPage,
    pages: PageWriter,
    store: ChunkStore,
    /// A returned dictionary page buffer.
    spare_dictionary: SegmentBuf,
    chunk: ChunkMetrics,
    /// Whether a chunk whose data pages are all dictionary-encoded gets a
    /// bloom filter, if the column has them.
    bloom_for_dictionary_chunks: bool,
    /// Whether non-null decimal values are checked against `±(10^precision - 1)`.
    validate_decimal_precision: bool,
    /// Per-column geospatial validation and chunk observation state.
    geospatial: GeospatialState,
}

impl std::fmt::Debug for ColumnEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColumnEncoder")
            .field("column", &self.descr.path())
            .field("values", &self.values)
            .field("buffered_rows", &self.page.rows)
            .field("chunk_bytes", &self.store.len())
            .finish_non_exhaustive()
    }
}

/// The rows of the page being filled, as ranges of input arrays. Values are
/// encoded only when the page is complete.
#[derive(Debug, Default)]
struct OpenPage {
    segments: Vec<Segment>,
    /// Top-level rows.
    rows: usize,
    /// Levels: values and nulls. The rows of a flat column.
    levels: usize,
    /// Levels below the maximum definition level.
    nulls: usize,
    /// The levels of a nested column's page.
    spans: Vec<LevelSpan>,
}

impl OpenPage {
    fn clear(&mut self) {
        self.segments.clear();
        self.rows = 0;
        self.levels = 0;
        self.nulls = 0;
        self.spans.clear();
    }

    /// Values: levels at the maximum definition level.
    fn values(&self) -> usize {
        self.levels - self.nulls
    }
}

/// Rows (for nested columns: leaf slots) `offset..offset + len` of `array`,
/// `nulls` of them null (not written).
#[derive(Debug)]
struct Segment {
    array: Arc<LeafColumnData>,
    offset: usize,
    len: usize,
    nulls: usize,
}

/// The rows `rows` of a nested leaf, at its levels `levels`.
#[derive(Debug)]
struct LevelSpan {
    array: Arc<LeafColumnData>,
    levels: Arc<Levels>,
    rows: std::ops::Range<usize>,
    level_range: std::ops::Range<usize>,
}

pub(super) struct PageStream<'a> {
    write: &'a mut dyn FnMut(&[u8]) -> Result<()>,
    written: u64,
    dict_written: bool,
}

impl ColumnEncoder {
    /// Creates an encoder for the leaf column `descr` of the IR `field`,
    /// the leaf's own field: for a column nested in a struct, list or map,
    /// the innermost field, such as a list's item.
    ///
    /// The chunks carry `descr` in
    /// [`ColumnCloseResult::column_descr`](crate::file::ColumnCloseResult::column_descr),
    /// and a file writer appends them only where its schema has an equal
    /// leaf.
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) for invalid [`WriteOptions`] and
    /// [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for column types and options this writer does not
    /// support yet.
    pub fn try_new(
        field: &IrField,
        descr: Arc<ColumnDescriptor>,
        options: &WriteOptions,
    ) -> Result<Self> {
        options.validate()?;
        check_supported(field, &descr, options)?;
        let col = GeospatialColumn::try_new(field, &descr, options.key_value_metadata())?;
        let geospatial =
            GeospatialState::new_standalone(col, field, &descr, options.key_value_metadata());
        Self::try_new_checked(field, descr, options, geospatial)
    }

    fn try_new_checked(
        field: &IrField,
        descr: Arc<ColumnDescriptor>,
        options: &WriteOptions,
        geospatial: GeospatialState,
    ) -> Result<Self> {
        let values = value_encoder(field, &descr, options)?;
        let pages = PageWriter::try_new(&descr, options, values.header_value_len())?;
        let settings = MetadataSettings::new(&descr, options);

        Ok(Self {
            field: field.clone(),
            chunk: ChunkMetrics::new(settings, &descr),
            nullable: descr.max_def_level() > 0,
            nested: NestedConfig::new(&descr, options),
            failed: false,
            descr,
            values,
            page: OpenPage::default(),
            pages,
            store: ChunkStore::default(),
            spare_dictionary: SegmentBuf::default(),
            bloom_for_dictionary_chunks: options.bloom_filter_for_dictionary(),
            validate_decimal_precision: options.validate_decimal_precision(),
            geospatial,
        })
    }

    /// Creates the encoders for every leaf column of `parquet`, which must be
    /// the Parquet schema of `schema`.
    pub fn try_new_for_schema(
        schema: &IrSchema,
        parquet: &SchemaDescriptor,
        options: &WriteOptions,
    ) -> Result<Vec<Self>> {
        let leaves = schema_leaves(schema, parquet, options)?;
        let geospatial = GeospatialSchema::try_new(&leaves, parquet, options.key_value_metadata())?;
        Self::try_new_for_leaves(&leaves, parquet, options, geospatial.as_ref())
    }

    /// Creates encoders using a pre-validated [`GeospatialSchema`] shared with
    /// the owning file writer.
    pub(crate) fn try_new_for_schema_with_geospatial(
        schema: &IrSchema,
        parquet: &SchemaDescriptor,
        options: &WriteOptions,
        geospatial: Option<&GeospatialSchema>,
    ) -> Result<Vec<Self>> {
        let leaves = schema_leaves(schema, parquet, options)?;
        Self::try_new_for_leaves(&leaves, parquet, options, geospatial)
    }

    fn try_new_for_leaves(
        leaves: &[&IrField],
        parquet: &SchemaDescriptor,
        options: &WriteOptions,
        geospatial: Option<&GeospatialSchema>,
    ) -> Result<Vec<Self>> {
        let has_plain_binary =
            leaves
                .iter()
                .zip(parquet.columns())
                .enumerate()
                .any(|(idx, (field, descr))| {
                    geospatial.is_none_or(|g| g.leaf(idx).is_none())
                        && accepts_observed_geospatial(field, descr)
                });
        let shared_crs_metadata = if has_plain_binary {
            match geospatial {
                Some(g) => g.crs_metadata().cloned(),
                None => CrsMetadata::from_metadata(options.key_value_metadata()).map(Arc::new),
            }
        } else {
            None
        };
        leaves
            .iter()
            .zip(parquet.columns())
            .enumerate()
            .map(|(idx, (field, descr))| {
                check_supported(field, descr, options)?;
                let col = geospatial.and_then(|g| g.leaf(idx).cloned());
                let state = GeospatialState::new_with_shared_crs(
                    col,
                    field,
                    descr,
                    shared_crs_metadata.clone(),
                );
                Self::try_new_checked(field, Arc::clone(descr), options, state)
            })
            .collect()
    }

    /// Validates that every leaf column of `schema` and `parquet` is supported
    /// under `options`, returning the precomputed [`GeospatialSchema`] (if any)
    /// without constructing per-column encoders or allocating encoder buffers.
    pub(crate) fn validate_for_schema(
        schema: &IrSchema,
        parquet: &SchemaDescriptor,
        options: &WriteOptions,
    ) -> Result<Option<Arc<GeospatialSchema>>> {
        let leaves = schema_leaves(schema, parquet, options)?;
        let geospatial = GeospatialSchema::try_new(&leaves, parquet, options.key_value_metadata())?
            .map(Arc::new);
        let mut checked_codecs: Vec<Compression> = Vec::new();
        for (field, descr) in leaves.into_iter().zip(parquet.columns()) {
            check_supported(field, descr, options)?;
            check_value_encoder(field, descr, options)?;
            ChunkHashes::validate(options, descr.path())?;
            let codec = options.column_compression(descr.path());
            if codec != Compression::UNCOMPRESSED && !checked_codecs.contains(&codec) {
                let _ = Compressor::try_new(codec)?;
                checked_codecs.push(codec);
            }
        }
        Ok(geospatial)
    }

    /// The Parquet column this encoder writes.
    pub fn column_descr(&self) -> &Arc<ColumnDescriptor> {
        &self.descr
    }

    /// Encodes the rows of `leaf`.
    ///
    /// Pages may span calls, so complete pages are encoded here and the last,
    /// partial page is kept until it fills up or [`Self::finish_chunk`].
    ///
    /// Returns an error, leaving the encoder unchanged, for a leaf whose type
    /// or nesting levels are incompatible with this encoder's field (such as a
    /// decimal of another scale) or that contains nulls in a required column.
    pub fn write(&mut self, leaf: &WriteLeaf) -> Result<()> {
        self.check_usable()?;
        let observed = self.check_range(leaf, 0..leaf.len())?;
        let result = self.write_range_inner(leaf, 0, leaf.len(), None, observed.map(Cow::Owned));
        self.failed = result.is_err();
        result
    }

    /// Validates `leaf` against this encoder's schema, nesting levels,
    /// nullability, and value checks without mutating encoder state.
    ///
    /// Useful when splitting a batch across multiple [`Self::write_slice`]
    /// calls while guaranteeing that any validation error rejects the whole
    /// batch before the first slice is written.
    pub fn check_leaf(&mut self, leaf: &WriteLeaf) -> Result<()> {
        self.check_usable()?;
        let _ = self.check_range(leaf, 0..leaf.len())?;
        Ok(())
    }

    /// Encodes the top-level row slice `range` of `leaf`.
    ///
    /// Lets parallel column-encoding loops split a single [`WriteLeaf`] across
    /// row-group boundaries identically to [`ParquetWriter::write_leaves`](crate::ParquetWriter::write_leaves)
    /// without re-shredding or copying payload buffers.
    ///
    /// Returns an error, leaving the encoder unchanged, if `range` is inverted
    /// or exceeds `leaf.len()`, or if `leaf` fails schema/nullability/value
    /// checks over `range`.
    pub fn write_slice(&mut self, leaf: &WriteLeaf, range: std::ops::Range<usize>) -> Result<()> {
        self.check_usable()?;
        if range.start > range.end || range.end > leaf.len() {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Row slice {}..{} is out of bounds for leaf with {} rows",
                range.start,
                range.end,
                leaf.len()
            )));
        }
        let observed = self.check_range(leaf, range.clone())?;
        if range.is_empty() {
            return Ok(());
        }
        let result =
            self.write_range_inner(leaf, range.start, range.end, None, observed.map(Cow::Owned));
        self.failed = result.is_err();
        result
    }

    /// Writes the rows `start..end` of a `leaf` that passed [`Self::check`].
    pub(crate) fn write_range(
        &mut self,
        leaf: &WriteLeaf,
        start: usize,
        end: usize,
        pre_resolved: Option<&ResolvedGeospatialType>,
    ) -> Result<()> {
        self.check_usable()?;
        let result =
            self.write_range_inner(leaf, start, end, None, pre_resolved.map(Cow::Borrowed));
        self.failed = result.is_err();
        result
    }

    /// Encodes a complete single-batch column chunk covering `start..end`,
    /// streaming the frozen dictionary page (if any) and flushed data pages to
    /// `write` as soon as the encoder enters fallback mode so large chunks reuse
    /// a single page segment buffer.
    pub(crate) fn encode_chunk_streamed(
        &mut self,
        leaf: &WriteLeaf,
        start: usize,
        end: usize,
        pre_resolved: Option<&ResolvedGeospatialType>,
        write: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<(u64, EncodedChunk)> {
        self.check_usable()?;
        let mut stream = PageStream {
            write,
            written: 0,
            dict_written: false,
        };
        let result = self
            .write_range_inner(
                leaf,
                start,
                end,
                Some(&mut stream),
                pre_resolved.map(Cow::Borrowed),
            )
            .and_then(|()| self.close_chunk_inner(Some(&mut stream)));
        self.failed = result.is_err();
        result.map(|chunk| (stream.written, chunk))
    }

    fn write_range_inner(
        &mut self,
        leaf: &WriteLeaf,
        start: usize,
        end: usize,
        stream: Option<&mut PageStream<'_>>,
        pre_resolved: Option<Cow<'_, ResolvedGeospatialType>>,
    ) -> Result<()> {
        if start < end {
            self.geospatial.observe(
                pre_resolved,
                leaf.data_type().geospatial_ref(),
                format_args!("column '{}'", self.descr.path()),
            )?;
        }
        match leaf.levels() {
            None => self.write_rows(leaf.data(), start, end, stream),
            Some(levels) => {
                let level = levels.level(start);
                self.write_nested(leaf.data(), levels, start, end, level, stream)
            }
        }
    }

    /// Returns an error if an earlier encoding error poisoned this encoder
    /// (used by facades checking deferred leaf errors before calling `write`).
    #[doc(hidden)]
    pub fn check_open(&self) -> Result<()> {
        self.check_usable()
    }

    fn check_usable(&self) -> Result<()> {
        if self.failed {
            return Err(ParquetError::general_fmt(format_args!(
                "an earlier error left the chunk of column '{}' incomplete",
                self.descr.path()
            )));
        }

        Ok(())
    }

    fn write_rows(
        &mut self,
        array: &Arc<LeafColumnData>,
        mut offset: usize,
        end: usize,
        mut stream: Option<&mut PageStream<'_>>,
    ) -> Result<()> {
        while offset < end {
            let page_rows = self.values.page_rows();
            let cap = (end - offset).min(page_rows - self.page.rows);
            let (rows, values) = match self.values.step(array.as_ref(), offset, cap, false)? {
                Step::Took { rows, values } => (rows, values),
                Step::FlushPage => {
                    self.flush_page(stream.as_deref_mut())?;
                    continue;
                }
                Step::Check => {
                    self.check_dictionary(stream.as_deref_mut())?;
                    continue;
                }
            };
            debug_assert!(values <= rows, "more values than rows");
            let segment_nulls = rows - values;

            self.page.segments.push(Segment {
                array: Arc::clone(array),
                offset,
                len: rows,
                nulls: segment_nulls,
            });

            self.page.rows += rows;
            self.page.levels += rows;
            self.page.nulls += segment_nulls;
            offset += rows;

            if self.values.check_due() {
                self.check_dictionary(stream.as_deref_mut())?;
            }

            if self.page.rows == self.values.page_rows() {
                self.flush_page(stream.as_deref_mut())?;
            }
        }

        Ok(())
    }

    /// Acts on the value encoder's dictionary check, and returns its decision.
    pub(super) fn check_dictionary(
        &mut self,
        mut stream: Option<&mut PageStream<'_>>,
    ) -> Result<Decision> {
        let decision = self.values.check();

        match decision {
            Decision::Keep => {}
            Decision::Restart => {
                // Everything since the chunk started is in the open page
                self.values.discard_dictionary();
                let segments = std::mem::take(&mut self.page.segments);
                let spans = std::mem::take(&mut self.page.spans);
                self.page.clear();

                if self.nested.is_none() {
                    for s in &segments {
                        self.write_rows(
                            &s.array,
                            s.offset,
                            s.offset + s.len,
                            stream.as_deref_mut(),
                        )?;
                    }
                }

                for s in &spans {
                    let (rows, level) = (s.rows.clone(), s.level_range.start);
                    self.write_nested(
                        &s.array,
                        &s.levels,
                        rows.start,
                        rows.end,
                        level,
                        stream.as_deref_mut(),
                    )?;
                }
            }
            Decision::Fallback => {
                if self.page.levels > 0 {
                    self.flush_page(stream.as_deref_mut())?;
                }
                self.values.switch_to_fallback();
                self.maybe_stream_pages(stream)?;
            }
        }

        Ok(decision)
    }

    /// Returns the error [`Self::write`] would return for `leaf`, if any,
    /// together with the resolved geospatial type to record on non-empty row
    /// ranges when a plain binary encoder observes a geospatial leaf.
    pub(crate) fn check(&mut self, leaf: &WriteLeaf) -> Result<Option<ResolvedGeospatialType>> {
        self.check_range(leaf, 0..leaf.len())
    }

    /// Validates `leaf` over `range` without mutating encoder state, returning
    /// the resolved geospatial type when a plain binary encoder validates a
    /// geospatial leaf.
    fn check_range(
        &mut self,
        leaf: &WriteLeaf,
        range: std::ops::Range<usize>,
    ) -> Result<Option<ResolvedGeospatialType>> {
        let array = leaf.data().as_ref();

        if !types_compatible(self.field.data_type(), leaf.data_type()) {
            return Err(incompatible(&self.field, leaf.data_type()));
        }

        let observed_to_record = if let Some(leaf_geo) = leaf.data_type().geospatial_ref() {
            self.geospatial
                .validate_leaf(leaf_geo, format_args!("column '{}'", self.descr.path()))?
        } else {
            None
        };

        let levels = leaf.levels().map(|l| (l.max_def, l.max_rep));
        let expected = self.nested.map(|n| (n.max_def, n.max_rep));

        if levels != expected {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Incompatible leaf: column '{}' has definition and repetition levels {expected:?}, the leaf {levels:?}",
                self.descr.path()
            )));
        }

        if !self.nullable
            && array
                .validity()
                .is_some_and(|nulls| nulls.valid_count() < nulls.len())
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Column '{}' is declared as non-nullable but contains null values",
                self.descr.path()
            )));
        }

        // Type errors surface here rather than when the page is encoded.
        self.values.check_array(array)?;
        if self.validate_decimal_precision {
            let slot_range = match leaf.levels() {
                Some(levels) => levels.slot(range.start)..levels.slot(range.end),
                None => range,
            };
            decimal::check_precision_range(self.field.data_type(), &self.descr, array, slot_range)?;
        }
        Ok(observed_to_record)
    }

    /// Estimated encoded size of the current chunk, including buffered rows.
    pub fn estimated_chunk_size(&self) -> usize {
        let values = self.page.values();
        let page =
            self.values.estimated_page_bytes(values) + self.values.estimated_dictionary_bytes();
        let levels = match self.nested {
            Some(n) => (self.page.levels as u64 * n.level_bits / 8) as usize,
            None if self.nullable => self.page.rows / 8,
            None => 0,
        };

        self.store.len() + page + levels
    }

    /// Estimated memory of the current chunk: its encoded size, and the
    /// bloom filter and distinct values.
    pub(crate) fn memory_size(&self) -> usize {
        self.estimated_chunk_size() + self.values.hashes().map_or(0, ChunkHashes::memory_size)
    }

    /// Completes the current column chunk and resets this encoder for the
    /// next row group.
    pub fn finish_chunk(&mut self) -> Result<EncodedChunk> {
        self.check_usable()?;
        let result = self.close_chunk();
        self.failed = result.is_err();
        result
    }

    fn close_chunk(&mut self) -> Result<EncodedChunk> {
        self.close_chunk_inner(None)
    }

    fn close_chunk_inner(
        &mut self,
        mut stream: Option<&mut PageStream<'_>>,
    ) -> Result<EncodedChunk> {
        if self.page.levels > 0 {
            self.flush_page(stream.as_deref_mut())?;
        }

        let dictionary = if stream.as_deref().is_some_and(|s| s.dict_written) {
            (Vec::new(), 0..0)
        } else {
            self.write_dictionary_page()?
        };
        let bloom = self.bloom_for_dictionary_chunks || self.chunk.has_non_dictionary_page();
        let summary = self.values.take_summary(bloom)?;
        let pages = self.store.take();
        let close = self.chunk.close(
            Arc::clone(&self.descr),
            self.pages.codec(),
            self.values.as_mut(),
            summary.distinct_count,
        );

        self.chunk = ChunkMetrics::new(self.chunk.settings(), &self.descr);
        self.values.reset();
        let resolved_geospatial = self.geospatial.finish_chunk();

        close.map(|mut close| {
            close.bloom_filter = summary.bloom_filter;
            close.resolved_geospatial = resolved_geospatial;
            EncodedChunk::new(dictionary, pages, close)
        })
    }

    /// Serializes the chunk's dictionary page, if it has one, and records it.
    /// Returns the buffer and the byte range of the page in it.
    fn write_dictionary_page(&mut self) -> Result<(Vec<u8>, std::ops::Range<usize>)> {
        let mut buf = std::mem::take(&mut self.spare_dictionary);
        buf.clear();
        let Some((values, num_values)) = self.values.dictionary_page() else {
            return Ok((buf.into_vec(), 0..0));
        };

        let (range, sizes) = self
            .pages
            .write_dictionary_page(&mut buf, values, num_values)?;
        self.chunk.record_dictionary_page(sizes);

        Ok((buf.into_vec(), range))
    }

    /// Hands back the buffers of an appended chunk, so that later chunks can
    /// reuse their allocations.
    pub fn recycle(&mut self, chunk: EncodedChunk) {
        let (dictionary, pages) = chunk.into_parts();
        if dictionary.capacity() > self.spare_dictionary.capacity() {
            self.spare_dictionary = SegmentBuf::from_vec(dictionary);
        }
        self.store.recycle(pages);
    }

    /// Encodes the open page into the chunk store, records it, and streams buffered
    /// pages immediately when `stream` is attached and the dictionary is finalized.
    pub(super) fn flush_page(&mut self, stream: Option<&mut PageStream<'_>>) -> Result<()> {
        let counts = PageCounts {
            rows: self.page.rows,
            levels: self.page.levels,
            nulls: self.page.nulls,
        };

        debug_assert!(counts.levels > 0);
        let histograms = self.chunk.page_histograms(&self.page);
        let result = self
            .pages
            .write_data_page(&mut self.store, &self.page, self.values.as_mut());

        self.page.clear();
        let page = result?;
        self.chunk
            .record_data_page(page, counts, histograms?, self.values.as_ref())?;
        self.maybe_stream_pages(stream)
    }

    fn maybe_stream_pages(&mut self, stream: Option<&mut PageStream<'_>>) -> Result<()> {
        let Some(stream) = stream else {
            return Ok(());
        };
        if !self.values.dictionary_finalized() {
            return Ok(());
        }
        if !stream.dict_written {
            stream.dict_written = true;
            let (dict_buf, range) = self.write_dictionary_page()?;
            if !range.is_empty() {
                (stream.write)(&dict_buf[range.clone()])?;
                stream.written += range.len() as u64;
            }
            if dict_buf.capacity() > self.spare_dictionary.capacity() {
                self.spare_dictionary = SegmentBuf::from_vec(dict_buf);
            }
        }
        if self.store.buffered_len() > 0 {
            stream.written += self.store.drain_into(&mut *stream.write)?;
        }
        Ok(())
    }
}

/// Returns [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for a leaf column `descr` of `field`, or
/// for writer properties of it, that would change the output and are not
/// implemented yet, and [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for incompatible geospatial storage declarations.
fn check_supported(field: &IrField, descr: &ColumnDescriptor, props: &WriteOptions) -> Result<()> {
    check_flat(field.data_type())?;
    validate_geospatial_storage(field, descr)?;
    let nyi = |what: &str| {
        Err(ParquetError::nyi_fmt(format_args!(
            "par1 does not support {what} yet"
        )))
    };

    // `parquet` counts the Arrow values, which this conversion merges
    let (values, _) = keyed_values(field.data_type());

    if props.row_group_distinct_counts()
        && *values == IrType::Date64
        && descr.physical_type() == PhysicalType::INT32
    {
        return nyi("distinct value counts of Date64 stored as INT32");
    }

    check_encoding(descr, props)?;

    if descr.max_def_level() > i16::from(MAX_LEVEL) || descr.max_rep_level() > i16::from(MAX_LEVEL)
    {
        return Err(ParquetError::nyi_fmt(format_args!(
            "par1 cannot write levels above {MAX_LEVEL}"
        )));
    }

    Ok(())
}

fn schema_leaves<'a>(
    schema: &'a IrSchema,
    parquet: &SchemaDescriptor,
    options: &WriteOptions,
) -> Result<Vec<&'a IrField>> {
    options.validate()?;
    for field in schema.fields() {
        check_field(field)?;
    }

    let leaves: Vec<&IrField> = schema
        .fields()
        .iter()
        .flat_map(|f| leaf_fields(f))
        .collect();

    if leaves.len() != parquet.num_columns() {
        return Err(ParquetError::general_fmt(format_args!(
            "Input schema maps to {} leaf columns but Parquet schema has {}",
            leaves.len(),
            parquet.num_columns()
        )));
    }

    Ok(leaves)
}

fn unsupported_pair(data_type: &IrType, descr: &ColumnDescriptor) -> ParquetError {
    ParquetError::nyi_fmt(format_args!(
        "par1 cannot write {data_type} as {} yet",
        descr.physical_type()
    ))
}

fn check_value_encoder(
    field: &IrField,
    descr: &ColumnDescriptor,
    props: &WriteOptions,
) -> Result<()> {
    let data_type = field.data_type();
    let nyi = || unsupported_pair(data_type, descr);
    let (values, _) = keyed_values(data_type);
    match (ByteKind::of(values), descr.physical_type()) {
        (Some(_), PhysicalType::BYTE_ARRAY) => match fallback_encoding(descr, props) {
            Encoding::PLAIN | Encoding::DELTA_LENGTH_BYTE_ARRAY | Encoding::DELTA_BYTE_ARRAY => {
                Ok(())
            }
            e => Err(ParquetError::nyi_fmt(format_args!(
                "par1 cannot write BYTE_ARRAY as {e}"
            ))),
        },
        (Some(_), _) => Err(nyi()),
        (None, PhysicalType::BOOLEAN) if *values == IrType::Boolean => {
            match fallback_encoding(descr, props) {
                Encoding::PLAIN | Encoding::RLE => Ok(()),
                e => Err(ParquetError::nyi_fmt(format_args!(
                    "par1 cannot write BOOLEAN as {e}"
                ))),
            }
        }
        (None, PhysicalType::FIXED_LEN_BYTE_ARRAY) => flba::is_supported(data_type, descr, props)
            .then_some(())
            .ok_or_else(nyi),
        (None, _) => primitive::is_supported(data_type, descr, props)
            .then_some(())
            .ok_or_else(nyi),
    }
}

/// The value encoder of `field` stored in the leaf column `descr`.
///
/// Returns [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for combinations this writer cannot encode.
fn value_encoder(
    field: &IrField,
    descr: &ColumnDescriptor,
    props: &WriteOptions,
) -> Result<Box<dyn ValueEncoder>> {
    let data_type = field.data_type();
    let nyi = || unsupported_pair(data_type, descr);

    let (values, _) = keyed_values(data_type);
    let mut encoder: Box<dyn ValueEncoder> = match (ByteKind::of(values), descr.physical_type()) {
        (Some(_), PhysicalType::BYTE_ARRAY) => Box::new(ByteArrayEncoder::try_new(descr, props)?),
        (Some(_), _) => return Err(nyi()),
        (None, PhysicalType::BOOLEAN) if *values == IrType::Boolean => {
            Box::new(BoolEncoder::try_new(descr, props)?)
        }
        (None, PhysicalType::FIXED_LEN_BYTE_ARRAY) => {
            Box::new(FlbaEncoder::try_new(data_type, descr, props).ok_or_else(nyi)?)
        }
        (None, _) => primitive::try_new(data_type, descr, props).ok_or_else(nyi)?,
    };

    let allow_bloom = descr.physical_type() != PhysicalType::BOOLEAN;
    if let Some(hashes) = ChunkHashes::try_new(props, descr.path(), allow_bloom)? {
        encoder.set_hashes(hashes);
    }

    Ok(encoder)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    #[cfg(any(
        feature = "snap",
        feature = "zstd",
        feature = "lz4",
        any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
        feature = "brotli"
    ))]
    use par1_format::types::Compression;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use crate::ParquetWriter;
    use crate::options::{DataPageVersion, WriteOptions};
    use crate::test_input;

    fn columns() -> (Arc<Schema>, Vec<ArrayRef>) {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let ints: Int64Array = (0..30_000)
            .map(|i| (i % 7 != 0).then(|| next() as i64))
            .collect();

        let strings: StringArray = (0..30_000)
            .map(|i| (i % 5 != 0).then(|| format!("{:x}", next())))
            .collect();

        let schema = Schema::new(vec![
            Field::new("i", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
        ]);

        (Arc::new(schema), vec![Arc::new(ints), Arc::new(strings)])
    }

    /// Writes two row groups of [`columns`], with every compressed page
    /// body exceeding the compressor's bound if `overflow`.
    fn write(props: &WriteOptions, overflow: bool) -> Bytes {
        let (schema, arrays) = columns();
        let mut out = Vec::new();
        let mut writer =
            ParquetWriter::try_new_with(&mut out, test_input::schema(&schema), props.clone())
                .unwrap();
        let mut encoders = writer.column_encoders().unwrap();

        if overflow {
            for encoder in &mut encoders {
                encoder.pages.compressor_mut().unwrap().set_never_fits();
            }
        }

        for _ in 0..2 {
            let mut rg = writer.begin_row_group().unwrap();

            for ((encoder, field), array) in encoders.iter_mut().zip(schema.fields()).zip(&arrays) {
                for leaf in test_input::leaves(field, array) {
                    encoder.write(&leaf).unwrap();
                }

                let mut chunk = encoder.finish_chunk().unwrap();
                rg.append(&mut chunk).unwrap();
                encoder.recycle(chunk);
            }

            rg.finish().unwrap();
        }

        writer.finish().unwrap();
        Bytes::from(out)
    }

    /// The open page of a flat column takes its null count from the value
    /// encoder's step, without recounting the validity bitmap.
    #[test]
    fn flat_segments_count_the_nulls_of_the_input() {
        let field = Field::new("i", DataType::Int64, true);
        let array: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(3), None, None]));

        let mut out = Vec::new();
        let writer = ParquetWriter::try_new(
            &mut out,
            test_input::schema(&Schema::new(vec![field.clone()])),
        )
        .unwrap();
        let mut encoders = writer.column_encoders().unwrap();

        for leaf in test_input::leaves(&field, &array) {
            encoders[0].write(&leaf).unwrap();
        }

        let page = &encoders[0].page;
        assert_eq!(page.rows, 5);
        assert_eq!(page.levels, 5);
        assert_eq!(page.nulls, 3);
        assert_eq!(page.values(), 2);
        assert_eq!(page.segments.len(), 1);
        assert_eq!(page.segments[0].len, 5);
        assert_eq!(page.segments[0].nulls, 3);
    }

    /// The levels of blank rows, of null and empty lists, are nulls of the
    /// page, while its segments count only the null leaf slots.
    #[test]
    fn nested_blank_rows_are_page_nulls() {
        use arrow_array::ListArray;
        use arrow_array::types::Int64Type;

        let item = Field::new_list_field(DataType::Int64, true);
        let field = Field::new("l", DataType::List(Arc::new(item)), true);
        let rows: Vec<Option<Vec<Option<i64>>>> = vec![
            None,
            Some(vec![]),
            Some(vec![Some(10), None]),
            Some(vec![None]),
            Some(vec![Some(30)]),
        ];
        let array: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(rows));

        let mut out = Vec::new();
        let writer = ParquetWriter::try_new(
            &mut out,
            test_input::schema(&Schema::new(vec![field.clone()])),
        )
        .unwrap();
        let mut encoders = writer.column_encoders().unwrap();

        for leaf in test_input::leaves(&field, &array) {
            encoders[0].write(&leaf).unwrap();
        }

        let page = &encoders[0].page;
        assert_eq!(page.rows, 5);
        assert_eq!(page.levels, 6);
        assert_eq!(page.nulls, 4);
        assert_eq!(page.values(), 2);

        let segment_nulls: usize = page.segments.iter().map(|s| s.nulls).sum();
        let segment_values: usize = page.segments.iter().map(|s| s.len - s.nulls).sum();
        // The 2 null leaf slots stay in the uncompacted leaf slice, while the
        // other 2 page nulls come from the null list and empty list rows.
        assert_eq!(segment_nulls, 2);
        assert_eq!(segment_values, 2);
    }

    #[test]
    fn bodies_over_the_bound_are_stored_alike() {
        let codecs = [
            #[cfg(feature = "snap")]
            Compression::SNAPPY,
            #[cfg(feature = "zstd")]
            Compression::ZSTD(Default::default()),
            #[cfg(feature = "lz4")]
            Compression::LZ4_RAW,
            #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
            Compression::GZIP(Default::default()),
            #[cfg(feature = "brotli")]
            Compression::BROTLI(Default::default()),
        ];

        let versions = [DataPageVersion::V1, DataPageVersion::V2];
        for codec in codecs {
            for (version, checksum) in versions.into_iter().flat_map(|v| [(v, false), (v, true)]) {
                let props = WriteOptions::new()
                    .with_compression(codec)
                    .with_data_page_version(version)
                    .with_data_page_rows(4000)
                    .with_dictionary_page_bytes(64 << 10)
                    .with_page_checksums(checksum);

                let file = write(&props, false);
                let ctx = format!("{codec} {version:?} checksum {checksum}");
                assert!(write(&props, true) == file, "{ctx}");
                // With checksums, `parquet`'s `crc` feature verifies them.
                let rows: usize = ParquetRecordBatchReaderBuilder::try_new(file)
                    .unwrap()
                    .build()
                    .unwrap()
                    .map(|b| b.unwrap().num_rows())
                    .sum();

                assert_eq!(rows, 60_000, "{ctx}");
            }
        }
    }

    #[test]
    fn write_slice_splits_rows_and_validates_bounds() {
        use par1_ir::{IrBuf, IrColumn, IrField, IrSchema, IrType};

        let schema = Arc::new(IrSchema::new(vec![IrField::new(
            "id",
            IrType::Int64,
            false,
        )]));
        let col = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec((0..10_i64).collect()),
            0,
            10,
            None,
        )
        .unwrap();
        let leaf = crate::shred_column(
            &schema.fields()[0],
            crate::IrColumnInput::new(&col, &IrType::Int64),
        )
        .unwrap()
        .pop()
        .unwrap();

        let opts = WriteOptions::new().with_max_row_group_rows(Some(4));
        let mut w_seq =
            crate::ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts.clone())
                .unwrap();
        w_seq.write_leaves(10, std::slice::from_ref(&leaf)).unwrap();
        let (_, expected) = w_seq.finish_into_inner().unwrap();

        let mut w_par =
            crate::ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), opts).unwrap();
        let mut encoders = w_par.column_encoders().unwrap();
        #[expect(
            clippy::reversed_empty_ranges,
            reason = "explicitly tests inverted range rejection"
        )]
        let inverted = 5..3;
        assert!(encoders[0].write_slice(&leaf, inverted).is_err());
        assert!(encoders[0].write_slice(&leaf, 0..11).is_err());
        encoders[0].write_slice(&leaf, 0..0).unwrap();

        for range in [0..4, 4..8, 8..10] {
            encoders[0].write_slice(&leaf, range).unwrap();
            let mut chunks = vec![encoders[0].finish_chunk().unwrap()];
            w_par.write_row_group(&mut chunks).unwrap();
            encoders[0].recycle(chunks.pop().unwrap());
        }
        let (_, actual) = w_par.finish_into_inner().unwrap();
        assert_eq!(actual, expected);

        // Also verify slicing on a nested list column where `leaf.len()` is the
        // top-level row count while value_len differs.
        let list_type = IrType::List(Box::new(IrField::new("item", IrType::Int32, false)));
        let list_schema = Arc::new(IrSchema::new(vec![IrField::new(
            "items",
            list_type.clone(),
            true,
        )]));
        let child = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![10_i32, 20, 30, 40, 50, 60]),
            0,
            6,
            None,
        )
        .unwrap();
        let list_col = IrColumn::from_list(
            par1_ir::Offsets::try_new(IrBuf::from_vec(vec![0_i32, 2, 2, 5, 6]), 0, 4).unwrap(),
            child,
            None,
        )
        .unwrap();
        let list_leaf = crate::shred_column(
            &list_schema.fields()[0],
            crate::IrColumnInput::new(&list_col, &list_type),
        )
        .unwrap()
        .pop()
        .unwrap();
        assert_eq!(list_leaf.len(), 4);

        let list_opts = WriteOptions::new().with_max_row_group_rows(Some(2));
        let mut lw_seq = crate::ParquetWriter::try_new_with(
            Vec::new(),
            Arc::clone(&list_schema),
            list_opts.clone(),
        )
        .unwrap();
        lw_seq
            .write_leaves(4, std::slice::from_ref(&list_leaf))
            .unwrap();
        let (_, expected_list) = lw_seq.finish_into_inner().unwrap();

        let mut lw_par =
            crate::ParquetWriter::try_new_with(Vec::new(), Arc::clone(&list_schema), list_opts)
                .unwrap();
        let mut l_enc = lw_par.column_encoders().unwrap();
        assert!(l_enc[0].write_slice(&list_leaf, 0..5).is_err());
        for range in [0..2, 2..4] {
            l_enc[0].write_slice(&list_leaf, range).unwrap();
            let mut chunks = vec![l_enc[0].finish_chunk().unwrap()];
            lw_par.write_row_group(&mut chunks).unwrap();
            l_enc[0].recycle(chunks.pop().unwrap());
        }
        let (_, actual_list) = lw_par.finish_into_inner().unwrap();
        assert_eq!(actual_list, expected_list);
    }

    #[test]
    fn observed_crs_bindings_skips_strings_and_non_json_metadata() {
        use super::{ColumnEncoder, IrField, IrSchema, IrType};

        let schema = IrSchema::new(vec![
            IrField::new("id", IrType::Int32, false),
            IrField::new("s", IrType::Utf8, false),
            IrField::new("ls", IrType::LargeUtf8, false),
            IrField::new("sv", IrType::Utf8View, false),
            IrField::new("b", IrType::Binary, false),
            IrField::new("bv", IrType::BinaryView, false),
        ]);
        let parquet = par1_ir::schema::ir_to_parquet_schema(&schema, false, None).unwrap();

        // Without JSON entries or duplicates, no encoder allocates CrsMetadata.
        let opts_plain = WriteOptions::new()
            .with_metadata("ARROW:schema", Some("/////w==".to_owned()))
            .with_metadata("big", Some("x".repeat(4096)));
        let encoders_plain =
            ColumnEncoder::try_new_for_schema(&schema, &parquet, &opts_plain).unwrap();
        assert!(
            encoders_plain
                .iter()
                .all(|e| e.geospatial.plain_binary_crs_metadata().is_none())
        );

        // With a JSON entry plus unrelated non-JSON metadata, only Binary/BinaryView
        // encoders share one CrsMetadata containing solely the JSON entry.
        let opts_json =
            opts_plain.with_metadata("local", Some(r#"{"type":"ProjectedCRS"}"#.to_owned()));
        let encoders_json =
            ColumnEncoder::try_new_for_schema(&schema, &parquet, &opts_json).unwrap();
        for (idx, enc) in encoders_json.iter().enumerate().take(4) {
            assert!(
                enc.geospatial.plain_binary_crs_metadata().is_none(),
                "non-binary column {idx} must not hold CrsMetadata"
            );
        }
        let b_meta = encoders_json[4]
            .geospatial
            .plain_binary_crs_metadata()
            .expect("Binary encoder shares CrsMetadata");
        let bv_meta = encoders_json[5]
            .geospatial
            .plain_binary_crs_metadata()
            .expect("BinaryView encoder shares CrsMetadata");
        assert!(Arc::ptr_eq(b_meta, bv_meta));
        let kvs = b_meta.metadata().unwrap();
        assert_eq!(kvs.len(), 1);
        assert_eq!(kvs[0].key(), "local");

        // A plain Binary field explicitly targeting Parquet STRING is Disabled
        // and never holds CrsMetadata.
        let bin_as_str_pq = par1_format::schema::SchemaDescriptor::new(
            par1_format::schema::GroupType::builder("root")
                .with_fields(vec![
                    par1_format::schema::PrimitiveType::builder(
                        "b",
                        par1_format::types::PhysicalType::BYTE_ARRAY,
                    )
                    .with_repetition(par1_format::types::Repetition::REQUIRED)
                    .with_logical_type(par1_format::types::LogicalType::String)
                    .build()
                    .unwrap()
                    .into(),
                ])
                .build()
                .unwrap(),
        );
        let single_bin = IrSchema::new(vec![IrField::new("b", IrType::Binary, false)]);
        let enc_str =
            ColumnEncoder::try_new_for_schema(&single_bin, &bin_as_str_pq, &opts_json).unwrap();
        assert!(enc_str[0].geospatial.plain_binary_crs_metadata().is_none());
    }
}
