//! Per-leaf column encoding: [`ColumnEncoder`] drives level encoding, page
//! sizing, value/dictionary encoding, compression, bloom filtering, and
//! statistics collection to produce reusable [`EncodedChunk`]s.

mod bloom;
mod boolean;
mod byte;
mod chunk;
pub(crate) mod dict_input;
mod dictionary;
mod encoding;
mod flba;
pub(crate) mod input;
mod metadata;
mod nested_write;
mod page;
mod primitive;
#[cfg(test)]
mod referred_tests;
pub(crate) mod store;
mod values;

use std::sync::Arc;

use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
use par1_arrow::{InputAdapter, LeafColumn};
use par1_ir::levels::{Levels, MAX_LEVEL};
use par1_ir::schema::{DataType, Field, Schema};
use par1_ir::{IrColumn, Mask};

use self::dict_input::keyed_values;
use crate::leaf::{IrLeaf, check_flat, check_type, incompatible, leaf_fields, types_compatible};
use par1_compress::SegmentBuf;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_format::types::Type as PhysicalType;

use crate::properties::WriterProperties;

pub use chunk::EncodedChunk;

use bloom::ChunkHashes;
use boolean::BoolEncoder;
use byte::ByteArrayEncoder;
use byte::input::ByteKind;
use encoding::check_encoding;
use flba::FlbaEncoder;
use metadata::{ChunkMetrics, MetadataSettings, PageCounts};
use nested_write::NestedConfig;
use page::PageWriter;
use store::ChunkStore;
use values::{Decision, Step, ValueEncoder};

/// Encodes the [`IrLeaf`]s of one Parquet leaf column into
/// [`EncodedChunk`]s, one per row group.
///
/// An encoder is reused across row groups: [`Self::finish_chunk`] resets it
/// but keeps its buffers. Encoders are `Send`, so the columns of a row group
/// can be encoded on separate threads and the chunks appended in order with
/// [`FileWriter::append_chunk`](crate::FileWriter::append_chunk).
///
/// Input that [`Self::write`] rejects as invalid leaves the encoder as it
/// was. After any other error the chunk is incomplete, and every later call
/// to [`Self::write`] or [`Self::finish_chunk`] returns an error.
pub struct ColumnEncoder {
    descr: Arc<ColumnDescriptor>,
    /// The leaf field the encoder writes, whose type the leaves must have.
    field: Field,
    /// Whether an error left the chunk incomplete.
    failed: bool,
    nullable: bool,
    /// For columns with repetition levels or definition levels above 1.
    nested: Option<NestedConfig>,
    values: Box<dyn ValueEncoder>,
    input: InputAdapter,
    page: OpenPage,
    pages: PageWriter,
    store: ChunkStore,
    /// A returned dictionary page buffer.
    spare_dictionary: SegmentBuf,
    chunk: ChunkMetrics,
    /// Whether a chunk whose data pages are all dictionary-encoded gets a
    /// bloom filter, if the column has them.
    bloom_for_dictionary_chunks: bool,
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
    array: Arc<IrColumn>,
    offset: usize,
    len: usize,
    nulls: usize,
}

/// The rows `rows` of a nested leaf, at its levels `levels`.
#[derive(Debug)]
struct LevelSpan {
    array: Arc<IrColumn>,
    levels: Arc<Levels>,
    rows: std::ops::Range<usize>,
    level_range: std::ops::Range<usize>,
}

impl ColumnEncoder {
    /// Creates an encoder for the leaf column `descr` of the Arrow `field`,
    /// the leaf's own field: for a column nested in a struct, list or map,
    /// the innermost field, such as a list's item.
    ///
    /// The chunks carry `descr` in
    /// [`ColumnCloseResult::column_descr`](par1_format::file::ColumnCloseResult::column_descr),
    /// and a file writer appends them only where its schema has an equal
    /// leaf.
    ///
    /// Returns [`ParquetError::NYI`] for column types and [`WriterProperties`]
    /// this writer does not support yet.
    pub fn try_new(
        field: &ArrowField,
        descr: Arc<ColumnDescriptor>,
        props: &WriterProperties,
    ) -> Result<Self> {
        Self::try_new_ir(&par1_arrow::field_from_arrow(field)?, descr, props)
    }

    pub(crate) fn try_new_ir(
        field: &Field,
        descr: Arc<ColumnDescriptor>,
        props: &WriterProperties,
    ) -> Result<Self> {
        check_supported(field, &descr, props)?;
        let values = value_encoder(field, &descr, props)?;
        let pages = PageWriter::try_new(&descr, props, values.header_value_len())?;
        let settings = MetadataSettings::new(&descr, props);

        Ok(Self {
            field: field.clone(),
            chunk: ChunkMetrics::new(settings, &descr),
            nullable: descr.max_def_level() > 0,
            nested: NestedConfig::new(&descr, props),
            failed: false,
            descr,
            values,
            input: InputAdapter::default(),
            page: OpenPage::default(),
            pages,
            store: ChunkStore::default(),
            spare_dictionary: SegmentBuf::default(),
            bloom_for_dictionary_chunks: props.bloom_filter_for_dictionary_encoded_chunks(),
        })
    }

    /// Creates the encoders for every leaf column of `parquet`, which must be
    /// the Parquet schema of `schema`.
    pub fn try_new_for_schema(
        schema: &ArrowSchema,
        parquet: &SchemaDescriptor,
        props: &WriterProperties,
    ) -> Result<Vec<Self>> {
        Self::try_new_for_ir_schema(&par1_arrow::schema_from_arrow(schema)?, parquet, props)
    }

    pub(crate) fn try_new_for_ir_schema(
        schema: &Schema,
        parquet: &SchemaDescriptor,
        props: &WriterProperties,
    ) -> Result<Vec<Self>> {
        for field in schema.fields() {
            check_type(field.data_type())?;
        }

        let leaves: Vec<&Field> = schema
            .fields()
            .iter()
            .flat_map(|f| leaf_fields(f))
            .collect();

        if leaves.len() != parquet.num_columns() {
            return Err(ParquetError::General(format!(
                "Input schema maps to {} leaf columns but Parquet schema has {}",
                leaves.len(),
                parquet.num_columns()
            )));
        }

        leaves
            .into_iter()
            .zip(parquet.columns())
            .map(|(field, descr)| Self::try_new_ir(field, Arc::clone(descr), props))
            .collect()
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
    /// Returns an error, leaving the encoder as it was, for a leaf computed
    /// from an array whose type is incompatible with this encoder's field,
    /// such as a decimal of another scale.
    pub fn write(&mut self, leaf: &LeafColumn) -> Result<()> {
        self.check_usable()?;
        let leaf = self.check(leaf)?;
        self.write_checked(&leaf)
    }

    /// [`Self::write`] for a `leaf` that passed [`Self::check`].
    pub(crate) fn write_checked(&mut self, leaf: &IrLeaf) -> Result<()> {
        self.write_range(leaf, 0, leaf.len())
    }

    /// Writes the rows `start..end` of a `leaf` that passed [`Self::check`].
    pub(crate) fn write_range(&mut self, leaf: &IrLeaf, start: usize, end: usize) -> Result<()> {
        self.check_usable()?;
        let result = match leaf.levels() {
            None => self.write_rows(leaf.array(), start, end),
            Some(levels) => {
                let level = levels.level(start);
                self.write_nested(leaf.array(), levels, start, end, level)
            }
        };

        self.failed = result.is_err();
        result
    }

    fn check_usable(&self) -> Result<()> {
        if self.failed {
            return Err(ParquetError::General(format!(
                "an earlier error left the chunk of column '{}' incomplete",
                self.descr.path()
            )));
        }

        Ok(())
    }

    fn write_rows(&mut self, array: &Arc<IrColumn>, mut offset: usize, end: usize) -> Result<()> {
        while offset < end {
            let page_rows = self.values.page_rows();
            let cap = (end - offset).min(page_rows - self.page.rows);
            let (rows, values) = match self.values.step(array.as_ref(), offset, cap, false)? {
                Step::Took { rows, values } => (rows, values),
                Step::FlushPage => {
                    self.flush_page()?;
                    continue;
                }
                Step::Check => {
                    self.check_dictionary()?;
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
                self.check_dictionary()?;
            }

            if self.page.rows == self.values.page_rows() {
                self.flush_page()?;
            }
        }

        Ok(())
    }

    /// Acts on the value encoder's dictionary check, and returns its decision.
    fn check_dictionary(&mut self) -> Result<Decision> {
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
                        self.write_rows(&s.array, s.offset, s.offset + s.len)?;
                    }
                }

                for s in &spans {
                    let (rows, level) = (s.rows.clone(), s.level_range.start);
                    self.write_nested(&s.array, &s.levels, rows.start, rows.end, level)?;
                }
            }
            Decision::Fallback => {
                if self.page.levels > 0 {
                    self.flush_page()?;
                }
                self.values.switch_to_fallback();
            }
        }

        Ok(decision)
    }

    /// Returns the error [`Self::write`] would return for `leaf`, if any.
    pub(crate) fn check(&mut self, leaf: &LeafColumn) -> Result<IrLeaf> {
        if let Some(error) = leaf.error() {
            return Err(ParquetError::InvalidInput(format!(
                "{error} (column '{}')",
                self.descr.path()
            )));
        }
        let original = par1_arrow::type_from_arrow_checked(leaf.data_type())?;
        let (ty, array) = if crate::leaf::logical_type(&original) == &DataType::Null {
            (
                DataType::Null,
                IrColumn::new(
                    par1_ir::column::ColumnData::Null,
                    0,
                    leaf.array().len(),
                    None,
                )?,
            )
        } else {
            (
                par1_arrow::type_from_arrow_checked(leaf.array().data_type())?,
                self.input.column(leaf.array().as_ref())?,
            )
        };
        let leaf = if let Some(levels) = leaf.levels() {
            let (levels, rows) = levels.to_compact_ir(array.len(), leaf.array().nulls())?;
            IrLeaf::try_project(ty, &array, Arc::new(levels), rows)?
        } else {
            IrLeaf::try_new(ty, array, None)?
        };
        self.check_ir(&leaf)?;
        Ok(leaf)
    }

    pub(crate) fn check_ir(&mut self, leaf: &IrLeaf) -> Result<()> {
        let array = leaf.array().as_ref();

        if !types_compatible(self.field.data_type(), leaf.data_type()) {
            return Err(incompatible(&self.field, leaf.data_type()));
        }

        let levels = leaf.levels().map(|l| (l.max_def, l.max_rep));
        let expected = self.nested.map(|n| (n.max_def, n.max_rep));

        if levels != expected {
            return Err(ParquetError::InvalidInput(format!(
                "Incompatible leaf: column '{}' has definition and repetition levels {expected:?}, the leaf {levels:?}",
                self.descr.path()
            )));
        }

        if !self.nullable && array.nulls().is_some_and(|nulls| nulls.null_count() > 0) {
            return Err(ParquetError::InvalidInput(format!(
                "Column '{}' is declared as non-nullable but contains null values",
                self.descr.path()
            )));
        }

        // Type errors surface here rather than when the page is encoded.
        self.values.check_array(array)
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
        if self.page.levels > 0 {
            self.flush_page()?;
        }

        let dictionary = self.write_dictionary_page()?;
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

        close.map(|mut close| {
            close.bloom_filter = summary.bloom_filter;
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

    /// Encodes the open page into the chunk store and records it.
    fn flush_page(&mut self) -> Result<()> {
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
            .record_data_page(page, counts, histograms?, self.values.as_ref())
    }
}

/// Returns [`ParquetError::NYI`] for a leaf column `descr` of `field`, or
/// for writer properties of it, that would change the output and are not
/// implemented yet.
fn check_supported(
    field: &Field,
    descr: &ColumnDescriptor,
    props: &WriterProperties,
) -> Result<()> {
    check_flat(field.data_type())?;
    let nyi = |what: &str| {
        Err(ParquetError::NYI(format!(
            "par1 does not support {what} yet"
        )))
    };

    // `parquet` counts the Arrow values, which this conversion merges
    let (values, _) = keyed_values(field.data_type());

    if props.write_row_group_number_distinct_values()
        && *values == DataType::Date64
        && descr.physical_type() == PhysicalType::INT32
    {
        return nyi("distinct value counts of Date64 stored as INT32");
    }

    check_encoding(descr, props)?;

    if descr.max_def_level() > i16::from(MAX_LEVEL) || descr.max_rep_level() > i16::from(MAX_LEVEL)
    {
        return Err(ParquetError::NYI(format!(
            "par1 cannot write levels above {MAX_LEVEL}"
        )));
    }

    Ok(())
}

/// The value encoder of `field` stored in the leaf column `descr`.
///
/// Returns [`ParquetError::NYI`] for combinations this writer cannot encode.
fn value_encoder(
    field: &Field,
    descr: &ColumnDescriptor,
    props: &WriterProperties,
) -> Result<Box<dyn ValueEncoder>> {
    let data_type = field.data_type();
    let nyi = || {
        ParquetError::NYI(format!(
            "par1 cannot write {data_type} as {} yet",
            descr.physical_type()
        ))
    };

    let (values, _) = keyed_values(data_type);
    let mut encoder: Box<dyn ValueEncoder> = match (ByteKind::of(values), descr.physical_type()) {
        (Some(_), PhysicalType::BYTE_ARRAY) => Box::new(ByteArrayEncoder::try_new(descr, props)?),
        (Some(_), _) => return Err(nyi()),
        (None, PhysicalType::BOOLEAN) if *values == DataType::Boolean => {
            Box::new(BoolEncoder::try_new(descr, props)?)
        }
        (None, PhysicalType::FIXED_LEN_BYTE_ARRAY) => {
            Box::new(FlbaEncoder::try_new(data_type, descr, props).ok_or_else(nyi)?)
        }
        (None, _) => primitive::try_new(data_type, descr, props).ok_or_else(nyi)?,
    };

    if let Some(hashes) = ChunkHashes::try_new(props, descr.path())? {
        encoder.set_hashes(hashes);
    }

    Ok(encoder)
}

/// Selects a window of a validity bitmap, omitting null-free input.
fn mask_window(
    nulls: Option<Mask<'_>>,
    offset: usize,
    len: usize,
) -> par1_format::errors::Result<Option<par1_ir::Mask<'_>>> {
    Ok(nulls
        .filter(|m| m.known_valid_count() != Some(m.len()))
        .map(|m| m.window(offset, len))
        .transpose()?)
}

/// As `mask_window`, with the count already determined by the page planner.
fn known_mask_window(
    nulls: Option<Mask<'_>>,
    offset: usize,
    len: usize,
    valid: usize,
) -> par1_format::errors::Result<Option<par1_ir::Mask<'_>>> {
    Ok(nulls
        .filter(|_| valid != len)
        .map(|m| m.window_with_valid(offset, len, valid))
        .transpose()?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_format::types::Compression;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use crate::properties::{WriterProperties, WriterVersion};
    use crate::{FileWriter, LeafColumn};

    #[test]
    fn repeated_nested_ranges_keep_sliced_bitmap_coordinates() {
        use arrow_array::{Array, BooleanArray, ListArray};
        use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
        let values = BooleanArray::from(vec![
            Some(false),
            Some(true),
            Some(true),
            None,
            Some(false),
            Some(true),
            Some(false),
        ])
        .slice(2, 5);
        let items = Arc::new(Field::new("item", DataType::Boolean, true));
        let list = ListArray::try_new(
            items,
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 2, 2, 5])),
            Arc::new(values),
            Some(NullBuffer::from(vec![true, false, true, true])),
        )
        .unwrap();
        let array: ArrayRef = Arc::new(list);
        let field = Field::new("flags", array.data_type().clone(), true);
        let schema = Arc::new(Schema::new(vec![field.clone()]));
        let leaves = LeafColumn::compute(&field, &array).unwrap();
        let leaf = &leaves[0];
        assert!(leaf.array().to_data().offset() > 0);
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(1)
            .build();
        let mut bytes = Vec::new();
        let mut writer = FileWriter::try_new(&mut bytes, schema, Some(props)).unwrap();
        let mut columns = writer.column_encoders().unwrap();
        let column = &mut columns[0];
        let prepared = column.check(leaf).unwrap();
        assert_eq!(prepared.array().len(), 4);
        writer.start_row_group().unwrap();
        for (start, end) in [(0, 1), (1, 3), (3, 4)] {
            column.write_range(&prepared, start, end).unwrap();
        }
        writer
            .append_chunk(&mut column.finish_chunk().unwrap())
            .unwrap();
        writer.close_row_group().unwrap();
        writer.close().unwrap();
        let batch = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(bytes))
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(batch.column(0).as_ref(), array.as_ref());
    }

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
    fn write(props: &WriterProperties, overflow: bool) -> Bytes {
        let (schema, arrays) = columns();
        let mut out = Vec::new();
        let mut writer =
            FileWriter::try_new(&mut out, Arc::clone(&schema), Some(props.clone())).unwrap();
        let mut encoders = writer.column_encoders().unwrap();

        if overflow {
            for encoder in &mut encoders {
                encoder.pages.compressor_mut().unwrap().set_never_fits();
            }
        }

        for _ in 0..2 {
            writer.start_row_group().unwrap();

            for ((encoder, field), array) in encoders.iter_mut().zip(schema.fields()).zip(&arrays) {
                for leaf in LeafColumn::compute(field, array).unwrap() {
                    encoder.write(&leaf).unwrap();
                }

                let mut chunk = encoder.finish_chunk().unwrap();
                writer.append_chunk(&mut chunk).unwrap();
                encoder.recycle(chunk);
            }

            writer.close_row_group().unwrap();
        }

        writer.close().unwrap();
        Bytes::from(out)
    }

    /// The open page of a flat column takes its null count from the value
    /// encoder's step, without recounting the validity bitmap.
    #[test]
    fn flat_segments_count_the_nulls_of_the_input() {
        let field = Field::new("i", DataType::Int64, true);
        let array: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(3), None, None]));

        let mut out = Vec::new();
        let writer =
            FileWriter::try_new(&mut out, Arc::new(Schema::new(vec![field.clone()])), None)
                .unwrap();
        let mut encoders = writer.column_encoders().unwrap();

        for leaf in LeafColumn::compute(&field, &array).unwrap() {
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
        let writer =
            FileWriter::try_new(&mut out, Arc::new(Schema::new(vec![field.clone()])), None)
                .unwrap();
        let mut encoders = writer.column_encoders().unwrap();

        for leaf in LeafColumn::compute(&field, &array).unwrap() {
            encoders[0].write(&leaf).unwrap();
        }

        let page = &encoders[0].page;
        assert_eq!(page.rows, 5);
        assert_eq!(page.levels, 6);
        assert_eq!(page.nulls, 4);
        assert_eq!(page.values(), 2);

        let segment_nulls: usize = page.segments.iter().map(|s| s.nulls).sum();
        let segment_values: usize = page.segments.iter().map(|s| s.len - s.nulls).sum();
        assert_eq!(segment_nulls, 0);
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
            #[cfg(feature = "flate2")]
            Compression::GZIP(Default::default()),
            #[cfg(feature = "brotli")]
            Compression::BROTLI(Default::default()),
        ];

        let versions = [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0];
        for codec in codecs {
            for (version, checksum) in versions.into_iter().flat_map(|v| [(v, false), (v, true)]) {
                let props = WriterProperties::builder()
                    .set_compression(codec)
                    .set_writer_version(version)
                    .set_data_page_row_count_limit(4000)
                    .set_dictionary_page_size_limit(64 << 10)
                    .set_page_checksum_enabled(checksum)
                    .build();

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
}
