//! Reads the footer while deferring column chunk decoding until first use.
//!
//! Row counts, file offsets, and recorded compressed sizes are available
//! from the row group summaries. This lets the reader locate rows and,
//! when the summaries suffice, assign groups to byte ranges without
//! decoding individual column chunks.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::footer::{
    FOOTER_TAIL_LEN, read_column_order, read_key_values, resolve_column_orders, tail_metadata_len,
};
use super::page_index::index_range;
use super::row_group::{
    decode_column_chunks_slice, decode_single_column_chunk, read_sorting_column,
};
use super::schema::read_schema;
use super::skip::ColumnChunkSkipper;
use super::{
    DecodeResult, ErrorKind, Fields, MetadataOptions, capacity, footer_error, lossy_string,
    read_list, require,
};
use crate::errors::{ParquetError, Result};
use crate::metadata::fields::*;
use crate::metadata::{
    ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata, SortingColumn,
};
use crate::schema::SchemaDescriptor;
use crate::thrift::{Decoder, ElementType, FieldType, ThriftError};

/// `RowGroup` minimum wire size (columns header + total_byte_size + num_rows + stop).
const MIN_ROW_GROUP_LEN: usize = 2 + 2 + 2 + 1;
/// `SortingColumn` minimum wire size.
const MIN_SORTING_COLUMN_LEN: usize = 2 + 1 + 1 + 1;
/// `ColumnChunk` minimum wire size (used only to cap pre-allocation on malformed inputs).
const MIN_COLUMN_CHUNK_LEN: usize = 2 + 1 + 7 * 2 + 1 + 1;

/// Row-group scalar metadata parsed eagerly while column chunks remain
/// unparsed inside [`ThriftFooter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowGroupSummary {
    num_rows: i64,
    total_byte_size: i64,
    file_offset: Option<i64>,
    total_compressed_size: Option<i64>,
    ordinal: Option<i16>,
    sorting_columns: Option<Vec<SortingColumn>>,
}

impl RowGroupSummary {
    /// Number of rows in this row group.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.num_rows
    }

    /// Total uncompressed byte size of this row group.
    #[inline]
    pub const fn total_byte_size(&self) -> i64 {
        self.total_byte_size
    }

    /// Optional file byte offset of this row group.
    #[inline]
    pub const fn file_offset(&self) -> Option<i64> {
        self.file_offset
    }

    /// Optional total compressed byte size recorded on this row group
    /// (`RowGroup.total_compressed_size`).
    #[inline]
    pub const fn total_compressed_size(&self) -> Option<i64> {
        self.total_compressed_size
    }

    /// Optional ordinal of this row group.
    #[inline]
    pub const fn ordinal(&self) -> Option<i16> {
        self.ordinal
    }

    /// Optional sorting columns recorded on this row group.
    #[inline]
    pub fn sorting_columns(&self) -> Option<&[SortingColumn]> {
        self.sorting_columns.as_deref()
    }

    fn heap_size(&self) -> usize {
        self.sorting_columns
            .as_deref()
            .map_or(0, std::mem::size_of_val)
    }
}

/// Out-of-line page-index locations extracted from one `ColumnChunk` without
/// decoding `ColumnMetaData` statistics or encodings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChunkIndexLocations {
    /// File offset of the column index, if recorded.
    pub column_index_offset: Option<i64>,
    /// Byte length of the column index, if recorded.
    pub column_index_length: Option<i32>,
    /// File offset of the offset index, if recorded.
    pub offset_index_offset: Option<i64>,
    /// Byte length of the offset index, if recorded.
    pub offset_index_length: Option<i32>,
}

impl ChunkIndexLocations {
    /// Validated file byte range of the column index, if both offset and
    /// length are set. Errors if either is negative.
    pub fn column_index_range(&self) -> Result<Option<Range<u64>>> {
        index_range(
            self.column_index_offset,
            self.column_index_length,
            "column index",
        )
    }

    /// Validated file byte range of the offset index, if both offset and
    /// length are set. Errors if either is negative.
    pub fn offset_index_range(&self) -> Result<Option<Range<u64>>> {
        index_range(
            self.offset_index_offset,
            self.offset_index_length,
            "offset index",
        )
    }
}

/// Parquet footer retaining its raw Thrift `FileMetaData` bytes and per-chunk
/// byte boundaries so individual [`ColumnChunkMetadata`] entries are decoded
/// only when requested.
///
/// Structural validation (truncated Thrift framing, invalid lengths, schema vs.
/// row-group column counts, column orders, and row-count sum overflow) runs
/// eagerly during [`decode_lazy_footer_body`] / [`decode_lazy_footer`].
#[derive(Debug)]
pub struct ThriftFooter {
    raw: Box<[u8]>,
    options: MetadataOptions,
    properties: FileProperties,
    schema: Arc<SchemaDescriptor>,
    row_groups: Box<[RowGroupSummary]>,
    /// Byte offset inside `raw` where each row group's first `ColumnChunk` begins.
    rg_chunk_starts: Box<[u32]>,
    /// End byte offset inside `raw` of chunk `(rg, col)` at `rg * num_columns + col`.
    chunk_ends: Box<[u32]>,
    decoded_chunks: AtomicUsize,
}

impl ThriftFooter {
    /// Decodes a [`ThriftFooter`] from raw Thrift `FileMetaData` body bytes.
    pub fn decode_body(raw: Box<[u8]>, options: MetadataOptions) -> Result<Self> {
        decode_lazy_footer_body(raw, options)
    }

    /// Decodes a [`ThriftFooter`] from a buffer ending with Thrift
    /// `FileMetaData`, its 4-byte length, and `PAR1` magic.
    pub fn decode(buf: &[u8], options: MetadataOptions) -> Result<Self> {
        decode_lazy_footer(buf, options)
    }

    /// File-level footer properties.
    #[inline]
    pub fn properties(&self) -> &FileProperties {
        &self.properties
    }

    /// The Parquet schema.
    #[inline]
    pub fn schema(&self) -> &SchemaDescriptor {
        &self.schema
    }

    /// Shared handle to the Parquet schema.
    #[inline]
    pub fn schema_ptr(&self) -> &Arc<SchemaDescriptor> {
        &self.schema
    }

    /// Total row count recorded in the footer properties.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.properties.num_rows()
    }

    /// Number of row groups recorded in the footer.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.row_groups.len()
    }

    /// Scalar summary of row group `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_row_groups()`.
    #[inline]
    pub fn row_group_summary(&self, i: usize) -> &RowGroupSummary {
        &self.row_groups[i]
    }

    /// Scalar summary of row group `i`, or `None` if out of bounds.
    #[inline]
    pub fn get_row_group_summary(&self, i: usize) -> Option<&RowGroupSummary> {
        self.row_groups.get(i)
    }

    /// Number of individual column chunks decoded so far on this lazy footer.
    #[inline]
    pub fn decoded_chunk_count(&self) -> usize {
        self.decoded_chunks.load(Ordering::Relaxed)
    }

    /// Returns the raw Thrift byte slice of column chunk `(row_group, column)`.
    fn chunk_slice(&self, row_group: usize, column: usize) -> Result<&[u8]> {
        let num_rgs = self.row_groups.len();
        let num_cols = self.schema.num_columns();
        if row_group >= num_rgs || column >= num_cols {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Row group {row_group}, column {column} is not in a file of {num_rgs} row groups and {num_cols} columns"
            )));
        }
        let idx = row_group * num_cols + column;
        let start = if column == 0 {
            self.rg_chunk_starts[row_group] as usize
        } else {
            self.chunk_ends[idx - 1] as usize
        };
        let end = self.chunk_ends[idx] as usize;
        Ok(&self.raw[start..end])
    }

    /// Decodes a single column chunk `(row_group, column)` on demand.
    ///
    /// Any Thrift or validation error names `(row_group, column)`.
    pub fn decode_column(&self, row_group: usize, column: usize) -> Result<ColumnChunkMetadata> {
        let slice = self.chunk_slice(row_group, column)?;
        self.decoded_chunks.fetch_add(1, Ordering::Relaxed);
        let leaf = self.schema.column(column);
        decode_single_column_chunk(slice, leaf, &self.options).map_err(|e| {
            e.in_column(column)
                .into_parquet(format_args!("Parquet footer: row group {row_group}"))
        })
    }

    /// Decodes every column chunk of `row_group` into a materialized
    /// [`RowGroupMetadata`].
    pub fn decode_row_group(&self, row_group: usize) -> Result<RowGroupMetadata> {
        let Some(summary) = self.row_groups.get(row_group) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Row group {row_group} is out of bounds for {} row groups",
                self.row_groups.len()
            )));
        };
        let mut rg = RowGroupMetadata::default();
        rg.set_num_rows(summary.num_rows);
        rg.set_total_byte_size(summary.total_byte_size);
        rg.set_file_offset(summary.file_offset);
        rg.set_total_compressed_size(summary.total_compressed_size);
        rg.set_ordinal(summary.ordinal);
        rg.set_sorting_columns(summary.sorting_columns.clone());

        let num_cols = self.schema.num_columns();
        if num_cols > 0 {
            let start = self.rg_chunk_starts[row_group] as usize;
            let end = self.chunk_ends[(row_group + 1) * num_cols - 1] as usize;
            self.decoded_chunks.fetch_add(num_cols, Ordering::Relaxed);
            decode_column_chunks_slice(
                &self.raw[start..end],
                &mut rg,
                self.schema.columns(),
                &self.options,
            )
            .map_err(|e| e.into_parquet(format_args!("Parquet footer: row group {row_group}")))?;
        }
        Ok(rg)
    }

    /// Materializes every row group and column chunk into a complete
    /// [`DecodedFooter`] without performing any storage I/O.
    pub fn materialize(&self) -> Result<DecodedFooter> {
        let mut row_groups = Vec::with_capacity(self.row_groups.len());
        for rg in 0..self.row_groups.len() {
            row_groups.push(self.decode_row_group(rg)?);
        }
        Ok(DecodedFooter::new(
            self.properties.clone(),
            Arc::clone(&self.schema),
            row_groups.into(),
        ))
    }

    /// Extracts only the outer `ColumnChunk` page-index offset/length fields
    /// for `(row_group, column)` without decoding `ColumnMetaData` statistics
    /// or encodings.
    pub fn scan_page_index_locations(
        &self,
        row_group: usize,
        column: usize,
    ) -> Result<ChunkIndexLocations> {
        let slice = self.chunk_slice(row_group, column)?;
        scan_chunk_index_locations(slice).map_err(|e| {
            e.in_column(column)
                .into_parquet(format_args!("Parquet footer: row group {row_group}"))
        })
    }

    /// Scans all row-group chunks for recorded structure file offsets (data,
    /// dictionary, index, column-index, offset-index, and bloom-filter offsets)
    /// within `1..=file_size`, returning them sorted and deduplicated without
    /// decoding statistics, encodings, or size statistics.
    pub fn collect_structure_offsets(&self, file_size: u64) -> Result<Vec<u64>> {
        let num_rgs = self.row_groups.len();
        let num_cols = self.schema.num_columns();
        let mut offsets = Vec::with_capacity(num_rgs.saturating_mul(num_cols));
        for rg in 0..num_rgs {
            for col in 0..num_cols {
                let slice = self.chunk_slice(rg, col)?;
                scan_chunk_structure_offsets(slice, file_size, &mut offsets).map_err(|e| {
                    e.in_column(col)
                        .into_parquet(format_args!("Parquet footer: row group {rg}"))
                })?;
            }
        }
        offsets.sort_unstable();
        offsets.dedup();
        Ok(offsets)
    }

    /// Approximate heap bytes retained by this lazy footer, excluding
    /// `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        self.raw.len()
            + self.properties.heap_size()
            + self.schema.heap_size()
            + std::mem::size_of_val(self.row_groups.as_ref())
            + self
                .row_groups
                .iter()
                .map(RowGroupSummary::heap_size)
                .sum::<usize>()
            + std::mem::size_of_val(self.rg_chunk_starts.as_ref())
            + std::mem::size_of_val(self.chunk_ends.as_ref())
    }
}

/// Decodes a [`ThriftFooter`] from a buffer ending with Thrift `FileMetaData`,
/// its 4-byte little-endian length, and `PAR1` magic.
pub fn decode_lazy_footer(buf: &[u8], options: MetadataOptions) -> Result<ThriftFooter> {
    let len = tail_metadata_len(buf)?;
    let end = buf.len() - FOOTER_TAIL_LEN;
    let Some(start) = end.checked_sub(len) else {
        return Err(ParquetError::eof_fmt(format_args!(
            "Footer of {len} bytes, but only {end} bytes precede its length"
        )));
    };
    decode_lazy_footer_body(buf[start..end].to_vec().into_boxed_slice(), options)
}

/// Decodes a [`ThriftFooter`] from owned Thrift `FileMetaData` body bytes.
///
/// Validates footer framing, schema, column orders, per-row-group column
/// counts, and row-count sum overflow eagerly while deferring individual
/// `ColumnChunk` decoding until requested.
pub fn decode_lazy_footer_body(raw: Box<[u8]>, options: MetadataOptions) -> Result<ThriftFooter> {
    if raw.len() > u32::MAX as usize {
        return Err(ParquetError::general_fmt(format_args!(
            "Footer body of {} bytes exceeds u32 index limit",
            raw.len()
        )));
    }
    let buf_len = raw.len();
    let mut r = Decoder::new(&raw);
    let mut version = None;
    let mut schema: Option<Arc<SchemaDescriptor>> = None;
    let mut num_rows = None;
    let mut parsed_rgs: Option<IndexedRowGroups> = None;
    let mut deferred_rgs: Option<Range<usize>> = None;
    let mut key_value_metadata = None;
    let mut created_by = None;
    let mut column_orders = None;

    let mut fields = Fields::default();
    while let Some(f) = fields.next(&mut r).map_err(footer_error)? {
        match (f.id, f.ty) {
            (FIELD_FM_VERSION, FieldType::I32) => version = Some(r.i32().map_err(footer_error)?),
            (FIELD_FM_SCHEMA, FieldType::List) => schema = Some(read_schema(&mut r, buf_len)?),
            (FIELD_FM_NUM_ROWS, FieldType::I64) => num_rows = Some(r.i64().map_err(footer_error)?),
            (FIELD_FM_ROW_GROUPS, FieldType::List) => match &schema {
                Some(schema) => {
                    parsed_rgs = Some(index_row_groups(&mut r, buf_len, schema.num_columns())?);
                }
                None => {
                    let start = buf_len - r.remaining();
                    ColumnChunkSkipper::new()
                        .skip_row_groups_raw(&mut r)
                        .map_err(footer_error)?;
                    let end = buf_len - r.remaining();
                    deferred_rgs = Some(start..end);
                }
            },
            (FIELD_FM_KEY_VALUE_METADATA, FieldType::List) => {
                key_value_metadata = Some(read_key_values(&mut r).map_err(footer_error)?);
            }
            (FIELD_FM_CREATED_BY, FieldType::Binary) => {
                created_by = Some(lossy_string(r.binary().map_err(footer_error)?));
            }
            (FIELD_FM_COLUMN_ORDERS, FieldType::List) => {
                let orders = read_list(&mut r, ElementType::Struct, 1, read_column_order);
                column_orders = Some(orders.map_err(footer_error)?);
            }
            _ => r.skip(f.ty).map_err(footer_error)?,
        }
    }

    let missing = |name| footer_error(ThriftError::MissingField(name));
    let version = version.ok_or_else(|| missing("FileMetaData.version"))?;
    let schema = schema.ok_or_else(|| missing("FileMetaData.schema"))?;
    let num_rows = num_rows.ok_or_else(|| missing("FileMetaData.num_rows"))?;
    let indexed = match (parsed_rgs, deferred_rgs) {
        (Some(rgs), _) => rgs,
        (None, Some(range)) => {
            let end = range.end;
            let mut sub = Decoder::new(&raw[range]);
            index_row_groups(&mut sub, end, schema.num_columns())?
        }
        (None, None) => return Err(missing("FileMetaData.row_groups")),
    };
    let expected_chunks = indexed
        .summaries
        .len()
        .checked_mul(schema.num_columns())
        .ok_or_else(|| {
            ParquetError::general("Parquet footer: row group and column count overflow")
        })?;
    if indexed.chunk_ends.len() != expected_chunks {
        return Err(ParquetError::general_fmt(format_args!(
            "Parquet footer: indexed {} column chunks, expected {expected_chunks}",
            indexed.chunk_ends.len()
        )));
    }
    let column_orders = column_orders
        .map(|orders| resolve_column_orders(orders, &schema))
        .transpose()?;

    let properties = FileProperties::new(
        version,
        num_rows,
        created_by,
        key_value_metadata,
        column_orders,
    );
    Ok(ThriftFooter {
        raw,
        options,
        properties,
        schema,
        row_groups: indexed.summaries.into_boxed_slice(),
        rg_chunk_starts: indexed.rg_chunk_starts.into_boxed_slice(),
        chunk_ends: indexed.chunk_ends.into_boxed_slice(),
        decoded_chunks: AtomicUsize::new(0),
    })
}

struct IndexedRowGroups {
    summaries: Vec<RowGroupSummary>,
    rg_chunk_starts: Vec<u32>,
    chunk_ends: Vec<u32>,
}

/// Parses row-group scalar fields and skips column chunks via
/// [`ColumnChunkSkipper`], recording each chunk's end byte offset relative to
/// `base_len` (so offsets index directly into `ThriftFooter::raw`).
fn index_row_groups(
    r: &mut Decoder<'_>,
    base_len: usize,
    expected_columns: usize,
) -> Result<IndexedRowGroups> {
    let len = r
        .list_header()
        .and_then(|h| h.expect(ElementType::Struct))
        .map_err(footer_error)?;

    let min_rg_len = expected_columns
        .saturating_mul(MIN_COLUMN_CHUNK_LEN)
        .saturating_add(MIN_ROW_GROUP_LEN);
    let rg_cap = capacity(len, r.remaining(), min_rg_len);

    let mut summaries = Vec::with_capacity(rg_cap);
    let mut rg_chunk_starts = Vec::with_capacity(rg_cap);
    let mut chunk_ends = Vec::with_capacity(rg_cap.saturating_mul(expected_columns));
    let mut skipper = ColumnChunkSkipper::new();
    let mut total_rows: i64 = 0;

    for i in 0..len {
        let (summary, rg_start) =
            index_row_group(r, base_len, expected_columns, &mut skipper, &mut chunk_ends)
                .map_err(|e| e.into_parquet(format_args!("Parquet footer: row group {i}")))?;

        if summary.num_rows > 0 {
            total_rows = total_rows.checked_add(summary.num_rows).ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "Parquet footer: row group {i}: cumulative row count overflows i64"
                ))
            })?;
        }
        summaries.push(summary);
        rg_chunk_starts.push(rg_start);
    }

    Ok(IndexedRowGroups {
        summaries,
        rg_chunk_starts,
        chunk_ends,
    })
}

fn index_row_group(
    r: &mut Decoder<'_>,
    base_len: usize,
    expected_columns: usize,
    skipper: &mut ColumnChunkSkipper,
    chunk_ends: &mut Vec<u32>,
) -> DecodeResult<(RowGroupSummary, u32)> {
    const REQUIRED: [&str; 3] = [
        "RowGroup.columns",
        "RowGroup.total_byte_size",
        "RowGroup.num_rows",
    ];
    let mut summary = RowGroupSummary {
        num_rows: 0,
        total_byte_size: 0,
        file_offset: None,
        total_compressed_size: None,
        ordinal: None,
        sorting_columns: None,
    };
    let chunk_ends_start = chunk_ends.len();
    let mut rg_start = 0u32;
    let mut seen = 0u8;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_RG_COLUMNS, FieldType::List) => {
                chunk_ends.truncate(chunk_ends_start);
                let len = r.list_header()?.expect(ElementType::Struct)?;
                if len != expected_columns {
                    return Err(ErrorKind::ColumnCount {
                        schema: expected_columns,
                        row_group: len,
                    }
                    .into());
                }
                rg_start = (base_len - r.remaining()) as u32;
                skipper.skip_chunks_recording(r, len, base_len, chunk_ends)?;
                seen |= 1;
            }
            (FIELD_RG_TOTAL_BYTE_SIZE, FieldType::I64) => {
                summary.total_byte_size = r.i64()?;
                seen |= 2;
            }
            (FIELD_RG_NUM_ROWS, FieldType::I64) => {
                summary.num_rows = r.i64()?;
                seen |= 4;
            }
            (FIELD_RG_SORTING_COLUMNS, FieldType::List) => {
                let sorting = read_list(
                    r,
                    ElementType::Struct,
                    MIN_SORTING_COLUMN_LEN,
                    read_sorting_column,
                )?;
                summary.sorting_columns = Some(sorting);
            }
            (FIELD_RG_FILE_OFFSET, FieldType::I64) => summary.file_offset = Some(r.i64()?),
            (FIELD_RG_TOTAL_COMPRESSED_SIZE, FieldType::I64) => {
                summary.total_compressed_size = Some(r.i64()?);
            }
            (FIELD_RG_ORDINAL, FieldType::I16) => summary.ordinal = Some(r.i16()?),
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok((summary, rg_start))
}

/// Scans only the outer `ColumnChunk` page-index offset/length fields, skipping
/// `ColumnMetaData` without decoding statistics or encodings.
fn scan_chunk_index_locations(bytes: &[u8]) -> DecodeResult<ChunkIndexLocations> {
    let mut r = Decoder::new(bytes);
    let mut loc = ChunkIndexLocations::default();
    let mut fields = Fields::default();
    while let Some(f) = fields.next(&mut r)? {
        match (f.id, f.ty) {
            (FIELD_CC_OFFSET_INDEX_OFFSET, FieldType::I64) => {
                loc.offset_index_offset = Some(r.i64()?);
            }
            (FIELD_CC_OFFSET_INDEX_LENGTH, FieldType::I32) => {
                loc.offset_index_length = Some(r.i32()?);
            }
            (FIELD_CC_COLUMN_INDEX_OFFSET, FieldType::I64) => {
                loc.column_index_offset = Some(r.i64()?);
            }
            (FIELD_CC_COLUMN_INDEX_LENGTH, FieldType::I32) => {
                loc.column_index_length = Some(r.i32()?);
            }
            _ => r.skip(f.ty)?,
        }
    }
    Ok(loc)
}

/// Scans only integer file offsets inside a `ColumnChunk` and its nested
/// `ColumnMetaData` (skipping statistics, encodings, and size statistics).
fn scan_chunk_structure_offsets(
    bytes: &[u8],
    file_size: u64,
    out: &mut Vec<u64>,
) -> DecodeResult<()> {
    let mut push = |raw: i64| {
        if let Ok(o) = u64::try_from(raw)
            && o > 0
            && o <= file_size
        {
            out.push(o);
        }
    };
    let mut r = Decoder::new(bytes);
    let mut fields = Fields::default();
    while let Some(f) = fields.next(&mut r)? {
        match (f.id, f.ty) {
            (FIELD_CC_META_DATA, FieldType::Struct) => {
                let mut cm_fields = Fields::default();
                while let Some(cf) = cm_fields.next(&mut r)? {
                    match (cf.id, cf.ty) {
                        (
                            FIELD_CM_DATA_OFFSET
                            | FIELD_CM_INDEX_OFFSET
                            | FIELD_CM_DICT_OFFSET
                            | FIELD_CM_BLOOM_FILTER_OFFSET,
                            FieldType::I64,
                        ) => {
                            push(r.i64()?);
                        }
                        _ => r.skip(cf.ty)?,
                    }
                }
            }
            (FIELD_CC_OFFSET_INDEX_OFFSET | FIELD_CC_COLUMN_INDEX_OFFSET, FieldType::I64) => {
                push(r.i64()?);
            }
            _ => r.skip(f.ty)?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, FooterView, KeyValue,
        PageEncodingStats, RowGroupMetadata, SortingColumn, decode_footer_body, encode_footer,
        encode_footer_body,
    };
    use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use crate::statistics::{StatValue, Statistics};
    use crate::types::{
        CompressionCodec, Encoding, EncodingMask, PageType, PhysicalType, Repetition,
    };

    fn sample_schema(num_cols: usize) -> Arc<SchemaDescriptor> {
        let fields = (0..num_cols)
            .map(|i| {
                let name = format!("c{i}");
                PrimitiveType::builder(&name, PhysicalType::INT64)
                    .with_repetition(Repetition::OPTIONAL)
                    .build()
                    .unwrap()
                    .into()
            })
            .collect();
        let root = GroupType::builder("root")
            .with_fields(fields)
            .build()
            .unwrap();
        Arc::new(SchemaDescriptor::new(root))
    }

    fn sample_footer(num_rgs: usize, num_cols: usize) -> DecodedFooter {
        let schema = sample_schema(num_cols);
        let mut rgs = Vec::with_capacity(num_rgs);
        let mut offset = 4i64;
        for rg_idx in 0..num_rgs {
            let mut cols = Vec::with_capacity(num_cols);
            for col_idx in 0..num_cols {
                let mut encs = EncodingMask::default();
                encs.insert(Encoding::PLAIN);
                encs.insert(Encoding::RLE_DICTIONARY);
                let min_v = ((rg_idx * 100 + col_idx) as i64).to_le_bytes();
                let max_v = ((rg_idx * 100 + col_idx + 50) as i64).to_le_bytes();
                let stats =
                    Statistics::new(Some(StatValue::new(&min_v)), Some(StatValue::new(&max_v)))
                        .with_null_count(Some(col_idx as u64));
                let dict_off = offset;
                let data_off = offset + 32;
                let bloom_off = offset + 128;
                let ci_off = offset + 192;
                let oi_off = offset + 224;
                offset += 256;
                let chunk = ColumnChunkMetadata::new()
                    .with_compression(CompressionCodec::UNCOMPRESSED)
                    .with_encodings(encs)
                    .with_num_values(100)
                    .with_total_uncompressed_size(120)
                    .with_total_compressed_size(96)
                    .with_dictionary_page_offset(Some(dict_off))
                    .with_data_page_offset(data_off)
                    .with_statistics(Some(stats))
                    .with_encoding_stats(Some(vec![
                        PageEncodingStats::new(PageType::DICTIONARY_PAGE, Encoding::PLAIN, 1),
                        PageEncodingStats::new(PageType::DATA_PAGE, Encoding::RLE_DICTIONARY, 1),
                    ]))
                    .with_bloom_filter_offset(Some(bloom_off))
                    .with_bloom_filter_length(Some(48))
                    .with_column_index_offset(Some(ci_off))
                    .with_column_index_length(Some(24))
                    .with_offset_index_offset(Some(oi_off))
                    .with_offset_index_length(Some(16));
                cols.push(chunk);
            }
            let mut rg = RowGroupMetadata::from_columns(cols);
            rg.set_num_rows(100);
            rg.set_total_byte_size((num_cols * 120) as i64);
            rg.set_file_offset(Some((rg_idx * num_cols * 256 + 4) as i64));
            rg.set_ordinal(Some(rg_idx as i16));
            rg.set_sorting_columns(Some(vec![SortingColumn::new(0, false, false)]));
            rgs.push(rg);
        }
        let orders = FileProperties::column_orders_for(&schema);
        let props = FileProperties::new(
            2,
            (num_rgs * 100) as i64,
            Some("par1-test".into()),
            Some(vec![KeyValue::new("k".to_string(), Some("v".into()))]),
            Some(orders),
        );
        DecodedFooter::new(props, schema, rgs.into())
    }

    #[test]
    fn lazy_footer_materialize_locations_and_offsets_match_eager() {
        let footer = sample_footer(3, 6);
        let mut framed = Vec::new();
        encode_footer(
            &mut framed,
            footer.properties(),
            footer.schema(),
            footer.row_groups(),
            true,
        )
        .unwrap();

        for opts in [
            MetadataOptions::default(),
            MetadataOptions::new()
                .with_skip_statistics(true)
                .with_skip_encoding_stats(true),
        ] {
            let eager = decode_footer_body(&framed[..framed.len() - 8], &opts).unwrap();
            let lazy = decode_lazy_footer(&framed, opts).unwrap();

            assert_eq!(lazy.decoded_chunk_count(), 0);
            assert_eq!(lazy.properties(), eager.properties());
            assert_eq!(lazy.schema(), eager.schema());
            assert_eq!(lazy.num_rows(), eager.num_rows());
            assert_eq!(lazy.num_row_groups(), eager.num_row_groups());

            let eager_view = FooterView::from_eager(&eager);
            let lazy_view = FooterView::from_lazy(&lazy);
            for rg in 0..3 {
                assert_eq!(
                    lazy_view.row_group(rg).num_rows(),
                    eager.row_group(rg).num_rows()
                );
                assert_eq!(
                    lazy_view.row_group(rg).total_compressed_size(),
                    eager.row_group(rg).total_compressed_size()
                );
                assert_eq!(
                    lazy_view.row_group(rg).total_compressed_size(),
                    Some(eager.row_group(rg).compressed_size())
                );
                assert_eq!(
                    lazy_view.row_group(rg).sorting_columns(),
                    eager.row_group(rg).sorting_columns()
                );
                for col in 0..6 {
                    assert_eq!(
                        lazy_view.scan_page_index_locations(rg, col).unwrap(),
                        eager_view.scan_page_index_locations(rg, col).unwrap()
                    );
                }
            }
            assert_eq!(
                lazy_view.collect_structure_offsets(1_000_000).unwrap(),
                eager_view.collect_structure_offsets(1_000_000).unwrap()
            );
            // Scanning index locations and structure offsets decodes zero full chunks.
            assert_eq!(lazy.decoded_chunk_count(), 0);

            // Decoding a single chunk increments count by 1 and matches eager.
            let single = lazy_view.try_column(1, 4).unwrap();
            assert_eq!(lazy.decoded_chunk_count(), 1);
            assert_eq!(single, eager_view.try_column(1, 4).unwrap());

            // Full materialization matches eager across every row group and chunk.
            let materialized = lazy.materialize().unwrap();
            assert_eq!(materialized.properties(), eager.properties());
            assert_eq!(materialized.schema(), eager.schema());
            assert_eq!(materialized.row_groups(), eager.row_groups());
            assert_eq!(lazy.decoded_chunk_count(), 1 + 18);
        }
    }

    #[test]
    fn lazy_footer_handles_row_groups_encoded_before_schema() {
        let footer = sample_footer(2, 3);
        let mut normal = Vec::new();
        encode_footer_body(
            &mut normal,
            footer.properties(),
            footer.schema(),
            footer.row_groups(),
            true,
        )
        .unwrap();

        // Extract raw encoded field bytes for schema (field 2) and row_groups (field 4)
        // by locating their list payloads in the normal footer body, then re-emit with
        // row_groups BEFORE schema to test deferred indexing offset arithmetic.
        let mut r = Decoder::new(&normal);
        let mut fields = Fields::default();
        let mut schema_raw = None;
        let mut rg_raw = None;
        while let Some(f) = fields.next(&mut r).unwrap() {
            let start = normal.len() - r.remaining();
            r.skip(f.ty).unwrap();
            let end = normal.len() - r.remaining();
            match f.id {
                FIELD_FM_SCHEMA => schema_raw = Some(&normal[start..end]),
                FIELD_FM_ROW_GROUPS => rg_raw = Some(&normal[start..end]),
                _ => {}
            }
        }
        let schema_raw = schema_raw.unwrap();
        let rg_raw = rg_raw.unwrap();

        let mut reordered = Vec::new();
        // Field 1 (version): delta 1, I32 (5) -> 0x15; zigzag(2) = 4.
        reordered.extend_from_slice(&[0x15, 0x04]);
        // Field 4 (row_groups) BEFORE schema: long-form field header (delta 0, List=9) + zigzag(4)=8.
        reordered.push(FieldType::List as u8);
        reordered.push(8);
        reordered.extend_from_slice(rg_raw);
        // Field 3 (num_rows): long-form field header (delta 0, I64=6) + zigzag(3)=6 + zigzag(200)=[0x90, 0x03].
        reordered.push(FieldType::I64 as u8);
        reordered.push(6);
        reordered.extend_from_slice(&[0x90, 0x03]);
        // Field 2 (schema): long-form field header (delta 0, List=9) + zigzag(2)=4.
        reordered.push(FieldType::List as u8);
        reordered.push(4);
        reordered.extend_from_slice(schema_raw);
        // Struct stop byte.
        reordered.push(0);

        let eager = decode_footer_body(&reordered, &MetadataOptions::default()).unwrap();
        let lazy =
            decode_lazy_footer_body(reordered.into_boxed_slice(), MetadataOptions::default())
                .unwrap();
        assert_eq!(lazy.decoded_chunk_count(), 0);
        for rg in 0..2 {
            for col in 0..3 {
                assert_eq!(
                    lazy.decode_column(rg, col).unwrap(),
                    eager.row_group(rg).column(col).to_owned()
                );
            }
        }
        assert_eq!(lazy.materialize().unwrap().row_groups(), eager.row_groups());
    }

    #[test]
    fn lazy_footer_validates_structure_eagerly_and_reports_corrupt_chunk_with_coords() {
        let footer = sample_footer(2, 3);
        let mut body = Vec::new();
        encode_footer_body(
            &mut body,
            footer.properties(),
            footer.schema(),
            footer.row_groups(),
            true,
        )
        .unwrap();

        // 1) Truncated body is rejected eagerly.
        assert!(
            decode_lazy_footer_body(
                body[..body.len() / 2].to_vec().into_boxed_slice(),
                MetadataOptions::default()
            )
            .is_err()
        );

        // 2) Column count mismatch is rejected eagerly: combine a 3-column schema
        //    with a 1-column row group list so decode_lazy_footer_body observes the mismatch.
        let one_col_footer = sample_footer(2, 1);
        let mut one_col_body = Vec::new();
        encode_footer_body(
            &mut one_col_body,
            one_col_footer.properties(),
            one_col_footer.schema(),
            one_col_footer.row_groups(),
            true,
        )
        .unwrap();
        let extract_field = |buf: &[u8], target_id: i16| -> Vec<u8> {
            let mut r = Decoder::new(buf);
            let mut fields = Fields::default();
            while let Some(f) = fields.next(&mut r).unwrap() {
                let start = buf.len() - r.remaining();
                r.skip(f.ty).unwrap();
                let end = buf.len() - r.remaining();
                if f.id == target_id {
                    return buf[start..end].to_vec();
                }
            }
            panic!("missing field {target_id}");
        };
        let mut mismatch = Vec::new();
        mismatch.extend_from_slice(&[0x15, 0x04]); // field 1: version = 2
        mismatch.push(FieldType::List as u8);
        mismatch.push(4); // field 2: 3-column schema
        mismatch.extend_from_slice(&extract_field(&body, FIELD_FM_SCHEMA));
        mismatch.push(FieldType::I64 as u8);
        mismatch.push(6); // field 3: num_rows
        mismatch.extend_from_slice(&[0x90, 0x03]);
        mismatch.push(FieldType::List as u8);
        mismatch.push(8); // field 4: 1-column row groups
        mismatch.extend_from_slice(&extract_field(&one_col_body, FIELD_FM_ROW_GROUPS));
        mismatch.push(0);
        let err = decode_lazy_footer_body(mismatch.into_boxed_slice(), MetadataOptions::default())
            .unwrap_err();
        assert!(err.to_string().contains("row group 0"), "{err}");

        // 3) Cumulative row count overflow across row groups is rejected eagerly.
        let mut overflow_rgs = footer.row_groups().to_vec();
        overflow_rgs[0].set_num_rows(i64::MAX);
        overflow_rgs[1].set_num_rows(1);
        let mut overflow_body = Vec::new();
        encode_footer_body(
            &mut overflow_body,
            footer.properties(),
            footer.schema(),
            &overflow_rgs,
            true,
        )
        .unwrap();
        let err =
            decode_lazy_footer_body(overflow_body.into_boxed_slice(), MetadataOptions::default())
                .unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err}");

        // 4) Corrupt detail field (unknown CompressionCodec) inside (rg=1, col=2)
        //    passes lazy open, leaves other chunks readable, and errors with (1, 2)
        //    on direct access and on materialize().
        let mut patched = body.clone();
        // Find the second occurrence of column name "c2" (row group 1, column 2).
        let needle = b"\x02c2\x15\x00";
        let positions: Vec<usize> = patched
            .windows(needle.len())
            .enumerate()
            .filter_map(|(i, w)| (w == needle).then_some(i))
            .collect();
        assert_eq!(positions.len(), 2, "expected c2 in both row groups");
        // Mutate codec byte (zigzag(0)=0x00 -> zigzag(63)=0x7e) in RG 1, col 2.
        patched[positions[1] + needle.len() - 1] = 0x7e;

        assert!(decode_footer_body(&patched, &MetadataOptions::default()).is_err());
        let lazy = decode_lazy_footer_body(patched.into_boxed_slice(), MetadataOptions::default())
            .unwrap();
        assert_eq!(lazy.decoded_chunk_count(), 0);
        // Healthy chunks succeed.
        assert!(lazy.decode_column(0, 2).is_ok());
        assert!(lazy.decode_column(1, 0).is_ok());
        // Corrupt chunk errors with row group + column context.
        let err = lazy.decode_column(1, 2).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("row group 1") && msg.contains("column 2"),
            "{msg}"
        );
        let mat_err = lazy.materialize().unwrap_err();
        let mat_msg = mat_err.to_string();
        assert!(
            mat_msg.contains("row group 1") && mat_msg.contains("column 2"),
            "{mat_msg}"
        );
    }
}
