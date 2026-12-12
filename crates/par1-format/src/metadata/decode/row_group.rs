//! Row groups and their column chunks.

use std::sync::Arc;

use super::{
    DecodeResult, ErrorKind, Fields, MetadataOptions, capacity, footer_error, from_code, invalid,
    read_i64_list, read_list, require,
};
use crate::errors::Result;
use crate::metadata::{
    ColumnChunkMetaData, ColumnIndex, LevelHistogram, PageEncodingStats, RowGroupMetaData,
    SortingColumn,
};
use crate::schema::{ColumnDescriptor, SchemaDescriptor};
use crate::statistics::{MinMaxEncoding, StatValue, Statistics, cut_to_width, fixed_width};
use crate::thrift::{Decoder, ElementType, FieldType, ThriftError};
use crate::types::{CompressionCodec, Encoding, EncodingMask, PageType, Type};

/// `ColumnChunk`: `file_offset` (2), `meta_data` (1 + 7 required fields of
/// 2 bytes + a stop byte, the `encodings` list header included) and a stop.
const MIN_COLUMN_CHUNK_LEN: usize = 2 + 1 + 7 * 2 + 1 + 1;
/// `RowGroup` without its chunks: the `columns` header and list header,
/// `total_byte_size`, `num_rows` and a stop.
const MIN_ROW_GROUP_LEN: usize = 2 + 2 + 2 + 1;
/// `SortingColumn`: an `i32`, two `bool`s and a stop.
const MIN_SORTING_COLUMN_LEN: usize = 2 + 1 + 1 + 1;
/// `PageEncodingStats`: three `i32`s and a stop.
const MIN_PAGE_ENCODING_STATS_LEN: usize = 3 * 2 + 1;

pub(super) fn read_row_groups(
    r: &mut Decoder<'_>,
    schema: &SchemaDescriptor,
    options: &MetadataOptions,
) -> Result<Vec<RowGroupMetaData>> {
    let len = r
        .list_header()
        .and_then(|h| h.expect(ElementType::Struct))
        .map_err(footer_error)?;
    let leaves = schema.columns();
    let min_len = leaves
        .len()
        .saturating_mul(MIN_COLUMN_CHUNK_LEN)
        .saturating_add(MIN_ROW_GROUP_LEN);
    let mut row_groups = Vec::with_capacity(capacity(len, r.remaining(), min_len));
    for i in 0..len {
        let row_group = read_row_group(r, leaves, options)
            .map_err(|e| e.into_parquet(format_args!("Parquet footer: row group {i}")))?;
        row_groups.push(row_group);
    }
    Ok(row_groups)
}

fn read_row_group(
    r: &mut Decoder<'_>,
    leaves: &[Arc<ColumnDescriptor>],
    options: &MetadataOptions,
) -> DecodeResult<RowGroupMetaData> {
    const REQUIRED: [&str; 3] = [
        "RowGroup.columns",
        "RowGroup.total_byte_size",
        "RowGroup.num_rows",
    ];
    let mut rg = RowGroupMetaData::default();
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::List) => {
                rg.columns = read_column_chunks(r, leaves, options)?;
                seen |= 1;
            }
            (2, FieldType::I64) => {
                rg.total_byte_size = r.i64()?;
                seen |= 2;
            }
            (3, FieldType::I64) => {
                rg.num_rows = r.i64()?;
                seen |= 4;
            }
            (4, FieldType::List) => {
                let sorting = read_list(
                    r,
                    ElementType::Struct,
                    MIN_SORTING_COLUMN_LEN,
                    read_sorting_column,
                );
                rg.sorting_columns = Some(sorting?);
            }
            (5, FieldType::I64) => rg.file_offset = Some(r.i64()?),
            (7, FieldType::I16) => rg.ordinal = Some(r.i16()?),
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(rg)
}

fn read_sorting_column(r: &mut Decoder<'_>) -> DecodeResult<SortingColumn> {
    const REQUIRED: [&str; 3] = [
        "SortingColumn.column_idx",
        "SortingColumn.descending",
        "SortingColumn.nulls_first",
    ];
    let mut c = SortingColumn {
        column_idx: 0,
        descending: false,
        nulls_first: false,
    };
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I32) => {
                c.column_idx = r.i32()?;
                seen |= 1;
            }
            (2, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                c.descending = f.bool()?;
                seen |= 2;
            }
            (3, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                c.nulls_first = f.bool()?;
                seen |= 4;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(c)
}

/// Reads the `columns` list of a row group: one chunk per leaf.
fn read_column_chunks(
    r: &mut Decoder<'_>,
    leaves: &[Arc<ColumnDescriptor>],
    options: &MetadataOptions,
) -> DecodeResult<Vec<ColumnChunkMetaData>> {
    let len = r.list_header()?.expect(ElementType::Struct)?;
    if len != leaves.len() {
        return Err(ErrorKind::ColumnCount {
            schema: leaves.len(),
            row_group: len,
        }
        .into());
    }
    let mut columns = Vec::with_capacity(capacity(len, r.remaining(), MIN_COLUMN_CHUNK_LEN));
    for (i, leaf) in leaves.iter().enumerate() {
        let chunk = read_column_chunk(r, leaf, options).map_err(|e| e.in_column(i))?;
        columns.push(chunk);
    }
    Ok(columns)
}

/// Decodes a `ColumnChunk` of the column `leaf`. A missing `file_offset`
/// (deprecated) reads as 0.
///
/// Each chunk decodes on its own from its bytes and leaf: a lazy reader can
/// record the byte range of each chunk (skipping it) and decode it later.
fn read_column_chunk(
    r: &mut Decoder<'_>,
    leaf: &ColumnDescriptor,
    options: &MetadataOptions,
) -> DecodeResult<ColumnChunkMetaData> {
    let mut c = ColumnChunkMetaData::default();
    let mut has_meta_data = false;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::Binary) => c.file_path = Some(r.string()?.to_owned()),
            (2, FieldType::I64) => c.file_offset = r.i64()?,
            (3, FieldType::Struct) => {
                read_column_meta_data(r, &mut c, leaf, options)?;
                has_meta_data = true;
            }
            (4, FieldType::I64) => c.offset_index_offset = Some(r.i64()?),
            (5, FieldType::I32) => c.offset_index_length = Some(r.i32()?),
            (6, FieldType::I64) => c.column_index_offset = Some(r.i64()?),
            (7, FieldType::I32) => c.column_index_length = Some(r.i32()?),
            (8 | 9, _) => {
                return Err(ErrorKind::Nyi("encrypted column chunks are not supported").into());
            }
            _ => r.skip(f.ty)?,
        }
    }
    if !has_meta_data {
        return Err(ThriftError::MissingField("ColumnChunk.meta_data").into());
    }
    Ok(c)
}

fn read_column_meta_data(
    r: &mut Decoder<'_>,
    c: &mut ColumnChunkMetaData,
    leaf: &ColumnDescriptor,
    options: &MetadataOptions,
) -> DecodeResult<()> {
    const REQUIRED: [&str; 7] = [
        "ColumnMetaData.type",
        "ColumnMetaData.encodings",
        "ColumnMetaData.codec",
        "ColumnMetaData.num_values",
        "ColumnMetaData.total_uncompressed_size",
        "ColumnMetaData.total_compressed_size",
        "ColumnMetaData.data_page_offset",
    ];
    let physical = leaf.physical_type();
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I32) => {
                if r.i32()? != i32::from(physical) {
                    return Err(invalid("column chunk type differs from the schema"));
                }
                seen |= 1;
            }
            (2, FieldType::List) => {
                c.encodings = read_encodings(r)?;
                seen |= 2;
            }
            (4, FieldType::I32) => {
                c.compression = compression(r.i32()?)?;
                seen |= 4;
            }
            (5, FieldType::I64) => {
                c.num_values = r.i64()?;
                seen |= 8;
            }
            (6, FieldType::I64) => {
                c.total_uncompressed_size = r.i64()?;
                seen |= 16;
            }
            (7, FieldType::I64) => {
                c.total_compressed_size = r.i64()?;
                seen |= 32;
            }
            (9, FieldType::I64) => {
                c.data_page_offset = r.i64()?;
                seen |= 64;
            }
            (10, FieldType::I64) => c.index_page_offset = Some(r.i64()?),
            (11, FieldType::I64) => c.dictionary_page_offset = Some(r.i64()?),
            (12, FieldType::Struct) if !options.skip_statistics => {
                c.statistics = Some(read_statistics(r, physical)?);
            }
            (13, FieldType::List) if !options.skip_encoding_stats => {
                c.encoding_stats = read_encoding_stats(r)?;
            }
            (14, FieldType::I64) => c.bloom_filter_offset = Some(r.i64()?),
            (15, FieldType::I32) => c.bloom_filter_length = Some(r.i32()?),
            (16, FieldType::Struct) if !options.skip_size_statistics => {
                read_size_statistics(r, c, leaf)?;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)
}

fn compression(code: i32) -> DecodeResult<CompressionCodec> {
    from_code(CompressionCodec::VARIANTS, code).ok_or_else(|| invalid("unknown compression codec"))
}

/// Reads `ColumnMetaData.encodings`; unknown codes are left out.
fn read_encodings(r: &mut Decoder<'_>) -> DecodeResult<EncodingMask> {
    let len = r.list_header()?.expect(ElementType::I32)?;
    let mut mask = EncodingMask::default();
    for _ in 0..len {
        if let Some(e) = from_code(Encoding::VARIANTS, r.i32()?) {
            mask.insert(e);
        }
    }
    Ok(mask)
}

/// Reads `ColumnMetaData.encoding_stats`; `None` if an entry has a page type
/// or encoding this crate does not know, rather than an incomplete list.
fn read_encoding_stats(r: &mut Decoder<'_>) -> DecodeResult<Option<Vec<PageEncodingStats>>> {
    const REQUIRED: [&str; 3] = [
        "PageEncodingStats.page_type",
        "PageEncodingStats.encoding",
        "PageEncodingStats.count",
    ];
    let mut all_known = true;
    let stats = read_list(r, ElementType::Struct, MIN_PAGE_ENCODING_STATS_LEN, |r| {
        let (mut page, mut encoding_code, mut count) = (0, 0, 0);
        let mut seen = 0;
        let mut fields = Fields::default();
        while let Some(f) = fields.next(r)? {
            match (f.id, f.ty) {
                (1, FieldType::I32) => {
                    page = r.i32()?;
                    seen |= 1;
                }
                (2, FieldType::I32) => {
                    encoding_code = r.i32()?;
                    seen |= 2;
                }
                (3, FieldType::I32) => {
                    count = r.i32()?;
                    seen |= 4;
                }
                _ => r.skip(f.ty)?,
            }
        }
        require(seen, &REQUIRED)?;
        let (page_type, encoding) = match (
            from_code(PageType::VARIANTS, page),
            from_code(Encoding::VARIANTS, encoding_code),
        ) {
            (Some(p), Some(e)) => (p, e),
            _ => {
                all_known = false;
                (PageType::DATA_PAGE, Encoding::PLAIN)
            }
        };
        Ok(PageEncodingStats {
            page_type,
            encoding,
            count,
        })
    })?;
    Ok(all_known.then_some(stats))
}

/// The number of levels from 0 to `max_level`.
#[inline]
fn levels(max_level: i16) -> usize {
    usize::try_from(max_level).map_or(0, |max| max + 1)
}

/// Reads `ColumnMetaData.size_statistics`; a level histogram whose length
/// is not that of the levels of `leaf` is dropped.
fn read_size_statistics(
    r: &mut Decoder<'_>,
    c: &mut ColumnChunkMetaData,
    leaf: &ColumnDescriptor,
) -> DecodeResult<()> {
    let histogram = |r: &mut Decoder<'_>, max_level: i16| -> DecodeResult<Option<LevelHistogram>> {
        let h = read_i64_list(r)?;
        Ok((h.len() == levels(max_level)).then(|| LevelHistogram::from(h)))
    };
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I64) => c.unencoded_byte_array_data_bytes = Some(r.i64()?),
            (2, FieldType::List) => {
                c.repetition_level_histogram = histogram(r, leaf.max_rep_level())?;
            }
            (3, FieldType::List) => {
                c.definition_level_histogram = histogram(r, leaf.max_def_level())?;
            }
            _ => r.skip(f.ty)?,
        }
    }
    Ok(())
}

/// Drops a level histogram list of `index` whose length is not that of the
/// levels of `leaf` times the pages.
pub(super) fn fit_histograms(index: &mut ColumnIndex, leaf: &ColumnDescriptor) {
    let pages = index.num_pages;
    for (histograms, max_level) in [
        (&mut index.repetition_level_histograms, leaf.max_rep_level()),
        (&mut index.definition_level_histograms, leaf.max_def_level()),
    ] {
        let len = pages.checked_mul(levels(max_level));
        if histograms.as_ref().is_some_and(|h| Some(h.len()) != len) {
            *histograms = None;
        }
    }
}

fn read_statistics(r: &mut Decoder<'_>, t: Type) -> DecodeResult<Statistics> {
    let (mut max_old, mut min_old, mut max_new, mut min_new) = (None, None, None, None);
    let (mut null_count, mut distinct_count, mut nan_count) = (None, None, None);
    let (mut max_exact, mut min_exact) = (None, None);
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::Binary) => max_old = Some(r.binary()?),
            (2, FieldType::Binary) => min_old = Some(r.binary()?),
            (3, FieldType::I64) => null_count = Some(r.i64()?),
            (4, FieldType::I64) => distinct_count = Some(r.i64()?),
            (5, FieldType::Binary) => max_new = Some(r.binary()?),
            (6, FieldType::Binary) => min_new = Some(r.binary()?),
            (7, FieldType::BooleanTrue | FieldType::BooleanFalse) => max_exact = Some(f.bool()?),
            (8, FieldType::BooleanTrue | FieldType::BooleanFalse) => min_exact = Some(f.bool()?),
            (9, FieldType::I64) => nan_count = Some(r.i64()?),
            _ => r.skip(f.ty)?,
        }
    }

    let (encoding, min, max) = if min_new.is_none() && max_new.is_none() {
        (MinMaxEncoding::DeprecatedOnly, min_old, max_old)
    } else if min_old.is_some() || max_old.is_some() {
        (MinMaxEncoding::CurrentAndDeprecated, min_new, max_new)
    } else {
        (MinMaxEncoding::Current, min_new, max_new)
    };
    let min_value = min.map(|v| cut_to_width(v, t).map(StatValue::new));
    let max_value = max.map(|v| cut_to_width(v, t).map(StatValue::new));
    let (min, max) = match (min_value, max_value) {
        (Some(None), _) | (_, Some(None)) => (None, None),
        (min, max) => (min.flatten(), max.flatten()),
    };
    let count = |v: Option<i64>| u64::try_from(v?).ok();

    // Without explicit exactness flags, numeric values are treated as exact
    // and byte arrays as bounds (which may be truncated); the flags
    // themselves are kept as read, absent ones included.
    let assumed_exact = fixed_width(t).is_some();
    Ok(Statistics::new(min, max)
        .with_distinct_count(count(distinct_count))
        .with_null_count(count(null_count))
        .with_min_max_encoding(encoding)
        .with_nan_count(count(nan_count))
        .with_min_is_exact(min_exact.unwrap_or(assumed_exact))
        .with_raw_min_is_exact(min_exact)
        .with_max_is_exact(max_exact.unwrap_or(assumed_exact))
        .with_raw_max_is_exact(max_exact))
}
