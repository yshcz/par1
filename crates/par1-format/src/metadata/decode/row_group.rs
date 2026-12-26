//! Row groups and their column chunks, decoded straight into the
//! structure-of-arrays pools of [`RowGroupMetadata`].

use std::sync::Arc;

use super::{
    DecodeResult, ErrorKind, Fields, MetadataOptions, capacity, footer_error, invalid, read_list,
    require,
};
use crate::errors::Result;
use crate::geospatial::{BoundingBox, GeospatialStatistics};
use crate::metadata::fields::*;
use crate::metadata::row_group::{
    ColumnChunkCore, FLAG_BLOOM_LENGTH, FLAG_BLOOM_OFFSET, FLAG_COLUMN_INDEX_LENGTH,
    FLAG_COLUMN_INDEX_OFFSET, FLAG_DICT_PAGE_OFFSET, FLAG_INDEX_PAGE_OFFSET,
    FLAG_OFFSET_INDEX_LENGTH, FLAG_OFFSET_INDEX_OFFSET, RowGroupPools,
};
use crate::metadata::{
    ColumnChunkMetadata, ColumnChunkRef, ColumnIndex, PageEncodingStats, RowGroupMetadata,
    SortingColumn,
};
use crate::schema::{ColumnDescriptor, SchemaDescriptor};
use crate::statistics::{MinMaxEncoding, StatValue, Statistics, fixed_width};
use crate::thrift::{Decoder, ElementType, FieldType, ThriftError};
use crate::types::{CompressionCodec, Encoding, EncodingMask, PageType, PhysicalType};

/// Wire mask and expected bytes for a 7-byte `PageEncodingStats` struct
/// (`0x15 <u7> 0x15 <u7> 0x15 <u7> 0x00`) inside an 8-byte little-endian load.
const PES_COMPACT_MASK: u64 = 0x00ff_80ff_80ff_80ff;
const PES_COMPACT_TAG: u64 = 0x0000_0015_0015_0015;

/// Per-leaf fields needed while decoding column chunks, packed contiguously
/// across row groups to avoid repeated `Arc` pointer chasing on wide schemas.
#[derive(Clone, Copy)]
struct ChunkLeafFormat {
    physical: PhysicalType,
    max_rep: i16,
    max_def: i16,
}

impl ChunkLeafFormat {
    #[inline]
    fn from_descriptor(leaf: &ColumnDescriptor) -> Self {
        Self {
            physical: leaf.physical_type(),
            max_rep: leaf.max_rep_level(),
            max_def: leaf.max_def_level(),
        }
    }
}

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
) -> Result<Vec<RowGroupMetadata>> {
    let len = r
        .list_header()
        .and_then(|h| h.expect(ElementType::Struct))
        .map_err(footer_error)?;

    let leaves = schema.columns();

    let min_len = leaves
        .len()
        .saturating_mul(MIN_COLUMN_CHUNK_LEN)
        .saturating_add(MIN_ROW_GROUP_LEN);

    let cap = capacity(len, r.remaining(), min_len);

    let leaf_formats = (cap > 1 && !leaves.is_empty()).then(|| {
        leaves
            .iter()
            .map(|leaf| ChunkLeafFormat::from_descriptor(leaf))
            .collect::<Vec<_>>()
    });

    let mut row_groups = Vec::with_capacity(cap);

    for i in 0..len {
        let row_group = read_row_group(r, leaves, leaf_formats.as_deref(), options)
            .map_err(|e| e.into_parquet(format_args!("Parquet footer: row group {i}")))?;
        row_groups.push(row_group);
    }

    Ok(row_groups)
}

fn read_row_group(
    r: &mut Decoder<'_>,
    leaves: &[Arc<ColumnDescriptor>],
    leaf_formats: Option<&[ChunkLeafFormat]>,
    options: &MetadataOptions,
) -> DecodeResult<RowGroupMetadata> {
    const REQUIRED: [&str; 3] = [
        "RowGroup.columns",
        "RowGroup.total_byte_size",
        "RowGroup.num_rows",
    ];
    let mut rg = RowGroupMetadata::default();
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_RG_COLUMNS, FieldType::List) => {
                read_column_chunks(r, &mut rg, leaves, leaf_formats, options)?;
                seen |= 1;
            }
            (FIELD_RG_TOTAL_BYTE_SIZE, FieldType::I64) => {
                rg.set_total_byte_size(r.i64()?);
                seen |= 2;
            }
            (FIELD_RG_NUM_ROWS, FieldType::I64) => {
                rg.set_num_rows(r.i64()?);
                seen |= 4;
            }
            (FIELD_RG_SORTING_COLUMNS, FieldType::List) => {
                let sorting = read_list(
                    r,
                    ElementType::Struct,
                    MIN_SORTING_COLUMN_LEN,
                    read_sorting_column,
                );
                rg.set_sorting_columns(Some(sorting?));
            }
            (FIELD_RG_FILE_OFFSET, FieldType::I64) => rg.set_file_offset(Some(r.i64()?)),
            (FIELD_RG_TOTAL_COMPRESSED_SIZE, FieldType::I64) => {
                rg.set_total_compressed_size(Some(r.i64()?));
            }
            (FIELD_RG_ORDINAL, FieldType::I16) => rg.set_ordinal(Some(r.i16()?)),
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(rg)
}

pub(super) fn read_sorting_column(r: &mut Decoder<'_>) -> DecodeResult<SortingColumn> {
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
            (FIELD_SC_COLUMN_IDX, FieldType::I32) => {
                c.column_idx = r.i32()?;
                seen |= 1;
            }
            (FIELD_SC_DESCENDING, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                c.descending = f.bool()?;
                seen |= 2;
            }
            (FIELD_SC_NULLS_FIRST, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                c.nulls_first = f.bool()?;
                seen |= 4;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(c)
}

/// Reads the `columns` list of a row group straight into `rg`'s SoA storage:
/// one chunk per leaf.
fn read_column_chunks(
    r: &mut Decoder<'_>,
    rg: &mut RowGroupMetadata,
    leaves: &[Arc<ColumnDescriptor>],
    leaf_formats: Option<&[ChunkLeafFormat]>,
    options: &MetadataOptions,
) -> DecodeResult<()> {
    let mut dec = r.clone();
    let len = dec.list_header()?.expect(ElementType::Struct)?;
    if len != leaves.len() {
        *r = dec;
        return Err(ErrorKind::ColumnCount {
            schema: leaves.len(),
            row_group: len,
        }
        .into());
    }
    let cap = capacity(len, dec.remaining(), MIN_COLUMN_CHUNK_LEN);
    let (columns, pools) = rg.decode_parts_mut();
    if cap == len {
        // `ColumnChunkCore::default()` is all zeros, so `vec![default; len]`
        // uses `alloc_zeroed` and removes per-column capacity checks and
        // default-struct copies in the hot loop.
        *columns = vec![ColumnChunkCore::default(); len];
        for (i, core) in columns.iter_mut().enumerate() {
            let leaf_format = match leaf_formats {
                Some(formats) => formats[i],
                None => ChunkLeafFormat::from_descriptor(&leaves[i]),
            };
            if let Err(e) = read_column_chunk(&mut dec, core, pools, i, len, leaf_format, options) {
                *r = dec;
                return Err(e.in_column(i));
            }
        }
    } else {
        // Malformed/truncated footer: bound pre-allocation by remaining bytes.
        *columns = Vec::with_capacity(cap);
        for i in 0..len {
            let leaf_format = match leaf_formats {
                Some(formats) => formats[i],
                None => ChunkLeafFormat::from_descriptor(&leaves[i]),
            };
            columns.push(ColumnChunkCore::default());
            let core = columns.last_mut().expect("just pushed");
            if let Err(e) = read_column_chunk(&mut dec, core, pools, i, cap, leaf_format, options) {
                *r = dec;
                return Err(e.in_column(i));
            }
        }
    }
    *r = dec;
    Ok(())
}

/// Decodes one `ColumnChunk` struct from `bytes` for `leaf` under `options`,
/// reusing the same fast/slow paths as eager footer decoding.
pub(super) fn decode_single_column_chunk(
    bytes: &[u8],
    leaf: &ColumnDescriptor,
    options: &MetadataOptions,
) -> DecodeResult<ColumnChunkMetadata> {
    let mut dec = Decoder::new(bytes);
    let mut core = ColumnChunkCore::default();
    let mut pools = RowGroupPools::default();
    read_column_chunk(
        &mut dec,
        &mut core,
        &mut pools,
        0,
        1,
        ChunkLeafFormat::from_descriptor(leaf),
        options,
    )?;
    Ok(ColumnChunkRef::from_parts(&core, &pools, 0).to_owned())
}

/// Decodes `leaves.len()` contiguous `ColumnChunk` structs from `bytes` into
/// `rg`, reusing the SoA storage layout of [`RowGroupMetadata`].
pub(super) fn decode_column_chunks_slice(
    bytes: &[u8],
    rg: &mut RowGroupMetadata,
    leaves: &[Arc<ColumnDescriptor>],
    options: &MetadataOptions,
) -> DecodeResult<()> {
    let mut dec = Decoder::new(bytes);
    let len = leaves.len();
    let (columns, pools) = rg.decode_parts_mut();
    *columns = vec![ColumnChunkCore::default(); len];
    for (i, core) in columns.iter_mut().enumerate() {
        let leaf_format = ChunkLeafFormat::from_descriptor(&leaves[i]);
        if let Err(e) = read_column_chunk(&mut dec, core, pools, i, len, leaf_format, options) {
            return Err(e.in_column(i));
        }
    }
    Ok(())
}

/// Decodes a `ColumnChunk` of column `index` (`leaf_format`) directly into
/// `core` and `pools`. A missing `file_offset` (deprecated) reads as 0.
///
/// The fast path reads canonical ascending short-delta fields in straight-line
/// order (so required fields are guaranteed present and duplicates cannot
/// occur). Any unexpected header, out-of-order field, unknown field, or decode
/// error rewinds both the decoder and pools and runs the general [`Fields`]
/// decoder for exact handling.
#[inline]
fn read_column_chunk(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    leaf_format: ChunkLeafFormat,
    options: &MetadataOptions,
) -> DecodeResult<()> {
    let saved = r.clone();
    let cp = pools.checkpoint();
    if read_column_chunk_fast(r, core, pools, index, total_cols, leaf_format, options).is_some() {
        return Ok(());
    }
    *core = ColumnChunkCore::default();
    pools.rollback(index, cp);
    *r = saved;
    read_column_chunk_slow(r, core, pools, index, total_cols, leaf_format, options)
}

#[inline(always)]
fn read_column_chunk_fast(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    leaf_format: ChunkLeafFormat,
    options: &MetadataOptions,
) -> Option<()> {
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    if b == tag(FIELD_CC_FILE_OFFSET, 0, FieldType::I64) {
        core.file_offset = r.i64_opt()?;
        last = FIELD_CC_FILE_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b != short_tag(FIELD_CC_META_DATA, last, FieldType::Struct) {
        return None;
    }
    read_column_meta_data_fast(r, core, pools, index, total_cols, leaf_format, options)?;
    b = r.byte_opt()?;
    if b == 0 {
        return Some(());
    }
    last = FIELD_CC_META_DATA as u8;
    if b == short_tag(FIELD_CC_OFFSET_INDEX_OFFSET, last, FieldType::I64) {
        core.offset_index_offset = r.i64_opt()?;
        core.flags |= FLAG_OFFSET_INDEX_OFFSET;
        last = FIELD_CC_OFFSET_INDEX_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CC_OFFSET_INDEX_LENGTH, last, FieldType::I32) {
        core.offset_index_length = r.i32_opt()?;
        core.flags |= FLAG_OFFSET_INDEX_LENGTH;
        last = FIELD_CC_OFFSET_INDEX_LENGTH as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CC_COLUMN_INDEX_OFFSET, last, FieldType::I64) {
        core.column_index_offset = r.i64_opt()?;
        core.flags |= FLAG_COLUMN_INDEX_OFFSET;
        last = FIELD_CC_COLUMN_INDEX_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CC_COLUMN_INDEX_LENGTH, last, FieldType::I32) {
        core.column_index_length = r.i32_opt()?;
        core.flags |= FLAG_COLUMN_INDEX_LENGTH;
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

#[cold]
#[inline(never)]
fn read_column_chunk_slow(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    leaf_format: ChunkLeafFormat,
    options: &MetadataOptions,
) -> DecodeResult<()> {
    let mut has_meta_data = false;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_CC_FILE_PATH, FieldType::Binary) => {
                pools.set_file_path(core, index, Some(r.string()?.to_owned()));
            }
            (FIELD_CC_FILE_OFFSET, FieldType::I64) => core.file_offset = r.i64()?,
            (FIELD_CC_META_DATA, FieldType::Struct) => {
                read_column_meta_data(r, core, pools, index, total_cols, leaf_format, options)?;
                has_meta_data = true;
            }
            (FIELD_CC_OFFSET_INDEX_OFFSET, FieldType::I64) => {
                core.offset_index_offset = r.i64()?;
                core.flags |= FLAG_OFFSET_INDEX_OFFSET;
            }
            (FIELD_CC_OFFSET_INDEX_LENGTH, FieldType::I32) => {
                core.offset_index_length = r.i32()?;
                core.flags |= FLAG_OFFSET_INDEX_LENGTH;
            }
            (FIELD_CC_COLUMN_INDEX_OFFSET, FieldType::I64) => {
                core.column_index_offset = r.i64()?;
                core.flags |= FLAG_COLUMN_INDEX_OFFSET;
            }
            (FIELD_CC_COLUMN_INDEX_LENGTH, FieldType::I32) => {
                core.column_index_length = r.i32()?;
                core.flags |= FLAG_COLUMN_INDEX_LENGTH;
            }
            (8 | 9, _) => {
                return Err(ErrorKind::Nyi("encrypted column chunks are not supported").into());
            }
            _ => r.skip(f.ty)?,
        }
    }
    if !has_meta_data {
        return Err(ThriftError::MissingField("ColumnChunk.meta_data").into());
    }
    Ok(())
}

const COL_META_REQUIRED: [&str; 7] = [
    "ColumnMetaData.type",
    "ColumnMetaData.encodings",
    "ColumnMetaData.codec",
    "ColumnMetaData.num_values",
    "ColumnMetaData.total_uncompressed_size",
    "ColumnMetaData.total_compressed_size",
    "ColumnMetaData.data_page_offset",
];

#[inline(always)]
fn read_column_meta_data_fast(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    leaf_format: ChunkLeafFormat,
    options: &MetadataOptions,
) -> Option<()> {
    if r.byte_opt()? != tag(FIELD_CM_TYPE, 0, FieldType::I32)
        || r.i32_opt()? != i32::from(leaf_format.physical)
    {
        return None;
    }
    if r.byte_opt()? != tag(FIELD_CM_ENCODINGS, FIELD_CM_TYPE, FieldType::List) {
        return None;
    }
    core.encodings = read_encodings_fast(r)?;
    let mut b = r.byte_opt()?;
    if b == tag(FIELD_CM_PATH_IN_SCHEMA, FIELD_CM_ENCODINGS, FieldType::List) {
        r.skip_binary_list().ok()?;
        if r.byte_opt()? != tag(FIELD_CM_CODEC, FIELD_CM_PATH_IN_SCHEMA, FieldType::I32) {
            return None;
        }
    } else if b != tag(FIELD_CM_CODEC, FIELD_CM_ENCODINGS, FieldType::I32) {
        return None;
    }
    core.compression = CompressionCodec::from_code(r.i32_opt()?)?;
    if r.byte_opt()? != tag(FIELD_CM_NUM_VALUES, FIELD_CM_CODEC, FieldType::I64) {
        return None;
    }
    core.num_values = r.i64_opt()?;
    if r.byte_opt()? != tag(FIELD_CM_UNCOMPRESSED, FIELD_CM_NUM_VALUES, FieldType::I64) {
        return None;
    }
    core.total_uncompressed_size = r.i64_opt()?;
    if r.byte_opt()? != tag(FIELD_CM_COMPRESSED, FIELD_CM_UNCOMPRESSED, FieldType::I64) {
        return None;
    }
    core.total_compressed_size = r.i64_opt()?;
    // Field 8 (`key_value_metadata`) absent on the canonical fast path.
    if r.byte_opt()? != tag(FIELD_CM_DATA_OFFSET, FIELD_CM_COMPRESSED, FieldType::I64) {
        return None;
    }
    core.data_page_offset = r.i64_opt()?;

    b = r.byte_opt()?;
    if b == 0 {
        return Some(());
    }
    let mut last = FIELD_CM_DATA_OFFSET as u8;
    if b == short_tag(FIELD_CM_INDEX_OFFSET, last, FieldType::I64) {
        core.index_page_offset = r.i64_opt()?;
        core.flags |= FLAG_INDEX_PAGE_OFFSET;
        last = FIELD_CM_INDEX_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CM_DICT_OFFSET, last, FieldType::I64) {
        core.dictionary_page_offset = r.i64_opt()?;
        core.flags |= FLAG_DICT_PAGE_OFFSET;
        last = FIELD_CM_DICT_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CM_STATISTICS, last, FieldType::Struct) {
        if options.skip_statistics {
            skip_statistics_fast(r)?;
        } else {
            read_statistics_fast_into(r, pools, index, total_cols, leaf_format.physical)?;
        }
        last = FIELD_CM_STATISTICS as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CM_ENCODING_STATS, last, FieldType::List) {
        if options.skip_encoding_stats {
            skip_encoding_stats_fast(r)?;
        } else {
            read_encoding_stats_into(r, core, pools, total_cols).ok()?;
        }
        last = FIELD_CM_ENCODING_STATS as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CM_BLOOM_FILTER_OFFSET, last, FieldType::I64) {
        core.bloom_filter_offset = r.i64_opt()?;
        core.flags |= FLAG_BLOOM_OFFSET;
        last = FIELD_CM_BLOOM_FILTER_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CM_BLOOM_FILTER_LENGTH, last, FieldType::I32) {
        core.bloom_filter_length = r.i32_opt()?;
        core.flags |= FLAG_BLOOM_LENGTH;
        last = FIELD_CM_BLOOM_FILTER_LENGTH as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CM_SIZE_STATISTICS, last, FieldType::Struct) {
        if options.skip_size_statistics {
            skip_size_statistics_fast(r)?;
        } else {
            read_size_statistics_fast_into(r, core, pools, index, total_cols, leaf_format)?;
        }
        last = FIELD_CM_SIZE_STATISTICS as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CM_GEOSPATIAL_STATISTICS, last, FieldType::Struct) {
        if options.skip_geospatial_statistics {
            skip_geospatial_statistics_fast(r)?;
        } else {
            read_geospatial_statistics_fast_into(r, core, pools, index)?;
        }
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

#[cold]
#[inline(never)]
fn read_column_meta_data(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    leaf_format: ChunkLeafFormat,
    options: &MetadataOptions,
) -> DecodeResult<()> {
    let physical = leaf_format.physical;
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_CM_TYPE, FieldType::I32) => {
                if r.i32()? != i32::from(physical) {
                    return Err(invalid("column chunk type differs from the schema"));
                }
                seen |= 1;
            }
            (FIELD_CM_ENCODINGS, FieldType::List) => {
                core.encodings = read_encodings(r)?;
                seen |= 2;
            }
            (FIELD_CM_CODEC, FieldType::I32) => {
                core.compression = compression(r.i32()?)?;
                seen |= 4;
            }
            (FIELD_CM_NUM_VALUES, FieldType::I64) => {
                core.num_values = r.i64()?;
                seen |= 8;
            }
            (FIELD_CM_UNCOMPRESSED, FieldType::I64) => {
                core.total_uncompressed_size = r.i64()?;
                seen |= 16;
            }
            (FIELD_CM_COMPRESSED, FieldType::I64) => {
                core.total_compressed_size = r.i64()?;
                seen |= 32;
            }
            (FIELD_CM_DATA_OFFSET, FieldType::I64) => {
                core.data_page_offset = r.i64()?;
                seen |= 64;
            }
            (FIELD_CM_INDEX_OFFSET, FieldType::I64) => {
                core.index_page_offset = r.i64()?;
                core.flags |= FLAG_INDEX_PAGE_OFFSET;
            }
            (FIELD_CM_DICT_OFFSET, FieldType::I64) => {
                core.dictionary_page_offset = r.i64()?;
                core.flags |= FLAG_DICT_PAGE_OFFSET;
            }
            (FIELD_CM_STATISTICS, FieldType::Struct) if !options.skip_statistics => {
                let stats = read_statistics(r, physical)?;
                pools.set_statistics(index, total_cols, Some(stats));
            }
            (FIELD_CM_ENCODING_STATS, FieldType::List) if !options.skip_encoding_stats => {
                read_encoding_stats_into(r, core, pools, total_cols)?;
            }
            (FIELD_CM_BLOOM_FILTER_OFFSET, FieldType::I64) => {
                core.bloom_filter_offset = r.i64()?;
                core.flags |= FLAG_BLOOM_OFFSET;
            }
            (FIELD_CM_BLOOM_FILTER_LENGTH, FieldType::I32) => {
                core.bloom_filter_length = r.i32()?;
                core.flags |= FLAG_BLOOM_LENGTH;
            }
            (FIELD_CM_SIZE_STATISTICS, FieldType::Struct) if !options.skip_size_statistics => {
                read_size_statistics_into(r, core, pools, index, total_cols, leaf_format)?;
            }
            (FIELD_CM_GEOSPATIAL_STATISTICS, FieldType::Struct)
                if !options.skip_geospatial_statistics =>
            {
                let geo = read_geospatial_statistics(r)?;
                pools.set_geospatial_statistics(core, index, Some(geo));
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &COL_META_REQUIRED)
}

#[inline]
fn compression(code: i32) -> DecodeResult<CompressionCodec> {
    CompressionCodec::from_code(code).ok_or_else(|| invalid("unknown compression codec"))
}

/// Fast path for a short `list<i32>` of single-byte encoding codes.
#[inline(always)]
fn read_encodings_fast(r: &mut Decoder<'_>) -> Option<EncodingMask> {
    let b = r.byte_opt()?;
    if b == 0x00 || b == 0x05 {
        return Some(EncodingMask::default());
    }
    let short = b >> 4;
    if b & 0x0f != 5 || short == 15 {
        return None;
    }
    let len = usize::from(short);
    let bytes = r.as_slice().get(..len)?;
    let mut mask = EncodingMask::default();
    for &v in bytes {
        if v >= 0x80 {
            return None;
        }
        if let Some(e) = Encoding::from_code(Decoder::zigzag(u64::from(v)) as i32) {
            mask.insert(e);
        }
    }
    let _ = r.take(len);
    Some(mask)
}

/// Reads `ColumnMetaData.encodings`; unknown codes are left out.
#[inline]
fn read_encodings(r: &mut Decoder<'_>) -> DecodeResult<EncodingMask> {
    let len = r.list_header()?.expect(ElementType::I32)?;
    let mut mask = EncodingMask::default();
    for _ in 0..len {
        if let Some(e) = Encoding::from_code(r.i32()?) {
            mask.insert(e);
        }
    }
    Ok(mask)
}

/// Skips canonical ascending `Statistics` fields `1..=9` and the stop byte,
/// returning `None` on any non-canonical header, EOF, or overflow without
/// rewinding `r`.
#[inline(always)]
pub(super) fn skip_statistics_canonical(r: &mut Decoder<'_>) -> Option<()> {
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    if b == tag(FIELD_STAT_MAX, 0, FieldType::Binary) {
        r.binary_opt()?;
        last = FIELD_STAT_MAX as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_MIN, last, FieldType::Binary) {
        r.binary_opt()?;
        last = FIELD_STAT_MIN as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_NULL_COUNT, last, FieldType::I64) {
        r.skip_varint_opt()?;
        last = FIELD_STAT_NULL_COUNT as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_DISTINCT_COUNT, last, FieldType::I64) {
        r.skip_varint_opt()?;
        last = FIELD_STAT_DISTINCT_COUNT as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_MAX_VALUE, last, FieldType::Binary) {
        r.binary_opt()?;
        last = FIELD_STAT_MAX_VALUE as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_MIN_VALUE, last, FieldType::Binary) {
        r.binary_opt()?;
        last = FIELD_STAT_MIN_VALUE as u8;
        b = r.byte_opt()?;
    }
    if b >> 4 == FIELD_STAT_IS_MAX_VALUE_EXACT as u8 - last && matches!(b & 0x0f, 1 | 2) {
        last = FIELD_STAT_IS_MAX_VALUE_EXACT as u8;
        b = r.byte_opt()?;
    }
    if b >> 4 == FIELD_STAT_IS_MIN_VALUE_EXACT as u8 - last && matches!(b & 0x0f, 1 | 2) {
        last = FIELD_STAT_IS_MIN_VALUE_EXACT as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_NAN_COUNT, last, FieldType::I64) {
        r.skip_varint_opt()?;
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

/// Straight-line skip for canonical ascending Thrift `Statistics` fields 1..=9,
/// falling back to generic `skip_struct_top` for non-canonical layouts.
#[inline(always)]
fn skip_statistics_fast(r: &mut Decoder<'_>) -> Option<()> {
    let saved = r.clone();
    if skip_statistics_canonical(r).is_some() {
        return Some(());
    }
    *r = saved;
    r.skip_struct_top().ok()
}

/// Skips a canonical `list<PageEncodingStats>` (`fields 1..=3: i32, stop`),
/// returning `None` on any non-canonical layout, EOF, or overflow without
/// rewinding `r`.
#[inline(always)]
pub(super) fn skip_encoding_stats_canonical(r: &mut Decoder<'_>) -> Option<()> {
    let b = r.byte_opt()?;
    if b == 0x00 || b == 0x0c {
        return Some(());
    }
    if b & 0x0f != 12 {
        return None;
    }
    let short = b >> 4;
    let len = if short != 15 {
        usize::from(short)
    } else {
        let len = r.varint_opt()?;
        if len > r.remaining() as u64 {
            return None;
        }
        len as usize
    };
    for _ in 0..len {
        // Common 7-byte form: `0x15 <u7> 0x15 <u7> 0x15 <u7> 0x00`.
        if let Some(&chunk) = r.as_slice().first_chunk::<8>()
            && u64::from_le_bytes(chunk) & PES_COMPACT_MASK == PES_COMPACT_TAG
        {
            let _ = r.take(7);
            continue;
        }
        if r.byte_opt()? != tag(FIELD_PES_PAGE_TYPE, 0, FieldType::I32) {
            return None;
        }
        r.skip_varint_opt()?;
        if r.byte_opt()? != tag(FIELD_PES_ENCODING, FIELD_PES_PAGE_TYPE, FieldType::I32) {
            return None;
        }
        r.skip_varint_opt()?;
        if r.byte_opt()? != tag(FIELD_PES_COUNT, FIELD_PES_ENCODING, FieldType::I32) {
            return None;
        }
        r.skip_varint_opt()?;
        if r.byte_opt()? != 0x00 {
            return None;
        }
    }
    Some(())
}

#[inline(always)]
fn skip_encoding_stats_fast(r: &mut Decoder<'_>) -> Option<()> {
    let b = r.byte_opt()?;
    if b == 0x00 || b == 0x0c {
        return Some(());
    }
    let short = b >> 4;
    if b & 0x0f == 12 && short != 15 {
        for _ in 0..usize::from(short) {
            if let Some(&chunk) = r.as_slice().first_chunk::<8>()
                && u64::from_le_bytes(chunk) & PES_COMPACT_MASK == PES_COMPACT_TAG
            {
                let _ = r.take(7);
            } else {
                r.skip_struct_top().ok()?;
            }
        }
        return Some(());
    }
    r.skip_list_after_header(b).ok()
}

/// Skips canonical ascending `SizeStatistics` fields `1..=3` and the stop byte,
/// returning `None` on any non-canonical layout, EOF, or overflow without
/// rewinding `r`.
#[inline(always)]
pub(super) fn skip_size_statistics_canonical(r: &mut Decoder<'_>) -> Option<()> {
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    if b == tag(FIELD_SS_UNENCODED_BYTES, 0, FieldType::I64) {
        r.skip_varint_opt()?;
        last = FIELD_SS_UNENCODED_BYTES as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_SS_REP_HISTOGRAM, last, FieldType::List) {
        r.skip_varint_list_canonical(6)?;
        last = FIELD_SS_REP_HISTOGRAM as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_SS_DEF_HISTOGRAM, last, FieldType::List) {
        r.skip_varint_list_canonical(6)?;
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

#[inline(always)]
fn skip_size_statistics_fast(r: &mut Decoder<'_>) -> Option<()> {
    let saved = r.clone();
    if skip_size_statistics_canonical(r).is_some() {
        return Some(());
    }
    *r = saved;
    r.skip_struct_top().ok()
}

/// Skips canonical ascending `BoundingBox` fields `1..=8` (`double`) and the
/// stop byte, returning `None` on any non-canonical layout or EOF without
/// rewinding `r`.
#[inline(always)]
fn skip_bounding_box_canonical(r: &mut Decoder<'_>) -> Option<()> {
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    for field in FIELD_BBOX_XMIN..=FIELD_BBOX_MMAX {
        if b == short_tag(field, last, FieldType::Double) {
            r.skip_bytes_opt(8)?;
            last = field as u8;
            b = r.byte_opt()?;
        }
    }
    (b == 0).then_some(())
}

/// Skips canonical ascending `GeospatialStatistics` fields `1..=2` and the
/// stop byte, returning `None` on any non-canonical layout, EOF, or overflow
/// without rewinding `r`.
#[inline(always)]
pub(super) fn skip_geospatial_statistics_canonical(r: &mut Decoder<'_>) -> Option<()> {
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    if b == tag(FIELD_GS_BBOX, 0, FieldType::Struct) {
        skip_bounding_box_canonical(r)?;
        last = FIELD_GS_BBOX as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_GS_GEOSPATIAL_TYPES, last, FieldType::List) {
        r.skip_varint_list_canonical(5)?;
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

#[inline(always)]
fn skip_geospatial_statistics_fast(r: &mut Decoder<'_>) -> Option<()> {
    let saved = r.clone();
    if skip_geospatial_statistics_canonical(r).is_some() {
        return Some(());
    }
    *r = saved;
    r.skip_struct_top().ok()
}

#[inline(always)]
fn read_bounding_box_fast(r: &mut Decoder<'_>) -> Option<BoundingBox> {
    if r.byte_opt()? != tag(FIELD_BBOX_XMIN, 0, FieldType::Double) {
        return None;
    }
    let xmin = r.double_opt()?;
    if r.byte_opt()? != tag(FIELD_BBOX_XMAX, FIELD_BBOX_XMIN, FieldType::Double) {
        return None;
    }
    let xmax = r.double_opt()?;
    if r.byte_opt()? != tag(FIELD_BBOX_YMIN, FIELD_BBOX_XMAX, FieldType::Double) {
        return None;
    }
    let ymin = r.double_opt()?;
    if r.byte_opt()? != tag(FIELD_BBOX_YMAX, FIELD_BBOX_YMIN, FieldType::Double) {
        return None;
    }
    let ymax = r.double_opt()?;

    let mut bbox = BoundingBox::new(xmin, xmax, ymin, ymax);
    let mut b = r.byte_opt()?;
    if b == 0 {
        return Some(bbox);
    }
    let mut last = FIELD_BBOX_YMAX as u8;
    if b == short_tag(FIELD_BBOX_ZMIN, last, FieldType::Double) {
        let zmin = r.double_opt()?;
        last = FIELD_BBOX_ZMIN as u8;
        b = r.byte_opt()?;
        if b == short_tag(FIELD_BBOX_ZMAX, last, FieldType::Double) {
            let zmax = r.double_opt()?;
            bbox = bbox.with_z_range(zmin, zmax);
            last = FIELD_BBOX_ZMAX as u8;
            b = r.byte_opt()?;
        }
    } else if b == short_tag(FIELD_BBOX_ZMAX, last, FieldType::Double) {
        r.skip_bytes_opt(8)?;
        last = FIELD_BBOX_ZMAX as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_BBOX_MMIN, last, FieldType::Double) {
        let mmin = r.double_opt()?;
        last = FIELD_BBOX_MMIN as u8;
        b = r.byte_opt()?;
        if b == short_tag(FIELD_BBOX_MMAX, last, FieldType::Double) {
            let mmax = r.double_opt()?;
            bbox = bbox.with_m_range(mmin, mmax);
            b = r.byte_opt()?;
        }
    } else if b == short_tag(FIELD_BBOX_MMAX, last, FieldType::Double) {
        r.skip_bytes_opt(8)?;
        b = r.byte_opt()?;
    }
    (b == 0).then_some(bbox)
}

#[cold]
#[inline(never)]
fn read_bounding_box(r: &mut Decoder<'_>) -> DecodeResult<BoundingBox> {
    const REQUIRED: [&str; 4] = [
        "BoundingBox.xmin",
        "BoundingBox.xmax",
        "BoundingBox.ymin",
        "BoundingBox.ymax",
    ];
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (0.0, 0.0, 0.0, 0.0);
    let (mut zmin, mut zmax, mut mmin, mut mmax) = (None, None, None, None);
    let mut seen = 0u8;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_BBOX_XMIN, FieldType::Double) => {
                xmin = r.double()?;
                seen |= 1;
            }
            (FIELD_BBOX_XMAX, FieldType::Double) => {
                xmax = r.double()?;
                seen |= 2;
            }
            (FIELD_BBOX_YMIN, FieldType::Double) => {
                ymin = r.double()?;
                seen |= 4;
            }
            (FIELD_BBOX_YMAX, FieldType::Double) => {
                ymax = r.double()?;
                seen |= 8;
            }
            (FIELD_BBOX_ZMIN, FieldType::Double) => zmin = Some(r.double()?),
            (FIELD_BBOX_ZMAX, FieldType::Double) => zmax = Some(r.double()?),
            (FIELD_BBOX_MMIN, FieldType::Double) => mmin = Some(r.double()?),
            (FIELD_BBOX_MMAX, FieldType::Double) => mmax = Some(r.double()?),
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    let mut bbox = BoundingBox::new(xmin, xmax, ymin, ymax);
    if let (Some(zmin), Some(zmax)) = (zmin, zmax) {
        bbox = bbox.with_z_range(zmin, zmax);
    }
    if let (Some(mmin), Some(mmax)) = (mmin, mmax) {
        bbox = bbox.with_m_range(mmin, mmax);
    }
    Ok(bbox)
}

#[inline(always)]
fn read_geospatial_types_fast(r: &mut Decoder<'_>) -> Option<Vec<i32>> {
    let b = r.byte_opt()?;
    if b == 0x00 || b == 0x05 {
        return Some(Vec::new());
    }
    if b & 0x0f != 5 {
        return None;
    }
    let short = b >> 4;
    let len = if short != 15 {
        usize::from(short)
    } else {
        let len = r.varint_opt()?;
        if len > r.remaining() as u64 {
            return None;
        }
        len as usize
    };
    if len == 0 {
        return Some(Vec::new());
    }
    if len > r.remaining() {
        return None;
    }
    let mut types = Vec::with_capacity(len);
    for _ in 0..len {
        types.push(r.i32_opt()?);
    }
    Some(types)
}

fn read_geospatial_types(r: &mut Decoder<'_>) -> DecodeResult<Option<Vec<i32>>> {
    let len = r.list_header()?.expect(ElementType::I32)?;
    if len == 0 {
        return Ok(None);
    }
    let mut types = Vec::with_capacity(capacity(len, r.remaining(), 1));
    for _ in 0..len {
        types.push(r.i32()?);
    }
    Ok(Some(types))
}

#[inline(always)]
fn read_geospatial_statistics_fast_into(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
) -> Option<()> {
    let mut bbox = None;
    let mut geospatial_types = None;
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    if b == tag(FIELD_GS_BBOX, 0, FieldType::Struct) {
        bbox = Some(read_bounding_box_fast(r)?);
        last = FIELD_GS_BBOX as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_GS_GEOSPATIAL_TYPES, last, FieldType::List) {
        geospatial_types = Some(read_geospatial_types_fast(r)?);
        b = r.byte_opt()?;
    }
    if b != 0 {
        return None;
    }
    pools.set_geospatial_statistics(
        core,
        index,
        Some(GeospatialStatistics::new(bbox, geospatial_types)),
    );
    Some(())
}

#[cold]
#[inline(never)]
fn read_geospatial_statistics(r: &mut Decoder<'_>) -> DecodeResult<GeospatialStatistics> {
    let mut bbox = None;
    let mut geospatial_types = None;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_GS_BBOX, FieldType::Struct) => bbox = Some(read_bounding_box(r)?),
            (FIELD_GS_GEOSPATIAL_TYPES, FieldType::List) => {
                geospatial_types = read_geospatial_types(r)?;
            }
            _ => r.skip(f.ty)?,
        }
    }
    Ok(GeospatialStatistics::new(bbox, geospatial_types))
}

#[inline(always)]
fn read_page_encoding_stat_fast(r: &mut Decoder<'_>) -> Option<(i32, i32, i32)> {
    // Common case: all three i32 fields are single-byte varints.
    if let Some(&chunk) = r.as_slice().first_chunk::<8>() {
        let word = u64::from_le_bytes(chunk);
        if word & PES_COMPACT_MASK == PES_COMPACT_TAG {
            let _ = r.take(7);
            let page = Decoder::zigzag((word >> 8) & 0x7f) as i32;
            let encoding = Decoder::zigzag((word >> 24) & 0x7f) as i32;
            let count = Decoder::zigzag((word >> 40) & 0x7f) as i32;
            return Some((page, encoding, count));
        }
    }
    if r.byte_opt()? != tag(FIELD_PES_PAGE_TYPE, 0, FieldType::I32) {
        return None;
    }
    let page = r.i32_opt()?;
    if r.byte_opt()? != tag(FIELD_PES_ENCODING, FIELD_PES_PAGE_TYPE, FieldType::I32) {
        return None;
    }
    let encoding = r.i32_opt()?;
    if r.byte_opt()? != tag(FIELD_PES_COUNT, FIELD_PES_ENCODING, FieldType::I32) {
        return None;
    }
    let count = r.i32_opt()?;
    if r.byte_opt()? != 0x00 {
        return None;
    }
    Some((page, encoding, count))
}

#[cold]
#[inline(never)]
fn read_page_encoding_stat_slow(r: &mut Decoder<'_>) -> DecodeResult<(i32, i32, i32)> {
    const REQUIRED: [&str; 3] = [
        "PageEncodingStats.page_type",
        "PageEncodingStats.encoding",
        "PageEncodingStats.count",
    ];
    let (mut page, mut encoding_code, mut count) = (0, 0, 0);
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_PES_PAGE_TYPE, FieldType::I32) => {
                page = r.i32()?;
                seen |= 1;
            }
            (FIELD_PES_ENCODING, FieldType::I32) => {
                encoding_code = r.i32()?;
                seen |= 2;
            }
            (FIELD_PES_COUNT, FieldType::I32) => {
                count = r.i32()?;
                seen |= 4;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok((page, encoding_code, count))
}

/// Appends `ColumnMetaData.encoding_stats` straight into `pools.encoding_stats`
/// to avoid a heap allocation per column chunk. Leaves the chunk's
/// `encoding_stats` as `None` (and rewinds the pool) if any entry carries an
/// unknown page type or encoding.
#[inline]
fn read_encoding_stats_into(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    total_cols: usize,
) -> DecodeResult<()> {
    let saved_hdr = r.clone();
    let b = r.byte()?;
    let start = pools.encoding_stats.len();
    let len = if b == 0x00 || b == 0x0c {
        pools.finish_encoding_stats(core, start, 0);
        return Ok(());
    } else if b & 0x0f == 12 && (b >> 4) != 15 {
        let len = usize::from(b >> 4);
        if len > r.remaining() {
            return Err(ThriftError::TooManyElements.into());
        }
        len
    } else {
        *r = saved_hdr;
        let len = r.list_header()?.expect(ElementType::Struct)?;
        if len == 0 {
            pools.finish_encoding_stats(core, start, 0);
            return Ok(());
        }
        len
    };
    let max_entries = r.remaining() / MIN_PAGE_ENCODING_STATS_LEN;
    let cap = len.min(max_entries);
    if pools.encoding_stats.capacity() == 0 {
        let est = total_cols.saturating_mul(2).min(max_entries).max(cap);
        pools.encoding_stats.reserve(est);
    } else if pools.encoding_stats.capacity() - start < cap {
        pools.encoding_stats.reserve(cap);
    }
    let mut all_known = true;
    for _ in 0..len {
        let saved = r.clone();
        let (page, encoding_code, count) = match read_page_encoding_stat_fast(r) {
            Some(entry) => entry,
            None => {
                *r = saved;
                match read_page_encoding_stat_slow(r) {
                    Ok(entry) => entry,
                    Err(e) => {
                        pools.encoding_stats.truncate(start);
                        return Err(e);
                    }
                }
            }
        };
        if let (Some(page_type), Some(encoding)) = (
            PageType::from_code(page),
            Encoding::from_code(encoding_code),
        ) {
            if all_known {
                pools.encoding_stats.push(PageEncodingStats {
                    page_type,
                    encoding,
                    count,
                });
            }
        } else {
            all_known = false;
        }
    }
    if all_known {
        pools.finish_encoding_stats(core, start, len);
    } else {
        pools.encoding_stats.truncate(start);
    }
    Ok(())
}

/// The number of levels from 0 to `max_level`.
#[inline]
fn levels(max_level: i16) -> usize {
    usize::try_from(max_level).map_or(0, |max| max + 1)
}

/// Reads a level histogram directly into `pools`'s flat histogram buffer when
/// its element count matches `levels(max_level)`; otherwise validates and skips
/// the varints without allocating.
#[inline(always)]
fn read_or_skip_histogram_fast_into(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    is_rep: bool,
    index: usize,
    max_level: i16,
) -> Option<()> {
    let expected = levels(max_level);
    let b = r.byte_opt()?;
    let short = b >> 4;
    if b & 0x0f == 6 && short != 15 {
        let len = usize::from(short);
        if len > r.remaining() {
            return None;
        }
        if len != expected {
            r.skip_varints(len).ok()?;
            RowGroupPools::clear_histogram(core, is_rep);
            return Some(());
        }
        let table = pools.size_stats_mut();
        let start = table.histograms.len();
        if r.read_i64s_into(&mut table.histograms, len).is_err() {
            table.histograms.truncate(start);
            return None;
        }
        pools.finish_histogram(core, is_rep, index, start, len);
        return Some(());
    }
    None
}

/// Reads a level histogram directly into `pools`'s flat histogram buffer when
/// its element count matches `levels(max_level)`; otherwise validates and skips
/// the varints without allocating.
#[inline]
fn read_or_skip_histogram_into(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    is_rep: bool,
    index: usize,
    max_level: i16,
) -> DecodeResult<()> {
    let len = r.list_header()?.expect(ElementType::I64)?;
    if len != levels(max_level) {
        r.skip_varints(len)?;
        RowGroupPools::clear_histogram(core, is_rep);
        return Ok(());
    }
    let cap = capacity(len, r.remaining(), 1);
    let table = pools.size_stats_mut();
    let start = table.histograms.len();
    table.histograms.reserve(cap);
    for _ in 0..len {
        match r.i64_inline() {
            Ok(v) => table.histograms.push(v),
            Err(e) => {
                table.histograms.truncate(start);
                return Err(e.into());
            }
        }
    }
    pools.finish_histogram(core, is_rep, index, start, len);
    Ok(())
}

#[inline(always)]
fn read_size_statistics_fast_into(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    leaf_format: ChunkLeafFormat,
) -> Option<()> {
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    if b == tag(FIELD_SS_UNENCODED_BYTES, 0, FieldType::I64) {
        let v = r.i64_opt()?;
        pools.set_unencoded_bytes(core, index, total_cols, Some(v));
        last = FIELD_SS_UNENCODED_BYTES as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_SS_REP_HISTOGRAM, last, FieldType::List) {
        read_or_skip_histogram_fast_into(r, core, pools, true, index, leaf_format.max_rep)?;
        last = FIELD_SS_REP_HISTOGRAM as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_SS_DEF_HISTOGRAM, last, FieldType::List) {
        read_or_skip_histogram_fast_into(r, core, pools, false, index, leaf_format.max_def)?;
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

/// Reads `ColumnMetaData.size_statistics`; a level histogram whose length
/// is not that of the levels of `leaf_format` is dropped without allocating.
#[cold]
#[inline(never)]
fn read_size_statistics_into(
    r: &mut Decoder<'_>,
    core: &mut ColumnChunkCore,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    leaf_format: ChunkLeafFormat,
) -> DecodeResult<()> {
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_SS_UNENCODED_BYTES, FieldType::I64) => {
                let v = r.i64()?;
                pools.set_unencoded_bytes(core, index, total_cols, Some(v));
            }
            (FIELD_SS_REP_HISTOGRAM, FieldType::List) => {
                read_or_skip_histogram_into(r, core, pools, true, index, leaf_format.max_rep)?;
            }
            (FIELD_SS_DEF_HISTOGRAM, FieldType::List) => {
                read_or_skip_histogram_into(r, core, pools, false, index, leaf_format.max_def)?;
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

#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn build_statistics(
    t: PhysicalType,
    max_old: Option<&[u8]>,
    min_old: Option<&[u8]>,
    max_new: Option<&[u8]>,
    min_new: Option<&[u8]>,
    null_count: Option<i64>,
    distinct_count: Option<i64>,
    nan_count: Option<i64>,
    max_exact: Option<bool>,
    min_exact: Option<bool>,
) -> Statistics {
    let (encoding, min, max) = if min_new.is_none() && max_new.is_none() {
        (MinMaxEncoding::DeprecatedOnly, min_old, max_old)
    } else if min_old.is_some() || max_old.is_some() {
        (MinMaxEncoding::CurrentAndDeprecated, min_new, max_new)
    } else {
        (MinMaxEncoding::Current, min_new, max_new)
    };
    let (min, max) = match (min, max) {
        (Some(min), Some(max)) => {
            match (StatValue::from_typed(min, t), StatValue::from_typed(max, t)) {
                (Some(min), Some(max)) => (Some(min), Some(max)),
                _ => (None, None),
            }
        }
        (Some(min), None) => (StatValue::from_typed(min, t), None),
        (None, Some(max)) => (None, StatValue::from_typed(max, t)),
        (None, None) => (None, None),
    };
    let count = |v: Option<i64>| u64::try_from(v?).ok();

    // Without explicit exactness flags, numeric values are treated as exact
    // and byte arrays as bounds (which may be truncated); the flags
    // themselves are kept as read, absent ones included.
    Statistics::from_decoded(
        min,
        max,
        count(distinct_count),
        count(null_count),
        count(nan_count),
        min_exact,
        max_exact,
        fixed_width(t).is_some(),
        encoding,
    )
}

#[inline(always)]
fn read_statistics_fast_into(
    r: &mut Decoder<'_>,
    pools: &mut RowGroupPools,
    index: usize,
    total_cols: usize,
    t: PhysicalType,
) -> Option<()> {
    let (mut max_old, mut min_old, mut max_new, mut min_new) = (None, None, None, None);
    let (mut null_count, mut distinct_count, mut nan_count) = (None, None, None);
    let (mut max_exact, mut min_exact) = (None, None);
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    if b == tag(FIELD_STAT_MAX, 0, FieldType::Binary) {
        max_old = Some(r.binary_opt()?);
        last = FIELD_STAT_MAX as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_MIN, last, FieldType::Binary) {
        min_old = Some(r.binary_opt()?);
        last = FIELD_STAT_MIN as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_NULL_COUNT, last, FieldType::I64) {
        null_count = Some(r.i64_opt()?);
        last = FIELD_STAT_NULL_COUNT as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_DISTINCT_COUNT, last, FieldType::I64) {
        distinct_count = Some(r.i64_opt()?);
        last = FIELD_STAT_DISTINCT_COUNT as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_MAX_VALUE, last, FieldType::Binary) {
        max_new = Some(r.binary_opt()?);
        last = FIELD_STAT_MAX_VALUE as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_MIN_VALUE, last, FieldType::Binary) {
        min_new = Some(r.binary_opt()?);
        last = FIELD_STAT_MIN_VALUE as u8;
        b = r.byte_opt()?;
    }
    if b >> 4 == FIELD_STAT_IS_MAX_VALUE_EXACT as u8 - last && matches!(b & 0x0f, 1 | 2) {
        max_exact = Some(b & 0x0f == 1);
        last = FIELD_STAT_IS_MAX_VALUE_EXACT as u8;
        b = r.byte_opt()?;
    }
    if b >> 4 == FIELD_STAT_IS_MIN_VALUE_EXACT as u8 - last && matches!(b & 0x0f, 1 | 2) {
        min_exact = Some(b & 0x0f == 1);
        last = FIELD_STAT_IS_MIN_VALUE_EXACT as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_STAT_NAN_COUNT, last, FieldType::I64) {
        nan_count = Some(r.i64_opt()?);
        b = r.byte_opt()?;
    }
    if b != 0 {
        return None;
    }
    let stats = build_statistics(
        t,
        max_old,
        min_old,
        max_new,
        min_new,
        null_count,
        distinct_count,
        nan_count,
        max_exact,
        min_exact,
    );
    pools
        .statistics_column_mut(total_cols)
        .set(index, Some(stats));
    Some(())
}

#[cold]
#[inline(never)]
fn read_statistics(r: &mut Decoder<'_>, t: PhysicalType) -> DecodeResult<Statistics> {
    let (mut max_old, mut min_old, mut max_new, mut min_new) = (None, None, None, None);
    let (mut null_count, mut distinct_count, mut nan_count) = (None, None, None);
    let (mut max_exact, mut min_exact) = (None, None);
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_STAT_MAX, FieldType::Binary) => max_old = Some(r.binary()?),
            (FIELD_STAT_MIN, FieldType::Binary) => min_old = Some(r.binary()?),
            (FIELD_STAT_NULL_COUNT, FieldType::I64) => null_count = Some(r.i64()?),
            (FIELD_STAT_DISTINCT_COUNT, FieldType::I64) => distinct_count = Some(r.i64()?),
            (FIELD_STAT_MAX_VALUE, FieldType::Binary) => max_new = Some(r.binary()?),
            (FIELD_STAT_MIN_VALUE, FieldType::Binary) => min_new = Some(r.binary()?),
            (FIELD_STAT_IS_MAX_VALUE_EXACT, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                max_exact = Some(f.bool()?);
            }
            (FIELD_STAT_IS_MIN_VALUE_EXACT, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                min_exact = Some(f.bool()?);
            }
            (FIELD_STAT_NAN_COUNT, FieldType::I64) => nan_count = Some(r.i64()?),
            _ => r.skip(f.ty)?,
        }
    }
    Ok(build_statistics(
        t,
        max_old,
        min_old,
        max_new,
        min_new,
        null_count,
        distinct_count,
        nan_count,
        max_exact,
        min_exact,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::tests::decode::live_bytes;
    use crate::thrift::diff::tree::{
        DiffRng, EmitPolicy, ThriftVal as V, emit_struct_with_tokens, mutate_tokens, run_cases,
    };

    const PAST_ROW_GROUP_FAILURES: &[u64] = &[];

    const ALL_TYPES: &[PhysicalType] = &[
        PhysicalType::BOOLEAN,
        PhysicalType::INT32,
        PhysicalType::INT64,
        PhysicalType::INT96,
        PhysicalType::FLOAT,
        PhysicalType::DOUBLE,
        PhysicalType::BYTE_ARRAY,
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
    ];

    fn random_leaf_format(rng: &mut DiffRng) -> ChunkLeafFormat {
        ChunkLeafFormat {
            physical: *rng.pick(ALL_TYPES),
            max_rep: rng.below(4) as i16,
            max_def: rng.below(5) as i16,
        }
    }

    fn stat_bytes(rng: &mut DiffRng, physical: PhysicalType) -> Vec<u8> {
        // Mix exact widths, short/long truncated widths, and values exceeding `INLINE_LEN`
        // so `StatisticsColumn` heap slots and `pools.rollback` are both exercised.
        let len = match rng.below(6) {
            0 => fixed_width(physical).unwrap_or(0),
            1 => 0,
            2 => rng.range_usize(1, 8),
            3 => rng.range_usize(16, 40), // forces heap StatValue
            _ => rng.range_usize(1, 20),
        };
        (0..len).map(|_| rng.next_u64() as u8).collect()
    }

    fn gen_chunk_tree(rng: &mut DiffRng, leaf_format: ChunkLeafFormat) -> Vec<(i16, V)> {
        let mut meta = Vec::new();
        // Field 1: physical type (occasionally mismatched).
        let ty_code = if rng.chance(92) {
            i32::from(leaf_format.physical)
        } else {
            i32::from(*rng.pick(ALL_TYPES))
        };
        meta.push((1, V::I32(ty_code)));
        // Field 2: encodings.
        let enc_len = match rng.below(6) {
            0 => 0,
            1 => 15,
            _ => rng.range_usize(1, 5),
        };
        let encs = (0..enc_len)
            .map(|_| V::I32(*rng.pick(&[0, 2, 3, 4, 5, 6, 7, 8, 9, 42, 200])))
            .collect();
        meta.push((2, V::List(ElementType::I32, encs)));
        // Field 3: path_in_schema.
        if rng.chance(80) {
            let depth = rng.range_usize(1, 3);
            let parts = (0..depth)
                .map(|k| V::Binary(format!("col_{k}_{}", rng.below(100)).into_bytes()))
                .collect();
            meta.push((3, V::List(ElementType::Binary, parts)));
        }
        // Field 4: codec (occasionally unknown).
        let codec = if rng.chance(95) {
            *rng.pick(&[0, 1, 2, 3, 4, 5, 6, 7])
        } else {
            99
        };
        meta.push((4, V::I32(codec)));
        meta.push((5, V::I64(rng.boundary_i64())));
        meta.push((6, V::I64(rng.boundary_i64())));
        meta.push((7, V::I64(rng.boundary_i64())));
        // Field 8: key_value_metadata (skipped by decoder).
        if rng.chance(15) {
            let kv = V::Struct(vec![(1, V::Binary(b"k".to_vec()))]);
            meta.push((8, V::List(ElementType::Struct, vec![kv])));
        }
        meta.push((9, V::I64(rng.boundary_i64())));
        if rng.chance(30) {
            meta.push((10, V::I64(rng.boundary_i64())));
        }
        if rng.chance(60) {
            meta.push((11, V::I64(rng.boundary_i64())));
        }
        // Field 12: statistics (with both inline and heap bounds).
        if rng.chance(80) {
            let mut st = Vec::new();
            if rng.chance(35) {
                st.push((1, V::Binary(stat_bytes(rng, leaf_format.physical))));
            }
            if rng.chance(35) {
                st.push((2, V::Binary(stat_bytes(rng, leaf_format.physical))));
            }
            if rng.chance(80) {
                st.push((3, V::I64(*rng.pick(&[-1, 0, 1, 42, i64::MAX, i64::MIN]))));
            }
            if rng.chance(55) {
                st.push((4, V::I64(rng.boundary_i64())));
            }
            if rng.chance(80) {
                st.push((5, V::Binary(stat_bytes(rng, leaf_format.physical))));
            }
            if rng.chance(80) {
                st.push((6, V::Binary(stat_bytes(rng, leaf_format.physical))));
            }
            if rng.chance(55) {
                st.push((7, V::Bool(rng.chance(50))));
            }
            if rng.chance(55) {
                st.push((8, V::Bool(rng.chance(50))));
            }
            if rng.chance(40) {
                st.push((9, V::I64(*rng.pick(&[-5, 0, 3, i64::MAX]))));
            }
            meta.push((12, V::Struct(st)));
        }
        // Field 13: encoding_stats (mix 7B compact entries and multi-byte/unknown entries).
        if rng.chance(70) {
            let n = match rng.below(5) {
                0 => 0,
                1 => 16,
                _ => rng.range_usize(1, 4),
            };
            let items = (0..n)
                .map(|_| {
                    let count = if rng.chance(70) {
                        rng.range_usize(0, 63) as i32 // fits 7-byte PES_COMPACT_MASK
                    } else {
                        rng.boundary_i32()
                    };
                    let pt = *rng.pick(&[0, 1, 2, 3, 77]);
                    let enc = *rng.pick(&[0, 2, 3, 5, 8, 9, 77]);
                    V::Struct(vec![(1, V::I32(pt)), (2, V::I32(enc)), (3, V::I32(count))])
                })
                .collect();
            meta.push((13, V::List(ElementType::Struct, items)));
        }
        if rng.chance(40) {
            meta.push((14, V::I64(rng.boundary_i64())));
        }
        if rng.chance(40) {
            meta.push((15, V::I32(rng.boundary_i32())));
        }
        // Field 16: size_statistics (exact level count and mismatched count).
        if rng.chance(55) {
            let mut ss = Vec::new();
            if rng.chance(60) {
                ss.push((1, V::I64(*rng.pick(&[-1, 0, 128, i64::MAX]))));
            }
            if rng.chance(65) {
                let len = if rng.chance(70) {
                    usize::try_from(leaf_format.max_rep).unwrap() + 1
                } else {
                    rng.below(6)
                };
                let vals = (0..len).map(|_| V::I64(rng.boundary_i64())).collect();
                ss.push((2, V::List(ElementType::I64, vals)));
            }
            if rng.chance(65) {
                let len = if rng.chance(70) {
                    usize::try_from(leaf_format.max_def).unwrap() + 1
                } else {
                    rng.below(6)
                };
                let vals = (0..len).map(|_| V::I64(rng.boundary_i64())).collect();
                ss.push((3, V::List(ElementType::I64, vals)));
            }
            meta.push((16, V::Struct(ss)));
        }
        // Field 17: geospatial_statistics (bbox XY/XYZ/XYM/XYZM, partial Z/M, missing required, empty).
        if rng.chance(55) {
            let mut gs = Vec::new();
            if rng.chance(75) {
                let mut bb = Vec::new();
                if rng.chance(95) {
                    bb.push((1, V::Double(rng.boundary_f64_bits())));
                }
                if rng.chance(95) {
                    bb.push((2, V::Double(rng.boundary_f64_bits())));
                }
                if rng.chance(95) {
                    bb.push((3, V::Double(rng.boundary_f64_bits())));
                }
                if rng.chance(95) {
                    bb.push((4, V::Double(rng.boundary_f64_bits())));
                }
                match rng.below(5) {
                    0 => {
                        bb.push((5, V::Double(rng.boundary_f64_bits())));
                        bb.push((6, V::Double(rng.boundary_f64_bits())));
                    }
                    1 => bb.push((5, V::Double(rng.boundary_f64_bits()))),
                    2 => bb.push((6, V::Double(rng.boundary_f64_bits()))),
                    _ => {}
                }
                match rng.below(5) {
                    0 => {
                        bb.push((7, V::Double(rng.boundary_f64_bits())));
                        bb.push((8, V::Double(rng.boundary_f64_bits())));
                    }
                    1 => bb.push((7, V::Double(rng.boundary_f64_bits()))),
                    2 => bb.push((8, V::Double(rng.boundary_f64_bits()))),
                    _ => {}
                }
                gs.push((1, V::Struct(bb)));
            }
            if rng.chance(70) {
                let len = match rng.below(5) {
                    0 => 0,
                    1 => 16,
                    _ => rng.range_usize(1, 5),
                };
                let vals = (0..len).map(|_| V::I32(rng.boundary_i32())).collect();
                gs.push((2, V::List(ElementType::I32, vals)));
            }
            meta.push((17, V::Struct(gs)));
        }

        let mut chunk = Vec::new();
        if rng.chance(25) {
            chunk.push((
                1,
                V::Binary(format!("ext-{}.parquet", rng.below(50)).into_bytes()),
            ));
        }
        if rng.chance(90) {
            chunk.push((2, V::I64(rng.boundary_i64())));
        }
        chunk.push((3, V::Struct(meta)));
        if rng.chance(45) {
            chunk.push((4, V::I64(rng.boundary_i64())));
        }
        if rng.chance(45) {
            chunk.push((5, V::I32(rng.boundary_i32())));
        }
        if rng.chance(45) {
            chunk.push((6, V::I64(rng.boundary_i64())));
        }
        if rng.chance(45) {
            chunk.push((7, V::I32(rng.boundary_i32())));
        }
        chunk
    }

    #[test]
    fn row_group_fast_vs_slow_and_rollback_differential() {
        // Gentle policy to keep chunk prefixes canonical so `read_column_chunk_fast`
        // enters the body, writes into `pools`, and then triggers mid-chunk rollback.
        let mid_fallback_policy = EmitPolicy {
            long_header_pct: 12,
            long_list_pct: 15,
            padded_varint_pct: 12,
            max_i32_varint_len: 10,
            bool_tag_one_pct: 40,
            zero_empty_list_pct: 35,
            zero_false_pct: 35,
            shuffle_pct: 20,
            unknown_mid_pct: 20,
            preserve_unions: false,
            dup_field_pct: 8,
            trailing_max: 8,
        };

        run_cases(
            "metadata::decode::row_group::tests::row_group_fast_vs_slow_and_rollback_differential",
            0x2090_0001_5566_7788,
            400,
            PAST_ROW_GROUP_FAILURES,
            |seed| {
                let mut rng = DiffRng::new(seed);
                let total_cols = rng.range_usize(1, 6);
                let leaf_formats: Vec<ChunkLeafFormat> = (0..total_cols)
                    .map(|_| random_leaf_format(&mut rng))
                    .collect();
                let chunks: Vec<Vec<u8>> = (0..total_cols)
                    .map(|i| {
                        let tree = gen_chunk_tree(&mut rng, leaf_formats[i]);
                        let policy = match rng.below(4) {
                            0 => EmitPolicy {
                                trailing_max: 8,
                                ..EmitPolicy::CANONICAL
                            },
                            1 => mid_fallback_policy,
                            2 => EmitPolicy::PARQUET_QUIRKS,
                            _ => EmitPolicy::CANONICAL,
                        };
                        let emitted = emit_struct_with_tokens(&tree, &mut rng, policy);
                        if rng.chance(25) {
                            mutate_tokens(&emitted, &mut rng)
                        } else {
                            emitted.bytes
                        }
                    })
                    .collect();

                for mask in 0u8..16 {
                    let options = MetadataOptions::new()
                        .with_skip_statistics(mask & 1 != 0)
                        .with_skip_size_statistics(mask & 2 != 0)
                        .with_skip_encoding_stats(mask & 4 != 0)
                        .with_skip_geospatial_statistics(mask & 8 != 0);

                    let before = live_bytes();
                    {
                        let mut rg_fast = RowGroupMetadata::with_capacity(total_cols);
                        let mut rg_slow = RowGroupMetadata::with_capacity(total_cols);
                        rg_fast
                            .decode_parts_mut()
                            .0
                            .resize(total_cols, ColumnChunkCore::default());
                        rg_slow
                            .decode_parts_mut()
                            .0
                            .resize(total_cols, ColumnChunkCore::default());

                        let mut failed_at = None;
                        for (i, raw) in chunks.iter().enumerate() {
                            let mut df = Decoder::new(raw);
                            let mut ds = Decoder::new(raw);
                            let rf = {
                                let (cols, pools) = rg_fast.decode_parts_mut();
                                read_column_chunk(
                                    &mut df,
                                    &mut cols[i],
                                    pools,
                                    i,
                                    total_cols,
                                    leaf_formats[i],
                                    &options,
                                )
                            };
                            let rs = {
                                let (cols, pools) = rg_slow.decode_parts_mut();
                                read_column_chunk_slow(
                                    &mut ds,
                                    &mut cols[i],
                                    pools,
                                    i,
                                    total_cols,
                                    leaf_formats[i],
                                    &options,
                                )
                            };
                            match (rf, rs) {
                                (Ok(()), Ok(())) => {
                                    assert_eq!(
                                        df.remaining(),
                                        ds.remaining(),
                                        "col {i} mask {mask}: remaining mismatch"
                                    );
                                }
                                (Err(ef), Err(es)) => {
                                    let mf = ef.into_parquet(format_args!("col {i}")).to_string();
                                    let ms = es.into_parquet(format_args!("col {i}")).to_string();
                                    assert_eq!(mf, ms, "col {i} mask {mask}: error mismatch");
                                    failed_at = Some(i);
                                    break;
                                }
                                (rf, rs) => {
                                    panic!(
                                        "col {i} mask {mask}: fast={rf:?}, slow={rs:?}, raw={raw:02x?}"
                                    );
                                }
                            }
                        }

                        // Prior valid columns (or all columns on success) must match exactly.
                        let valid_cols = failed_at.unwrap_or(total_cols);
                        for j in 0..valid_cols {
                            assert_eq!(
                                rg_fast.column(j),
                                rg_slow.column(j),
                                "col {j} (valid={valid_cols}) mask {mask}: pool corruption"
                            );
                        }
                        if failed_at.is_none() {
                            assert_eq!(rg_fast, rg_slow, "mask {mask}: row group mismatch");
                        }
                    }
                    assert_eq!(
                        live_bytes(),
                        before,
                        "mask {mask}: heap leak detected after rollback/drop"
                    );
                }
            },
        );
    }
}
