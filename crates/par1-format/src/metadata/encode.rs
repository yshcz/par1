//! Thrift serialization of the footer and the page index.

use super::fields::*;
use super::{ColumnChunkRef, ColumnIndex, FileProperties, KeyValue, OffsetIndex, RowGroupMetadata};
use crate::errors::{ParquetError, Result};
use crate::page_header::PageStatistics;
use crate::schema::{ColumnDescriptor, SchemaDescriptor, SchemaElement};
use crate::statistics::Statistics;
use crate::thrift::{ElementType, ListEncoder, StructEncoder};
use crate::types::{ColumnOrder, ConvertedType, EdgeInterpolationAlgorithm, LogicalType, TimeUnit};

/// The magic that starts a Parquet file and ends it, after the footer length.
pub const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

/// Writes the fields of the Thrift `Statistics` struct and its stop byte:
/// counts that do not fit an `i64` are left out, and so are the exactness
/// flags that are absent ([`Statistics::raw_min_is_exact`]); a present flag is
/// written as [`Statistics::min_is_exact`] (false without a min).
pub fn encode_statistics(w: &mut StructEncoder<'_>, stats: &Statistics) {
    PageStatistics::from_statistics(stats).encode(w);
}

fn general(message: String) -> ParquetError {
    ParquetError::general(message)
}

/// `len` if a Thrift list of `len` elements can hold it.
fn list_len(len: usize, what: &str) -> Result<usize> {
    if i32::try_from(len).is_ok() {
        Ok(len)
    } else {
        Err(general(format!("too many {what} for a Thrift list: {len}")))
    }
}

/// Runs `write` on `out` and, if it fails, truncates `out` back to its
/// length before.
fn atomically(out: &mut Vec<u8>, write: impl FnOnce(&mut Vec<u8>) -> Result<()>) -> Result<()> {
    let start = out.len();
    let result = write(out);
    if result.is_err() {
        out.truncate(start);
    }
    result
}

/// Writes an optional `list<i64>` field.
fn opt_i64_list(w: &mut StructEncoder<'_>, id: i16, values: Option<&[i64]>) {
    if let Some(values) = values {
        let mut l = w.begin_list(id, ElementType::I64, values.len());
        for &v in values {
            l.i64(v);
        }
    }
}

/// Appends the Thrift `ColumnIndex` of `index` to `out`.
///
/// Errors, leaving `out` unchanged, if a list holds more than `i32::MAX`
/// elements.
pub fn encode_column_index(out: &mut Vec<u8>, index: &ColumnIndex) -> Result<()> {
    let pages = list_len(index.num_pages, "pages")?;
    for list in [
        index.null_counts(),
        index.nan_counts(),
        index.repetition_level_histograms(),
        index.definition_level_histograms(),
    ] {
        list_len(list.map_or(0, <[i64]>::len), "column index entries")?;
    }

    let mut w = StructEncoder::new(out);
    {
        let mut l = w.begin_list(FIELD_CI_NULL_PAGES, ElementType::Bool, pages);
        for page in 0..pages {
            l.bool(index.is_null_page(page));
        }
    }
    {
        let mut l = w.begin_list(FIELD_CI_MIN_VALUES, ElementType::Binary, pages);
        for page in 0..pages {
            l.binary(index.min_value(page).unwrap_or(&[]));
        }
    }
    {
        let mut l = w.begin_list(FIELD_CI_MAX_VALUES, ElementType::Binary, pages);
        for page in 0..pages {
            l.binary(index.max_value(page).unwrap_or(&[]));
        }
    }
    w.i32(FIELD_CI_BOUNDARY_ORDER, index.boundary_order.into());
    opt_i64_list(&mut w, FIELD_CI_NULL_COUNTS, index.null_counts());
    opt_i64_list(
        &mut w,
        FIELD_CI_REP_HISTOGRAMS,
        index.repetition_level_histograms(),
    );
    opt_i64_list(
        &mut w,
        FIELD_CI_DEF_HISTOGRAMS,
        index.definition_level_histograms(),
    );
    opt_i64_list(&mut w, FIELD_CI_NAN_COUNTS, index.nan_counts());
    w.end();
    Ok(())
}

/// Appends the Thrift `OffsetIndex` of `index` to `out`.
///
/// Errors, leaving `out` unchanged, if a list holds more than `i32::MAX`
/// elements.
pub fn encode_offset_index(out: &mut Vec<u8>, index: &OffsetIndex) -> Result<()> {
    let pages = list_len(index.page_locations().len(), "pages")?;
    let unencoded = index.unencoded_byte_array_data_bytes();
    list_len(unencoded.map_or(0, <[i64]>::len), "offset index entries")?;

    let mut w = StructEncoder::new(out);
    {
        let mut l = w.begin_list(FIELD_OI_PAGE_LOCATIONS, ElementType::Struct, pages);
        for page in index.page_locations() {
            let mut s = l.begin_struct();
            s.i64(FIELD_PL_OFFSET, page.offset());
            s.i32(FIELD_PL_PAGE_SIZE, page.compressed_page_size());
            s.i64(FIELD_PL_FIRST_ROW, page.first_row_index());
            s.end();
        }
    }
    opt_i64_list(&mut w, FIELD_OI_UNENCODED_BYTES, unencoded);
    w.end();
    Ok(())
}

/// Appends the Thrift `FileMetaData` body of `properties`, `schema`, and
/// `row_groups` to `out`.
///
/// The schema list comes from `schema`, and each column chunk's type and path
/// from its leaf; `write_path_in_schema` decides whether
/// `ColumnMetaData.path_in_schema` (Thrift field 3, declared `required` in
/// `parquet.thrift`) is written. Passing `false` produces non-standard footers
/// that strict Parquet readers — including DuckDB, `parquet-java` (Spark), and
/// `arrow-cpp` (PyArrow) — reject; only readers that reconstruct leaf paths
/// from the schema tree (such as `par1` and `arrow-rs`) accept them. Pass
/// `true` for interoperable Parquet files. `num_rows` and `column_orders` are
/// written verbatim from `properties` (callers typically pass the sum of
/// row-group row counts and [`FileProperties::column_orders_for`] the schema).
///
/// Errors, leaving `out` unchanged, if a row group does not have one chunk
/// per leaf column, a converted type, logical type, edge interpolation
/// algorithm or column order cannot be written (a value read from a file
/// that this crate does not know), or a list holds more than `i32::MAX`
/// elements.
pub fn encode_footer_body(
    out: &mut Vec<u8>,
    properties: &FileProperties,
    schema: &SchemaDescriptor,
    row_groups: &[RowGroupMetadata],
    write_path_in_schema: bool,
) -> Result<()> {
    atomically(out, |out| {
        write_file_metadata_struct(out, properties, schema, row_groups, write_path_in_schema)
    })
}

/// Appends the footer to `out`: the Thrift `FileMetaData` body (see
/// [`encode_footer_body`]), its length as a little-endian `u32`, and
/// [`PARQUET_MAGIC`].
pub fn encode_footer(
    out: &mut Vec<u8>,
    properties: &FileProperties,
    schema: &SchemaDescriptor,
    row_groups: &[RowGroupMetadata],
    write_path_in_schema: bool,
) -> Result<()> {
    atomically(out, |out| {
        let start = out.len();
        write_file_metadata_struct(out, properties, schema, row_groups, write_path_in_schema)?;
        let len = u32::try_from(out.len() - start)
            .map_err(|_| general(format!("footer of {} bytes", out.len() - start)))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(PARQUET_MAGIC);
        Ok(())
    })
}

fn write_file_metadata_struct(
    out: &mut Vec<u8>,
    properties: &FileProperties,
    schema: &SchemaDescriptor,
    row_groups: &[RowGroupMetadata],
    write_path_in_schema: bool,
) -> Result<()> {
    let mut w = StructEncoder::new(out);
    w.i32(FIELD_FM_VERSION, properties.version);
    {
        let len = list_len(schema.num_schema_elements(), "schema elements")?;
        let mut l = w.begin_list(FIELD_FM_SCHEMA, ElementType::Struct, len);
        for element in schema.schema_elements() {
            write_schema_element(&mut l, &element)?;
        }
    }
    w.i64(FIELD_FM_NUM_ROWS, properties.num_rows);
    {
        let len = list_len(row_groups.len(), "row groups")?;
        // Ordinals are written only when every row group index fits in an i16.
        let write_ordinal = i16::try_from(len).is_ok();
        let mut l = w.begin_list(FIELD_FM_ROW_GROUPS, ElementType::Struct, len);
        for row_group in row_groups {
            write_row_group(
                &mut l,
                row_group,
                schema.columns(),
                write_path_in_schema,
                write_ordinal,
            )?;
        }
    }
    if let Some(kv) = &properties.key_value_metadata {
        write_key_values(&mut w, FIELD_FM_KEY_VALUE_METADATA, kv)?;
    }
    w.opt_string(FIELD_FM_CREATED_BY, properties.created_by.as_deref());
    if let Some(orders) = &properties.column_orders {
        let len = list_len(orders.len(), "column orders")?;
        let mut l = w.begin_list(FIELD_FM_COLUMN_ORDERS, ElementType::Struct, len);
        for order in orders {
            let id = match order {
                ColumnOrder::TYPE_DEFINED_ORDER(_) => FIELD_CO_TYPE_DEFINED,
                ColumnOrder::IEEE_754_TOTAL_ORDER => FIELD_CO_IEEE_754,
                ColumnOrder::INT96_TIMESTAMP_ORDER => FIELD_CO_INT96,
                ColumnOrder::_Unknown => {
                    return Err(general("Attempt to write unknown ColumnOrder".to_string()));
                }
            };
            let mut u = l.begin_struct();
            u.empty_struct(id);
            u.end();
        }
    }
    w.end();
    Ok(())
}

fn write_key_values(w: &mut StructEncoder<'_>, id: i16, kv: &[KeyValue]) -> Result<()> {
    let len = list_len(kv.len(), "key-value pairs")?;
    let mut l = w.begin_list(id, ElementType::Struct, len);
    for pair in kv {
        let mut s = l.begin_struct();
        s.string(FIELD_KV_KEY, &pair.key);
        s.opt_string(FIELD_KV_VALUE, pair.value.as_deref());
        s.end();
    }
    Ok(())
}

fn write_schema_element(l: &mut ListEncoder<'_>, e: &SchemaElement<'_>) -> Result<()> {
    let mut w = l.begin_struct();
    w.opt_i32(FIELD_SE_TYPE, e.physical_type.map(i32::from));
    w.opt_i32(FIELD_SE_TYPE_LENGTH, e.type_length);
    w.opt_i32(FIELD_SE_REPETITION, e.repetition.map(i32::from));
    w.string(FIELD_SE_NAME, e.name);
    w.opt_i32(FIELD_SE_NUM_CHILDREN, e.num_children);
    w.opt_i32(
        FIELD_SE_CONVERTED_TYPE,
        e.converted_type.map(converted_type_code).transpose()?,
    );
    w.opt_i32(FIELD_SE_SCALE, e.scale);
    w.opt_i32(FIELD_SE_PRECISION, e.precision);
    w.opt_i32(FIELD_SE_FIELD_ID, e.field_id);
    if let Some(logical_type) = &e.logical_type {
        let mut u = w.begin_struct(FIELD_SE_LOGICAL_TYPE);
        write_logical_type(&mut u, logical_type)?;
        u.end();
    }
    w.end();
    Ok(())
}

/// Writes the member of the `LogicalType` union; the caller ends the union.
fn write_logical_type(u: &mut StructEncoder<'_>, t: &LogicalType) -> Result<()> {
    match t {
        LogicalType::String => u.empty_struct(FIELD_LT_STRING),
        LogicalType::Map => u.empty_struct(FIELD_LT_MAP),
        LogicalType::List => u.empty_struct(FIELD_LT_LIST),
        LogicalType::Enum => u.empty_struct(FIELD_LT_ENUM),
        LogicalType::Decimal(d) => {
            let mut s = u.begin_struct(FIELD_LT_DECIMAL);
            s.i32(FIELD_DEC_SCALE, d.scale);
            s.i32(FIELD_DEC_PRECISION, d.precision);
            s.end();
        }
        LogicalType::Date => u.empty_struct(FIELD_LT_DATE),
        LogicalType::Time(t) => write_time(u, FIELD_LT_TIME, t.is_adjusted_to_utc, t.unit),
        LogicalType::Timestamp(t) => {
            write_time(u, FIELD_LT_TIMESTAMP, t.is_adjusted_to_utc, t.unit);
        }
        LogicalType::Integer(i) => {
            let mut s = u.begin_struct(FIELD_LT_INTEGER);
            s.i8(FIELD_INT_BIT_WIDTH, i.bit_width);
            s.bool(FIELD_INT_IS_SIGNED, i.is_signed);
            s.end();
        }
        LogicalType::Unknown => u.empty_struct(FIELD_LT_UNKNOWN),
        LogicalType::Json => u.empty_struct(FIELD_LT_JSON),
        LogicalType::Bson => u.empty_struct(FIELD_LT_BSON),
        LogicalType::Uuid => u.empty_struct(FIELD_LT_UUID),
        LogicalType::Float16 => u.empty_struct(FIELD_LT_FLOAT16),
        LogicalType::Variant(v) => {
            let mut s = u.begin_struct(FIELD_LT_VARIANT);
            if let Some(version) = v.specification_version {
                s.i8(FIELD_VAR_VERSION, version);
            }
            s.end();
        }
        LogicalType::Geometry(g) => {
            let mut s = u.begin_struct(FIELD_LT_GEOMETRY);
            s.opt_string(FIELD_GEO_CRS, g.crs.as_deref());
            s.end();
        }
        LogicalType::Geography(g) => {
            let mut s = u.begin_struct(FIELD_LT_GEOGRAPHY);
            s.opt_string(FIELD_GEO_CRS, g.crs.as_deref());
            s.opt_i32(
                FIELD_GEO_ALGORITHM,
                g.algorithm.map(algorithm_code).transpose()?,
            );
            s.end();
        }
        LogicalType::File => u.empty_struct(FIELD_LT_FILE),
        LogicalType::_Unknown { field_id } => {
            return Err(general(format!(
                "Trying to write unknown variant {field_id} of LogicalType"
            )));
        }
    }
    Ok(())
}

/// The code of a converted type, or an error for one this crate does not
/// know.
fn converted_type_code(t: ConvertedType) -> Result<i32> {
    match t {
        ConvertedType::_Unknown(code) => Err(general(format!(
            "Trying to write unknown variant {code} of ConvertedType"
        ))),
        t => Ok(t.into()),
    }
}

/// The code of an edge interpolation algorithm, or an error for one this
/// crate does not know.
fn algorithm_code(a: EdgeInterpolationAlgorithm) -> Result<i32> {
    match a {
        EdgeInterpolationAlgorithm::_Unknown(code) => Err(general(format!(
            "Trying to write unknown variant {code} of EdgeInterpolationAlgorithm"
        ))),
        a => Ok(a.into()),
    }
}

/// Writes a `TimeType` or `TimestampType` member of the `LogicalType` union.
fn write_time(u: &mut StructEncoder<'_>, id: i16, is_adjusted_to_utc: bool, unit: TimeUnit) {
    let mut s = u.begin_struct(id);
    s.bool(FIELD_TIME_IS_ADJUSTED_TO_UTC, is_adjusted_to_utc);
    let mut unit_union = s.begin_struct(FIELD_TIME_UNIT);
    unit_union.empty_struct(match unit {
        TimeUnit::MILLIS => FIELD_TU_MILLIS,
        TimeUnit::MICROS => FIELD_TU_MICROS,
        TimeUnit::NANOS => FIELD_TU_NANOS,
    });
    unit_union.end();
    s.end();
}

fn write_row_group(
    l: &mut ListEncoder<'_>,
    row_group: &RowGroupMetadata,
    leaves: &[std::sync::Arc<ColumnDescriptor>],
    write_path_in_schema: bool,
    write_ordinal: bool,
) -> Result<()> {
    if row_group.num_columns() != leaves.len() {
        return Err(general(format!(
            "Column length mismatch: {} != {}",
            leaves.len(),
            row_group.num_columns()
        )));
    }

    let mut w = l.begin_struct();
    {
        let mut columns = w.begin_list(FIELD_RG_COLUMNS, ElementType::Struct, leaves.len());
        for (chunk, leaf) in row_group.chunks().zip(leaves) {
            write_column_chunk(&mut columns, chunk, leaf, write_path_in_schema)?;
        }
    }
    w.i64(FIELD_RG_TOTAL_BYTE_SIZE, row_group.total_byte_size());
    w.i64(FIELD_RG_NUM_ROWS, row_group.num_rows());
    if let Some(sorting) = row_group.sorting_columns() {
        let len = list_len(sorting.len(), "sorting columns")?;
        let mut l = w.begin_list(FIELD_RG_SORTING_COLUMNS, ElementType::Struct, len);
        for column in sorting {
            let mut s = l.begin_struct();
            s.i32(FIELD_SC_COLUMN_IDX, column.column_idx());
            s.bool(FIELD_SC_DESCENDING, column.descending());
            s.bool(FIELD_SC_NULLS_FIRST, column.nulls_first());
            s.end();
        }
    }
    w.opt_i64(FIELD_RG_FILE_OFFSET, row_group.file_offset());
    w.i64(FIELD_RG_TOTAL_COMPRESSED_SIZE, row_group.compressed_size());
    if write_ordinal {
        w.opt_i16(FIELD_RG_ORDINAL, row_group.ordinal());
    }
    w.end();
    Ok(())
}

fn write_column_chunk(
    l: &mut ListEncoder<'_>,
    chunk: ColumnChunkRef<'_>,
    leaf: &ColumnDescriptor,
    write_path_in_schema: bool,
) -> Result<()> {
    let encoding_stats = chunk.encoding_stats();
    list_len(encoding_stats.map_or(0, <[_]>::len), "page encoding stats")?;
    let histograms = [
        chunk.repetition_level_histogram(),
        chunk.definition_level_histogram(),
    ];
    for h in histograms {
        list_len(h.map_or(0, <[_]>::len), "histogram levels")?;
    }
    let geospatial_stats = chunk.geospatial_statistics();
    if let Some(geo) = geospatial_stats
        && let Some(types) = geo.geospatial_types()
    {
        list_len(types.len(), "geospatial types")?;
    }

    let mut w = l.begin_struct();
    w.opt_string(FIELD_CC_FILE_PATH, chunk.file_path());
    w.i64(FIELD_CC_FILE_OFFSET, chunk.file_offset());

    let mut m = w.begin_struct(FIELD_CC_META_DATA);
    m.i32(FIELD_CM_TYPE, leaf.physical_type().into());
    {
        let mut l = m.begin_list(
            FIELD_CM_ENCODINGS,
            ElementType::I32,
            chunk.encodings().count(),
        );
        for encoding in chunk.encodings() {
            l.i32(encoding.into());
        }
    }
    if write_path_in_schema {
        let parts = leaf.path().parts();
        let mut l = m.begin_list(FIELD_CM_PATH_IN_SCHEMA, ElementType::Binary, parts.len());
        for part in parts {
            l.string(part);
        }
    }
    m.i32(FIELD_CM_CODEC, chunk.compression().into());
    m.i64(FIELD_CM_NUM_VALUES, chunk.num_values());
    m.i64(FIELD_CM_UNCOMPRESSED, chunk.total_uncompressed_size());
    m.i64(FIELD_CM_COMPRESSED, chunk.total_compressed_size());
    m.i64(FIELD_CM_DATA_OFFSET, chunk.data_page_offset());
    m.opt_i64(FIELD_CM_INDEX_OFFSET, chunk.index_page_offset());
    m.opt_i64(FIELD_CM_DICT_OFFSET, chunk.dictionary_page_offset());
    if let Some(statistics) = chunk.statistics() {
        encode_statistics(&mut m.begin_struct(FIELD_CM_STATISTICS), statistics);
    }
    if let Some(stats) = encoding_stats {
        let mut l = m.begin_list(FIELD_CM_ENCODING_STATS, ElementType::Struct, stats.len());
        for s in stats {
            let mut s_w = l.begin_struct();
            s_w.i32(FIELD_PES_PAGE_TYPE, s.page_type.into());
            s_w.i32(FIELD_PES_ENCODING, s.encoding.into());
            s_w.i32(FIELD_PES_COUNT, s.count);
            s_w.end();
        }
    }
    m.opt_i64(FIELD_CM_BLOOM_FILTER_OFFSET, chunk.bloom_filter_offset());
    m.opt_i32(FIELD_CM_BLOOM_FILTER_LENGTH, chunk.bloom_filter_length());
    let unencoded = chunk.unencoded_byte_array_data_bytes();
    if unencoded.is_some() || histograms.iter().any(Option::is_some) {
        let mut s = m.begin_struct(FIELD_CM_SIZE_STATISTICS);
        s.opt_i64(FIELD_SS_UNENCODED_BYTES, unencoded);
        opt_i64_list(&mut s, FIELD_SS_REP_HISTOGRAM, histograms[0]);
        opt_i64_list(&mut s, FIELD_SS_DEF_HISTOGRAM, histograms[1]);
        s.end();
    }
    if let Some(geo) = geospatial_stats {
        let mut g = m.begin_struct(FIELD_CM_GEOSPATIAL_STATISTICS);
        if let Some(bbox) = geo.bbox() {
            let mut b = g.begin_struct(FIELD_GS_BBOX);
            b.double(FIELD_BBOX_XMIN, bbox.xmin());
            b.double(FIELD_BBOX_XMAX, bbox.xmax());
            b.double(FIELD_BBOX_YMIN, bbox.ymin());
            b.double(FIELD_BBOX_YMAX, bbox.ymax());
            if let Some((zmin, zmax)) = bbox.z_range() {
                b.double(FIELD_BBOX_ZMIN, zmin);
                b.double(FIELD_BBOX_ZMAX, zmax);
            }
            if let Some((mmin, mmax)) = bbox.m_range() {
                b.double(FIELD_BBOX_MMIN, mmin);
                b.double(FIELD_BBOX_MMAX, mmax);
            }
            b.end();
        }
        if let Some(types) = geo.geospatial_types() {
            let mut l = g.begin_list(FIELD_GS_GEOSPATIAL_TYPES, ElementType::I32, types.len());
            for &t in types {
                l.i32(t);
            }
        }
        g.end();
    }
    m.end();

    w.opt_i64(FIELD_CC_OFFSET_INDEX_OFFSET, chunk.offset_index_offset());
    w.opt_i32(FIELD_CC_OFFSET_INDEX_LENGTH, chunk.offset_index_length());
    w.opt_i64(FIELD_CC_COLUMN_INDEX_OFFSET, chunk.column_index_offset());
    w.opt_i32(FIELD_CC_COLUMN_INDEX_LENGTH, chunk.column_index_length());
    w.end();
    Ok(())
}
