//! Thrift serialization of the footer and the page index.

use super::{
    ColumnChunkMetaData, ColumnIndex, FileMetaData, KeyValue, OffsetIndex, RowGroupMetaData,
};
use crate::errors::{ParquetError, Result};
use crate::page_header::PageStatistics;
use crate::schema::{ColumnDescriptor, SchemaElement};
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
    ParquetError::General(message)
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
        let mut l = w.begin_list(1, ElementType::Bool, pages);
        for page in 0..pages {
            l.bool(index.is_null_page(page));
        }
    }
    {
        let mut l = w.begin_list(2, ElementType::Binary, pages);
        for page in 0..pages {
            l.binary(index.min_value(page).unwrap_or(&[]));
        }
    }
    {
        let mut l = w.begin_list(3, ElementType::Binary, pages);
        for page in 0..pages {
            l.binary(index.max_value(page).unwrap_or(&[]));
        }
    }
    w.i32(4, index.boundary_order.into());
    opt_i64_list(&mut w, 5, index.null_counts());
    opt_i64_list(&mut w, 6, index.repetition_level_histograms());
    opt_i64_list(&mut w, 7, index.definition_level_histograms());
    opt_i64_list(&mut w, 8, index.nan_counts());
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
        let mut l = w.begin_list(1, ElementType::Struct, pages);
        for page in index.page_locations() {
            let mut s = l.begin_struct();
            s.i64(1, page.offset());
            s.i32(2, page.compressed_page_size());
            s.i64(3, page.first_row_index());
            s.end();
        }
    }
    opt_i64_list(&mut w, 2, unencoded);
    w.end();
    Ok(())
}

/// Appends the Thrift `FileMetaData` of `metadata` and `row_groups` to `out`.
///
/// The schema list comes from `metadata.schema_descr`, and each column
/// chunk's type and path from its leaf; `write_path_in_schema` decides
/// whether `ColumnMetaData.path_in_schema` is written (as the
/// `WriterProperties` option). `num_rows` and `column_orders` are written
/// verbatim from `metadata` (callers typically pass the sum of row-group row
/// counts and [`FileMetaData::column_orders_for`] the schema).
///
/// Errors, leaving `out` unchanged, if a row group does not have one chunk
/// per leaf column, a converted type, logical type, edge interpolation
/// algorithm or column order cannot be written (a value read from a file
/// that this crate does not know), or a list holds more than `i32::MAX`
/// elements.
pub fn encode_file_metadata(
    out: &mut Vec<u8>,
    metadata: &FileMetaData,
    row_groups: &[RowGroupMetaData],
    write_path_in_schema: bool,
) -> Result<()> {
    atomically(out, |out| {
        write_file_metadata_struct(out, metadata, row_groups, write_path_in_schema)
    })
}

/// Appends the footer to `out`: the Thrift `FileMetaData` (see
/// [`encode_file_metadata`]), its length as a little-endian `u32`, and
/// [`PARQUET_MAGIC`].
pub fn encode_footer(
    out: &mut Vec<u8>,
    metadata: &FileMetaData,
    row_groups: &[RowGroupMetaData],
    write_path_in_schema: bool,
) -> Result<()> {
    atomically(out, |out| {
        let start = out.len();
        write_file_metadata_struct(out, metadata, row_groups, write_path_in_schema)?;
        let len = u32::try_from(out.len() - start)
            .map_err(|_| general(format!("footer of {} bytes", out.len() - start)))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(PARQUET_MAGIC);
        Ok(())
    })
}

fn write_file_metadata_struct(
    out: &mut Vec<u8>,
    metadata: &FileMetaData,
    row_groups: &[RowGroupMetaData],
    write_path_in_schema: bool,
) -> Result<()> {
    let schema = &metadata.schema_descr;

    let mut w = StructEncoder::new(out);
    w.i32(1, metadata.version);
    {
        let len = list_len(schema.num_schema_elements(), "schema elements")?;
        let mut l = w.begin_list(2, ElementType::Struct, len);
        for element in schema.schema_elements() {
            write_schema_element(&mut l, &element)?;
        }
    }
    w.i64(3, metadata.num_rows);
    {
        let len = list_len(row_groups.len(), "row groups")?;
        // Ordinals are written only when every row group index fits in an i16.
        let write_ordinal = i16::try_from(len).is_ok();
        let mut l = w.begin_list(4, ElementType::Struct, len);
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
    if let Some(kv) = &metadata.key_value_metadata {
        write_key_values(&mut w, 5, kv)?;
    }
    w.opt_string(6, metadata.created_by.as_deref());
    if let Some(orders) = &metadata.column_orders {
        let len = list_len(orders.len(), "column orders")?;
        let mut l = w.begin_list(7, ElementType::Struct, len);
        for order in orders {
            let id = match order {
                ColumnOrder::TYPE_DEFINED_ORDER(_) => 1,
                ColumnOrder::IEEE_754_TOTAL_ORDER => 2,
                ColumnOrder::INT96_TIMESTAMP_ORDER => 3,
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
        s.string(1, &pair.key);
        s.opt_string(2, pair.value.as_deref());
        s.end();
    }
    Ok(())
}

fn write_schema_element(l: &mut ListEncoder<'_>, e: &SchemaElement<'_>) -> Result<()> {
    let mut w = l.begin_struct();
    w.opt_i32(1, e.physical_type.map(i32::from));
    w.opt_i32(2, e.type_length);
    w.opt_i32(3, e.repetition.map(i32::from));
    w.string(4, e.name);
    w.opt_i32(5, e.num_children);
    w.opt_i32(6, e.converted_type.map(converted_type_code).transpose()?);
    w.opt_i32(7, e.scale);
    w.opt_i32(8, e.precision);
    w.opt_i32(9, e.field_id);
    if let Some(logical_type) = &e.logical_type {
        let mut u = w.begin_struct(10);
        write_logical_type(&mut u, logical_type)?;
        u.end();
    }
    w.end();
    Ok(())
}

/// Writes the member of the `LogicalType` union; the caller ends the union.
fn write_logical_type(u: &mut StructEncoder<'_>, t: &LogicalType) -> Result<()> {
    match t {
        LogicalType::String => u.empty_struct(1),
        LogicalType::Map => u.empty_struct(2),
        LogicalType::List => u.empty_struct(3),
        LogicalType::Enum => u.empty_struct(4),
        LogicalType::Decimal(d) => {
            let mut s = u.begin_struct(5);
            s.i32(1, d.scale);
            s.i32(2, d.precision);
            s.end();
        }
        LogicalType::Date => u.empty_struct(6),
        LogicalType::Time(t) => write_time(u, 7, t.is_adjusted_to_utc, t.unit),
        LogicalType::Timestamp(t) => write_time(u, 8, t.is_adjusted_to_utc, t.unit),
        LogicalType::Integer(i) => {
            let mut s = u.begin_struct(10);
            s.i8(1, i.bit_width);
            s.bool(2, i.is_signed);
            s.end();
        }
        LogicalType::Unknown => u.empty_struct(11),
        LogicalType::Json => u.empty_struct(12),
        LogicalType::Bson => u.empty_struct(13),
        LogicalType::Uuid => u.empty_struct(14),
        LogicalType::Float16 => u.empty_struct(15),
        LogicalType::Variant(v) => {
            let mut s = u.begin_struct(16);
            if let Some(version) = v.specification_version {
                s.i8(1, version);
            }
            s.end();
        }
        LogicalType::Geometry(g) => {
            let mut s = u.begin_struct(17);
            s.opt_string(1, g.crs.as_deref());
            s.end();
        }
        LogicalType::Geography(g) => {
            let mut s = u.begin_struct(18);
            s.opt_string(1, g.crs.as_deref());
            s.opt_i32(2, g.algorithm.map(algorithm_code).transpose()?);
            s.end();
        }
        LogicalType::File => u.empty_struct(19),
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
    s.bool(1, is_adjusted_to_utc);
    let mut unit_union = s.begin_struct(2);
    unit_union.empty_struct(match unit {
        TimeUnit::MILLIS => 1,
        TimeUnit::MICROS => 2,
        TimeUnit::NANOS => 3,
    });
    unit_union.end();
    s.end();
}

fn write_row_group(
    l: &mut ListEncoder<'_>,
    row_group: &RowGroupMetaData,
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
        let mut columns = w.begin_list(1, ElementType::Struct, leaves.len());
        for (chunk, leaf) in row_group.columns().zip(leaves) {
            write_column_chunk(&mut columns, chunk, leaf, write_path_in_schema)?;
        }
    }
    w.i64(2, row_group.total_byte_size());
    w.i64(3, row_group.num_rows());
    if let Some(sorting) = row_group.sorting_columns() {
        let len = list_len(sorting.len(), "sorting columns")?;
        let mut l = w.begin_list(4, ElementType::Struct, len);
        for column in sorting {
            let mut s = l.begin_struct();
            s.i32(1, column.column_idx());
            s.bool(2, column.descending());
            s.bool(3, column.nulls_first());
            s.end();
        }
    }
    w.opt_i64(5, row_group.file_offset());
    w.i64(6, row_group.compressed_size());
    if write_ordinal {
        w.opt_i16(7, row_group.ordinal());
    }
    w.end();
    Ok(())
}

fn write_column_chunk(
    l: &mut ListEncoder<'_>,
    chunk: &ColumnChunkMetaData,
    leaf: &ColumnDescriptor,
    write_path_in_schema: bool,
) -> Result<()> {
    let encoding_stats = chunk.encoding_stats();
    list_len(encoding_stats.map_or(0, <[_]>::len), "page encoding stats")?;
    let histograms = [
        chunk
            .repetition_level_histogram()
            .map(super::LevelHistogram::values),
        chunk
            .definition_level_histogram()
            .map(super::LevelHistogram::values),
    ];
    for h in histograms {
        list_len(h.map_or(0, <[_]>::len), "histogram levels")?;
    }

    let mut w = l.begin_struct();
    w.opt_string(1, chunk.file_path());
    w.i64(2, chunk.file_offset());

    let mut m = w.begin_struct(3);
    m.i32(1, leaf.physical_type().into());
    {
        let mut l = m.begin_list(2, ElementType::I32, chunk.encodings().count());
        for encoding in chunk.encodings() {
            l.i32(encoding.into());
        }
    }
    if write_path_in_schema {
        let parts = leaf.path().parts();
        let mut l = m.begin_list(3, ElementType::Binary, parts.len());
        for part in parts {
            l.string(part);
        }
    }
    m.i32(4, chunk.compression().into());
    m.i64(5, chunk.num_values());
    m.i64(6, chunk.total_uncompressed_size());
    m.i64(7, chunk.total_compressed_size());
    m.i64(9, chunk.data_page_offset());
    m.opt_i64(10, chunk.index_page_offset());
    m.opt_i64(11, chunk.dictionary_page_offset());
    if let Some(statistics) = chunk.statistics() {
        encode_statistics(&mut m.begin_struct(12), statistics);
    }
    if let Some(stats) = encoding_stats {
        let mut l = m.begin_list(13, ElementType::Struct, stats.len());
        for s in stats {
            let mut s_w = l.begin_struct();
            s_w.i32(1, s.page_type.into());
            s_w.i32(2, s.encoding.into());
            s_w.i32(3, s.count);
            s_w.end();
        }
    }
    m.opt_i64(14, chunk.bloom_filter_offset());
    m.opt_i32(15, chunk.bloom_filter_length());
    let unencoded = chunk.unencoded_byte_array_data_bytes();
    if unencoded.is_some() || histograms.iter().any(Option::is_some) {
        let mut s = m.begin_struct(16);
        s.opt_i64(1, unencoded);
        opt_i64_list(&mut s, 2, histograms[0]);
        opt_i64_list(&mut s, 3, histograms[1]);
        s.end();
    }
    m.end();

    w.opt_i64(4, chunk.offset_index_offset());
    w.opt_i32(5, chunk.offset_index_length());
    w.opt_i64(6, chunk.column_index_offset());
    w.opt_i32(7, chunk.column_index_length());
    w.end();
    Ok(())
}
