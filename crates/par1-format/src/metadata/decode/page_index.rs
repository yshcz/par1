//! The column and offset indexes of the page index.

use std::ops::Range;
use std::sync::Arc;

use super::row_group::fit_histograms;
use super::{
    DecodeResult, Fields, capacity, from_code, invalid, read_i64_list, read_list, require,
};
use crate::errors::{ParquetError, Result};
use crate::metadata::{
    ColumnChunkMetaData, ColumnIndex, OffsetIndex, PageIndexes, PageLocation, ParquetMetaData,
    RowGroupMetaData,
};
use crate::schema::ColumnDescriptor;
use crate::statistics::{cut_to_width, fixed_width};
use crate::thrift::{Decoder, ElementType, FieldType};
use crate::types::{BoundaryOrder, Type};

/// `PageLocation`: three integers and a stop.
const MIN_PAGE_LOCATION_LEN: usize = 3 * 2 + 1;

/// Decodes a Thrift `ColumnIndex` of a column of `physical_type`, the
/// inverse of [`crate::metadata::encode_column_index`].
///
/// The page minima and maxima of a fixed-width type are cut to its width (a
/// `BOOLEAN` to 0 or 1); those of null pages are ignored.
/// Errors if a value is shorter than its type, the page lists differ in
/// length, or a level histogram list is not a multiple of the pages.
pub fn decode_column_index(buf: &[u8], physical_type: Type) -> Result<ColumnIndex> {
    column_index(&mut Decoder::new(buf), physical_type)
        .map_err(|e| e.into_parquet(format_args!("Column index")))
}

/// [`decode_column_index`] of the column index of the leaf `leaf`: its level
/// histograms are also checked against the levels of the leaf, as
/// [`decode_page_indexes`] checks them, and a histogram list whose length is
/// not one per level and page is dropped.
pub fn decode_leaf_column_index(buf: &[u8], leaf: &ColumnDescriptor) -> Result<ColumnIndex> {
    let mut index = decode_column_index(buf, leaf.physical_type())?;
    fit_histograms(&mut index, leaf);
    Ok(index)
}

/// The values of a `list<binary>`, in one buffer.
#[derive(Default)]
struct Values {
    bytes: Vec<u8>,
    /// One more than the values.
    offsets: Vec<usize>,
}

impl Values {
    fn read(r: &mut Decoder<'_>) -> DecodeResult<Self> {
        let len = r.list_header()?.expect(ElementType::Binary)?;
        let mut offsets = Vec::with_capacity(capacity(len, r.remaining(), 1) + 1);
        offsets.push(0);
        let mut bytes = Vec::new();
        for _ in 0..len {
            bytes.extend_from_slice(r.binary()?);
            offsets.push(bytes.len());
        }
        Ok(Self { bytes, offsets })
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn get(&self, i: usize) -> &[u8] {
        &self.bytes[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Cuts the values of non-null pages with [`cut_to_width`] and empties
    /// those of null pages, unless they are already so.
    fn normalize(self, is_null: impl Fn(usize) -> bool, t: Type) -> DecodeResult<Self> {
        let byte_array = fixed_width(t).is_none();
        let normal = (0..self.len()).all(|i| {
            let v = self.get(i);
            if is_null(i) {
                v.is_empty()
            } else {
                byte_array || cut_to_width(v, t) == Some(v)
            }
        });
        if normal {
            return Ok(self);
        }

        let mut out = Self {
            bytes: Vec::with_capacity(self.bytes.len()),
            offsets: Vec::with_capacity(self.offsets.len()),
        };
        out.offsets.push(0);
        for i in 0..self.len() {
            if !is_null(i) {
                let v = cut_to_width(self.get(i), t)
                    .ok_or_else(|| invalid("column index value shorter than its type"))?;
                out.bytes.extend_from_slice(v);
            }
            out.offsets.push(out.bytes.len());
        }
        Ok(out)
    }
}

fn column_index(r: &mut Decoder<'_>, t: Type) -> DecodeResult<ColumnIndex> {
    const REQUIRED: [&str; 4] = [
        "ColumnIndex.null_pages",
        "ColumnIndex.min_values",
        "ColumnIndex.max_values",
        "ColumnIndex.boundary_order",
    ];
    let mut num_pages = 0;
    let mut null_pages = Vec::new();
    let (mut mins, mut maxs) = (Values::default(), Values::default());
    let mut boundary_order = BoundaryOrder::UNORDERED;
    let (mut null_counts, mut nan_counts) = (None, None);
    let (mut repetition, mut definition) = (None, None);
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::List) => {
                num_pages = r.list_header()?.expect(ElementType::Bool)?;
                null_pages = vec![0u64; num_pages.div_ceil(64)];
                for i in 0..num_pages {
                    if r.bool()? {
                        null_pages[i / 64] |= 1 << (i % 64);
                    }
                }
                seen |= 1;
            }
            (2, FieldType::List) => {
                mins = Values::read(r)?;
                seen |= 2;
            }
            (3, FieldType::List) => {
                maxs = Values::read(r)?;
                seen |= 4;
            }
            (4, FieldType::I32) => {
                let code = r.i32()?;
                // Without a known order, searching must not assume one.
                boundary_order =
                    from_code(BoundaryOrder::VARIANTS, code).unwrap_or(BoundaryOrder::UNORDERED);
                seen |= 8;
            }
            (5, FieldType::List) => null_counts = Some(read_i64_list(r)?),
            (6, FieldType::List) => repetition = Some(read_i64_list(r)?),
            (7, FieldType::List) => definition = Some(read_i64_list(r)?),
            (8, FieldType::List) => nan_counts = Some(read_i64_list(r)?),
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;

    let per_page = |list: &Option<Vec<i64>>| list.as_ref().is_none_or(|l| l.len() == num_pages);
    if mins.len() != num_pages
        || maxs.len() != num_pages
        || !per_page(&null_counts)
        || !per_page(&nan_counts)
    {
        return Err(invalid("column index lists differ in length"));
    }
    for histograms in [&repetition, &definition].into_iter().flatten() {
        if num_pages != 0 && !histograms.len().is_multiple_of(num_pages) {
            return Err(invalid(
                "column index level histograms are not a multiple of the pages",
            ));
        }
    }

    let is_null = |i: usize| null_pages[i / 64] & (1 << (i % 64)) != 0;
    let mins = mins.normalize(is_null, t)?;
    let maxs = maxs.normalize(is_null, t)?;
    Ok(ColumnIndex {
        num_pages,
        null_pages,
        min_bytes: mins.bytes,
        min_offsets: mins.offsets,
        max_bytes: maxs.bytes,
        max_offsets: maxs.offsets,
        boundary_order,
        null_counts,
        nan_counts,
        repetition_level_histograms: repetition,
        definition_level_histograms: definition,
    })
}

/// Decodes a Thrift `OffsetIndex`, the inverse of
/// [`crate::metadata::encode_offset_index`].
pub fn decode_offset_index(buf: &[u8]) -> Result<OffsetIndex> {
    offset_index(&mut Decoder::new(buf)).map_err(|e| e.into_parquet(format_args!("Offset index")))
}

fn offset_index(r: &mut Decoder<'_>) -> DecodeResult<OffsetIndex> {
    let mut index = OffsetIndex::default();
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::List) => {
                index.set_page_locations(read_list(
                    r,
                    ElementType::Struct,
                    MIN_PAGE_LOCATION_LEN,
                    read_page_location,
                )?);
                seen |= 1;
            }
            (2, FieldType::List) => {
                index.set_unencoded_byte_array_data_bytes(Some(read_i64_list(r)?));
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &["OffsetIndex.page_locations"])?;
    Ok(index)
}

fn read_page_location(r: &mut Decoder<'_>) -> DecodeResult<PageLocation> {
    const REQUIRED: [&str; 3] = [
        "PageLocation.offset",
        "PageLocation.compressed_page_size",
        "PageLocation.first_row_index",
    ];
    let (mut offset, mut compressed_page_size, mut first_row_index) = (0, 0, 0);
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I64) => {
                offset = r.i64()?;
                seen |= 1;
            }
            (2, FieldType::I32) => {
                compressed_page_size = r.i32()?;
                seen |= 2;
            }
            (3, FieldType::I64) => {
                first_row_index = r.i64()?;
                seen |= 4;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(PageLocation::new(
        offset,
        compressed_page_size,
        first_row_index,
    ))
}

/// The file range of an index from its offset and length: `None` unless
/// both are set; an error if either is negative.
fn index_range(offset: Option<i64>, length: Option<i32>, what: &str) -> Result<Option<Range<u64>>> {
    let (Some(offset), Some(length)) = (offset, length) else {
        return Ok(None);
    };
    match (u64::try_from(offset), u64::try_from(length)) {
        // Below 2^63 + 2^31: no overflow.
        (Ok(start), Ok(len)) => Ok(Some(start..start + len)),
        _ => Err(ParquetError::General(format!(
            "Invalid {what} location: offset {offset}, length {length}"
        ))),
    }
}

/// The file range of the column index of `chunk`, if it has one. Errors if
/// the offset or the length is negative.
pub fn column_index_range(chunk: &ColumnChunkMetaData) -> Result<Option<Range<u64>>> {
    index_range(
        chunk.column_index_offset,
        chunk.column_index_length,
        "column index",
    )
}

/// The file range of the offset index of `chunk`, if it has one. Errors if
/// the offset or the length is negative.
pub fn offset_index_range(chunk: &ColumnChunkMetaData) -> Result<Option<Range<u64>>> {
    index_range(
        chunk.offset_index_offset,
        chunk.offset_index_length,
        "offset index",
    )
}

/// The bytes of the file range `range` in `buf`, which holds the file from
/// offset `buf_offset`.
fn slice_at<'a>(buf: &'a [u8], buf_offset: u64, range: &Range<u64>) -> Option<&'a [u8]> {
    let start = usize::try_from(range.start.checked_sub(buf_offset)?).ok()?;
    let end = usize::try_from(range.end.checked_sub(buf_offset)?).ok()?;
    buf.get(start..end)
}

/// Errors if two index ranges of `row_groups` overlap. A writer writes each
/// index once; decoding indexes that share bytes would decode them again
/// for every chunk that names them, work that the input does not bound.
///
/// Writers lay the column indexes out in the order of the chunks, and the
/// offset indexes too, which one pass over both checks; other layouts are
/// sorted.
fn check_disjoint_indexes(row_groups: &[RowGroupMetaData]) -> Result<()> {
    let ranges = |range: fn(&ColumnChunkMetaData) -> Result<Option<Range<u64>>>| {
        row_groups
            .iter()
            .flat_map(|rg| &rg.columns)
            // A negative location is reported when it is decoded.
            .filter_map(move |c| range(c).ok().flatten())
    };
    let mut column = ranges(column_index_range).peekable();
    let mut offset = ranges(offset_index_range).peekable();
    let mut end = 0;
    let in_order = std::iter::from_fn(|| match (column.peek(), offset.peek()) {
        (Some(c), Some(o)) if o.start < c.start => offset.next(),
        (Some(_), _) => column.next(),
        (None, _) => offset.next(),
    })
    .all(|range| {
        let after = range.start >= end;
        end = range.end;
        after
    });
    if in_order {
        return Ok(());
    }

    let mut all: Vec<_> = ranges(column_index_range)
        .chain(ranges(offset_index_range))
        .collect();
    all.sort_unstable_by_key(|range| range.start);
    match all.windows(2).find(|pair| pair[1].start < pair[0].end) {
        Some(pair) => Err(ParquetError::General(format!(
            "The page indexes at {:?} and {:?} overlap",
            pair[0], pair[1]
        ))),
        None => Ok(()),
    }
}

/// Decodes the column and offset indexes of every chunk of `metadata` from
/// `buf`, the bytes of the file from offset `buf_offset`, and sets
/// [`ParquetMetaData::column_index`] and [`ParquetMetaData::offset_index`]
/// (each `None` if no chunk has one).
///
/// Errors if two indexes overlap (of any kind), or an index is not
/// entirely in `buf` or does not decode. A level histogram list of a column
/// index whose length is not the number of levels of its leaf times the
/// pages is dropped.
pub fn decode_page_indexes(
    metadata: &mut ParquetMetaData,
    buf: &[u8],
    buf_offset: u64,
) -> Result<()> {
    check_disjoint_indexes(&metadata.row_groups)?;
    let leaves = metadata.file_metadata.schema_descr.columns();
    let num_columns = leaves.len();
    for (rg, row_group) in metadata.row_groups.iter().enumerate() {
        if row_group.columns.len() != num_columns {
            return Err(ParquetError::General(format!(
                "Row group {rg} has {} columns, the schema {num_columns} columns",
                row_group.columns.len()
            )));
        }
    }
    let total = metadata.row_groups.len().saturating_mul(num_columns);
    let mut column_indexes = Vec::with_capacity(total);
    let mut offset_indexes = Vec::with_capacity(total);
    let outside = |rg: usize, col: usize, what: &str, range: &Range<u64>| {
        ParquetError::EOF(format!(
            "The {what} of row group {rg}, column {col} at {range:?} is not in the {} bytes at offset {buf_offset}",
            buf.len()
        ))
    };

    for (rg, row_group) in metadata.row_groups.iter().enumerate() {
        for (col, (chunk, leaf)) in row_group.columns.iter().zip(leaves).enumerate() {
            let column_index = match column_index_range(chunk)? {
                Some(range) => {
                    let bytes = slice_at(buf, buf_offset, &range)
                        .ok_or_else(|| outside(rg, col, "column index", &range))?;
                    let index = column_index(&mut Decoder::new(bytes), leaf.physical_type());
                    let mut index = index.map_err(|e| {
                        e.into_parquet(format_args!("Column index of row group {rg}, column {col}"))
                    })?;
                    fit_histograms(&mut index, leaf);
                    Some(index)
                }
                None => None,
            };
            let offset_index = match offset_index_range(chunk)? {
                Some(range) => {
                    let bytes = slice_at(buf, buf_offset, &range)
                        .ok_or_else(|| outside(rg, col, "offset index", &range))?;
                    let index = offset_index(&mut Decoder::new(bytes));
                    Some(index.map_err(|e| {
                        e.into_parquet(format_args!("Offset index of row group {rg}, column {col}"))
                    })?)
                }
                None => None,
            };
            column_indexes.push(column_index);
            offset_indexes.push(offset_index);
        }
    }

    metadata.column_index = PageIndexes::from_flat(num_columns, column_indexes).map(Arc::new);
    metadata.offset_index = PageIndexes::from_flat(num_columns, offset_indexes).map(Arc::new);
    Ok(())
}
