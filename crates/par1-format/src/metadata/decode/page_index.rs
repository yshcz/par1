//! The column and offset indexes of the page index.

use std::ops::Range;
use std::sync::Arc;

use super::row_group::fit_histograms;
use super::{DecodeResult, Fields, capacity, invalid, read_i64_list, require};
use crate::errors::{ParquetError, Result};
use crate::metadata::fields::*;
use crate::metadata::{
    ColumnChunkRef, ColumnIndex, OffsetIndex, PageIndexes, PageLocation, ParquetMetaData,
    RowGroupMetaData,
};
use crate::schema::ColumnDescriptor;
use crate::statistics::{cut_to_width, fixed_width};
use crate::thrift::{Decoder, ElementType, FieldType, ThriftError};
use crate::types::{BoundaryOrder, PhysicalType};

/// `PageLocation`: three integers and a stop.
const MIN_PAGE_LOCATION_LEN: usize = 3 * 2 + 1;

/// Decodes a Thrift `ColumnIndex` of a column of `physical_type`, the
/// inverse of [`crate::metadata::encode_column_index`].
///
/// The page minima and maxima of a fixed-width type are cut to its width (a
/// `BOOLEAN` to 0 or 1); those of null pages are ignored.
/// Errors if a value is shorter than its type, the page lists differ in
/// length, or a level histogram list is not a multiple of the pages.
pub fn decode_column_index(buf: &[u8], physical_type: PhysicalType) -> Result<ColumnIndex> {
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
    fn read_raw(r: &mut Decoder<'_>, len: usize) -> DecodeResult<Self> {
        let mut offsets = Vec::with_capacity(capacity(len, r.remaining(), 1) + 1);
        offsets.push(0);
        let mut bytes = Vec::new();
        for _ in 0..len {
            bytes.extend_from_slice(r.binary()?);
            offsets.push(bytes.len());
        }
        Ok(Self { bytes, offsets })
    }

    fn read_fixed<const W: usize, const IS_BOOL: bool>(
        r: &mut Decoder<'_>,
        len: usize,
        null_pages: &[u64],
    ) -> DecodeResult<Self> {
        const {
            assert!(W >= 1);
            assert!(!IS_BOOL || W == 1);
        }
        let stride = W + 1;
        if null_pages.iter().all(|&w| w == 0)
            && let Some(total) = len.checked_mul(stride)
            && r.remaining() >= total
        {
            let slice = &r.as_slice()[..total];
            let mut bytes: Vec<u8> = Vec::with_capacity(len * W);
            let mut offsets: Vec<usize> = Vec::with_capacity(len + 1);
            offsets.push(0);
            let mut offset = 0usize;
            let mut start = 0usize;
            let (dst_chunks, _) = bytes.spare_capacity_mut()[..len * W].as_chunks_mut::<W>();
            for ((chunk, dst), off_slot) in slice
                .chunks_exact(stride)
                .zip(dst_chunks)
                .zip(&mut offsets.spare_capacity_mut()[..len])
            {
                if chunk[0] != W as u8 {
                    break;
                }
                if IS_BOOL {
                    dst[0].write(u8::from(chunk[1] != 0));
                } else {
                    // SAFETY: `chunk` has length `W + 1` from `chunks_exact`,
                    // `dst` holds `W` writable bytes, and `slice` is disjoint
                    // from `bytes`. Using `copy_nonoverlapping` keeps `W` as a
                    // compile-time constant memcpy (one load/store on width
                    // 4/8) instead of a byte-by-byte loop.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            chunk.as_ptr().add(1),
                            dst.as_mut_ptr().cast::<u8>(),
                            W,
                        );
                    }
                }
                offset += W;
                off_slot.write(offset);
                start += 1;
            }
            // SAFETY: The first `start` iterations initialized `start * W`
            // bytes of `bytes` and `start` offsets after `offsets[0]`, within
            // the capacities `len * W` and `len + 1`.
            unsafe {
                bytes.set_len(start * W);
                offsets.set_len(start + 1);
            }
            let _ = r.take(start * stride)?;
            if start == len {
                return Ok(Self { bytes, offsets });
            }
            for i in start..len {
                let v = r.binary()?;
                if null_pages[i / 64] & (1 << (i % 64)) == 0 {
                    let head: &[u8; W] = v
                        .first_chunk::<W>()
                        .ok_or_else(|| invalid("column index value shorter than its type"))?;
                    if IS_BOOL {
                        bytes.push(u8::from(head[0] != 0));
                    } else {
                        bytes.extend_from_slice(head);
                    }
                }
                offsets.push(bytes.len());
            }
            return Ok(Self { bytes, offsets });
        }

        let cap = len.saturating_mul(W).min(r.remaining());
        let mut bytes = Vec::with_capacity(cap);
        let mut offsets = Vec::with_capacity(len + 1);
        offsets.push(0);
        for i in 0..len {
            let v = r.binary()?;
            if null_pages[i / 64] & (1 << (i % 64)) == 0 {
                let head: &[u8; W] = v
                    .first_chunk::<W>()
                    .ok_or_else(|| invalid("column index value shorter than its type"))?;
                if IS_BOOL {
                    bytes.push(u8::from(head[0] != 0));
                } else {
                    bytes.extend_from_slice(head);
                }
            }
            offsets.push(bytes.len());
        }
        Ok(Self { bytes, offsets })
    }

    fn read_varlen(r: &mut Decoder<'_>, len: usize, null_pages: &[u64]) -> DecodeResult<Self> {
        let mut scan = r.clone();
        let mut total = 0usize;
        for i in 0..len {
            let v = scan.binary()?;
            if null_pages[i / 64] & (1 << (i % 64)) == 0 {
                total += v.len();
            }
        }
        let mut bytes = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(len + 1);
        offsets.push(0);
        for i in 0..len {
            let v = r.binary()?;
            if null_pages[i / 64] & (1 << (i % 64)) == 0 {
                bytes.extend_from_slice(v);
            }
            offsets.push(bytes.len());
        }
        Ok(Self { bytes, offsets })
    }

    /// Reads a `list<binary>`, normalizing and pre-reserving in one pass when
    /// `null_pages` is already known and matches `len`. Returns `(values, normalized)`.
    fn read_for_column(
        r: &mut Decoder<'_>,
        null_pages: Option<(&[u64], usize)>,
        t: PhysicalType,
    ) -> DecodeResult<(Self, bool)> {
        let len = r.list_header()?.expect(ElementType::Binary)?;
        let Some((bits, _)) = null_pages.filter(|&(_, n)| n == len) else {
            return Ok((Self::read_raw(r, len)?, false));
        };
        let values = match t {
            PhysicalType::BOOLEAN => Self::read_fixed::<1, true>(r, len, bits)?,
            PhysicalType::INT32 | PhysicalType::FLOAT => {
                Self::read_fixed::<4, false>(r, len, bits)?
            }
            PhysicalType::INT64 | PhysicalType::DOUBLE => {
                Self::read_fixed::<8, false>(r, len, bits)?
            }
            PhysicalType::INT96 => Self::read_fixed::<12, false>(r, len, bits)?,
            PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY => {
                Self::read_varlen(r, len, bits)?
            }
        };
        Ok((values, true))
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn get(&self, i: usize) -> &[u8] {
        &self.bytes[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Cuts the values of non-null pages with [`cut_to_width`] and empties
    /// those of null pages, unless they are already so.
    #[cold]
    fn normalize(self, is_null: impl Fn(usize) -> bool, t: PhysicalType) -> DecodeResult<Self> {
        let width = fixed_width(t);
        let is_bool = t == PhysicalType::BOOLEAN;
        let normal = (0..self.len()).all(|i| {
            let v = self.get(i);
            if is_null(i) {
                v.is_empty()
            } else {
                width.is_none_or(|w| v.len() == w && (!is_bool || v[0] <= 1))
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

fn read_null_pages(r: &mut Decoder<'_>) -> DecodeResult<(usize, Vec<u64>)> {
    let num_pages = r.list_header()?.expect(ElementType::Bool)?;
    let raw = r.take(num_pages)?;
    let mut null_pages = Vec::with_capacity(num_pages.div_ceil(64));
    for chunk in raw.chunks(64) {
        let mut word = 0u64;
        for (bit, &b) in chunk.iter().enumerate() {
            if b > 2 {
                return Err(ThriftError::InvalidBool(b).into());
            }
            word |= u64::from(b == 1) << bit;
        }
        null_pages.push(word);
    }
    Ok((num_pages, null_pages))
}

fn column_index(r: &mut Decoder<'_>, t: PhysicalType) -> DecodeResult<ColumnIndex> {
    const REQUIRED: [&str; 4] = [
        "ColumnIndex.null_pages",
        "ColumnIndex.min_values",
        "ColumnIndex.max_values",
        "ColumnIndex.boundary_order",
    ];
    let mut num_pages = 0;
    let mut null_pages = Vec::new();
    let (mut mins, mut maxs) = (Values::default(), Values::default());
    let (mut mins_ok, mut maxs_ok) = (false, false);
    let mut boundary_order = BoundaryOrder::UNORDERED;
    let (mut null_counts, mut nan_counts) = (None, None);
    let (mut repetition, mut definition) = (None, None);
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_CI_NULL_PAGES, FieldType::List) => {
                (num_pages, null_pages) = read_null_pages(r)?;
                seen |= 1;
            }
            (FIELD_CI_MIN_VALUES, FieldType::List) => {
                let nulls = (seen & 1 != 0).then_some((null_pages.as_slice(), num_pages));
                (mins, mins_ok) = Values::read_for_column(r, nulls, t)?;
                seen |= 2;
            }
            (FIELD_CI_MAX_VALUES, FieldType::List) => {
                let nulls = (seen & 1 != 0).then_some((null_pages.as_slice(), num_pages));
                (maxs, maxs_ok) = Values::read_for_column(r, nulls, t)?;
                seen |= 4;
            }
            (FIELD_CI_BOUNDARY_ORDER, FieldType::I32) => {
                let code = r.i32()?;
                // Without a known order, searching must not assume one.
                boundary_order = BoundaryOrder::from_code(code).unwrap_or(BoundaryOrder::UNORDERED);
                seen |= 8;
            }
            (FIELD_CI_NULL_COUNTS, FieldType::List) => null_counts = Some(read_i64_list(r)?),
            (FIELD_CI_REP_HISTOGRAMS, FieldType::List) => repetition = Some(read_i64_list(r)?),
            (FIELD_CI_DEF_HISTOGRAMS, FieldType::List) => definition = Some(read_i64_list(r)?),
            (FIELD_CI_NAN_COUNTS, FieldType::List) => nan_counts = Some(read_i64_list(r)?),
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
    let mins = if mins_ok {
        mins
    } else {
        mins.normalize(is_null, t)?
    };
    let maxs = if maxs_ok {
        maxs
    } else {
        maxs.normalize(is_null, t)?
    };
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
            (FIELD_OI_PAGE_LOCATIONS, FieldType::List) => {
                index.set_page_locations(read_page_locations(r)?);
                seen |= 1;
            }
            (FIELD_OI_UNENCODED_BYTES, FieldType::List) => {
                index.set_unencoded_byte_array_data_bytes(Some(read_i64_list(r)?));
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &["OffsetIndex.page_locations"])?;
    Ok(index)
}

/// Writes a canonical `PageLocation` directly into `slot` so LLVM avoids
/// returning a padded 24-byte `Option<PageLocation>` through the stack (which
/// triggers store-to-load forwarding stalls on x86_64) and avoids pre-zeroing
/// the output buffer.
#[inline(always)]
fn read_page_location_fast_into(
    r: &mut Decoder<'_>,
    slot: &mut std::mem::MaybeUninit<PageLocation>,
) -> Option<()> {
    if r.byte_opt()? != tag(FIELD_PL_OFFSET, 0, FieldType::I64) {
        return None;
    }
    let offset = r.i64_opt()?;
    if r.byte_opt()? != tag(FIELD_PL_PAGE_SIZE, FIELD_PL_OFFSET, FieldType::I32) {
        return None;
    }
    let compressed_page_size = r.i32_opt()?;
    if r.byte_opt()? != tag(FIELD_PL_FIRST_ROW, FIELD_PL_PAGE_SIZE, FieldType::I64) {
        return None;
    }
    let first_row_index = r.i64_opt()?;
    if r.byte_opt()? != 0x00 {
        return None;
    }
    slot.write(PageLocation::new(
        offset,
        compressed_page_size,
        first_row_index,
    ));
    Some(())
}

fn read_page_locations(r: &mut Decoder<'_>) -> DecodeResult<Vec<PageLocation>> {
    let mut dec = r.clone();
    let len = dec.list_header()?.expect(ElementType::Struct)?;
    let cap = capacity(len, dec.remaining(), MIN_PAGE_LOCATION_LEN);
    if cap == len {
        let mut out = Vec::with_capacity(len);
        for slot in &mut out.spare_capacity_mut()[..len] {
            let saved = dec.clone();
            if read_page_location_fast_into(&mut dec, slot).is_none() {
                dec = saved;
                match read_page_location_slow(&mut dec) {
                    Ok(page) => {
                        slot.write(page);
                    }
                    Err(e) => {
                        *r = dec;
                        return Err(e);
                    }
                }
            }
        }
        // SAFETY: Every slot in `spare_capacity_mut()[..len]` was written
        // above, `out.capacity() >= len`, and `PageLocation` needs no drop on
        // early `Err` return.
        unsafe {
            out.set_len(len);
        }
        *r = dec;
        return Ok(out);
    }
    let mut out = Vec::with_capacity(cap);
    for _ in 0..len {
        let saved = dec.clone();
        let mut slot = std::mem::MaybeUninit::uninit();
        let page = if read_page_location_fast_into(&mut dec, &mut slot).is_some() {
            // SAFETY: `read_page_location_fast_into` returns `Some(())` only
            // after calling `slot.write(...)`.
            unsafe { slot.assume_init() }
        } else {
            dec = saved;
            match read_page_location_slow(&mut dec) {
                Ok(p) => p,
                Err(e) => {
                    *r = dec;
                    return Err(e);
                }
            }
        };
        out.push(page);
    }
    *r = dec;
    Ok(out)
}

#[cold]
#[inline(never)]
fn read_page_location_slow(r: &mut Decoder<'_>) -> DecodeResult<PageLocation> {
    const REQUIRED: [&str; 3] = [
        "PageLocation.offset",
        "PageLocation.compressed_page_size",
        "PageLocation.first_row_index",
    ];
    let mut page = PageLocation::default();
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_PL_OFFSET, FieldType::I64) => {
                page.set_offset(r.i64()?);
                seen |= 1;
            }
            (FIELD_PL_PAGE_SIZE, FieldType::I32) => {
                page.set_compressed_page_size(r.i32()?);
                seen |= 2;
            }
            (FIELD_PL_FIRST_ROW, FieldType::I64) => {
                page.set_first_row_index(r.i64()?);
                seen |= 4;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(page)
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
        _ => Err(ParquetError::general_fmt(format_args!(
            "Invalid {what} location: offset {offset}, length {length}"
        ))),
    }
}

/// The file range of the column index of `chunk`, if it has one. Errors if
/// the offset or the length is negative.
pub fn column_index_range(chunk: ColumnChunkRef<'_>) -> Result<Option<Range<u64>>> {
    index_range(
        chunk.column_index_offset(),
        chunk.column_index_length(),
        "column index",
    )
}

/// The file range of the offset index of `chunk`, if it has one. Errors if
/// the offset or the length is negative.
pub fn offset_index_range(chunk: ColumnChunkRef<'_>) -> Result<Option<Range<u64>>> {
    index_range(
        chunk.offset_index_offset(),
        chunk.offset_index_length(),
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
    let ranges = |range: fn(ColumnChunkRef<'_>) -> Result<Option<Range<u64>>>| {
        row_groups
            .iter()
            .flat_map(RowGroupMetaData::columns)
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
    // Compact in-place heapsort avoids pulling `core::slice::sort` into this
    // cold overlap-check path while preserving `O(n log n)` worst-case bounds.
    let n = all.len();
    if n >= 2 {
        let sift = |slice: &mut [Range<u64>], mut root: usize, end: usize| loop {
            let mut child = root * 2 + 1;
            if child >= end {
                break;
            }
            if child + 1 < end && slice[child].start < slice[child + 1].start {
                child += 1;
            }
            if slice[root].start >= slice[child].start {
                break;
            }
            slice.swap(root, child);
            root = child;
        };
        for start in (0..n / 2).rev() {
            sift(&mut all, start, n);
        }
        for end in (1..n).rev() {
            all.swap(0, end);
            sift(&mut all, 0, end);
        }
    }
    match all.windows(2).find(|pair| pair[1].start < pair[0].end) {
        Some(pair) => Err(ParquetError::general_fmt(format_args!(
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
        if row_group.num_columns() != num_columns {
            return Err(ParquetError::general_fmt(format_args!(
                "Row group {rg} has {} columns, the schema {num_columns} columns",
                row_group.num_columns()
            )));
        }
    }
    let total = metadata.row_groups.len().saturating_mul(num_columns);
    let mut column_indexes = Vec::with_capacity(total);
    let mut offset_indexes = Vec::with_capacity(total);
    let outside = |rg: usize, col: usize, what: &str, range: &Range<u64>| {
        ParquetError::eof_fmt(format_args!(
            "The {what} of row group {rg}, column {col} at {range:?} is not in the {} bytes at offset {buf_offset}",
            buf.len()
        ))
    };

    for (rg, row_group) in metadata.row_groups.iter().enumerate() {
        for (col, (chunk, leaf)) in row_group.columns().zip(leaves).enumerate() {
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
