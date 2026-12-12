//! Fast, safe skipping of Thrift-encoded Parquet `ColumnChunk` and `RowGroup`
//! structs without allocating or decoding unprojected fields.
//!
//! Thrift Compact Protocol encodes every `RowGroup.columns` entry back-to-back
//! with variable-length varints and no column offset table. Reading a file
//! summary ([`decode_file_summary`](super::decode_file_summary)) or slicing
//! deferred row groups (when `row_groups` precedes `schema`) must still locate
//! the byte end of every skipped `ColumnChunk`.
//!
//! This module replaces the generic 14-way [`Decoder::skip`] switch with a
//! straight-line canonical ascending short-delta cascade (`#![forbid(unsafe_code)]`,
//! zero platform intrinsics, zero heap allocation). Any non-canonical order,
//! unknown field, long field header, or error rewinds the cursor and delegates
//! to [`Decoder::skip`] with the explicit remaining depth budget so byte
//! boundaries and [`ThriftError`] variants match exactly.

#![forbid(unsafe_code)]

use super::row_group::{
    skip_encoding_stats_canonical, skip_size_statistics_canonical, skip_statistics_canonical,
};
use crate::thrift::{Decoder, ElementType, FieldType, MAX_SKIP_DEPTH, ThriftError, ThriftResult};

/// Minimum remaining container depth needed by the canonical straight-line
/// `ColumnChunk` skipper (`ColumnChunk -> ColumnMetaData -> encoding_stats
/// list -> PageEncodingStats`).
const MIN_CANONICAL_DEPTH: u8 = 4;

/// Attempts to skip a canonical ascending short-delta `ColumnChunk` struct
/// without touching the generic recursive Thrift skipper.
///
/// Field ordering checked (every optional field may be omitted):
///
/// ```text
/// ColumnChunk
///   [1] file_path                binary
///   [2] file_offset              i64
///    3  meta_data                struct (ColumnMetaData)
///         1  type                  i32
///         2  encodings             list<i32>
///        [3] path_in_schema        list<binary>
///         4  codec                 i32
///         5  num_values            i64
///         6  total_uncompressed    i64
///         7  total_compressed      i64
///         9  data_page_offset      i64        (field 8 key_value_metadata absent)
///       [10] index_page_offset     i64
///       [11] dictionary_page_off   i64
///       [12] statistics            struct     (fields 1..=9 ascending)
///       [13] encoding_stats        list<PageEncodingStats>
///       [14] bloom_filter_offset   i64
///       [15] bloom_filter_length   i32
///       [16] size_statistics       struct     (fields 1..=3 ascending)
///        stop (0x00)
///   [4] offset_index_offset      i64
///   [5] offset_index_length      i32
///   [6] column_index_offset      i64
///   [7] column_index_length      i32
///   stop (0x00)
/// ```
///
/// Returns `None` on any out-of-order field, unknown field, long header,
/// encrypted chunk, EOF, or overflow; the caller must rewind `r`.
#[inline(always)]
fn try_skip_column_chunk_straight(r: &mut Decoder<'_>) -> Option<()> {
    let mut b = r.byte_opt()?;
    let mut last = 0u8;
    // Field 1: optional file_path (binary).
    if b == 0x18 {
        r.binary_opt()?;
        last = 1;
        b = r.byte_opt()?;
    }
    // Field 2: optional file_offset (i64, deprecated-optional in the spec).
    if b == ((2 - last) << 4) | 6 {
        r.skip_varint_opt()?;
        last = 2;
        b = r.byte_opt()?;
    }
    // Field 3: meta_data (struct).
    if b != ((3 - last) << 4) | 0x0c {
        return None;
    }

    // ColumnMetaData required prefix: fields 1, 2, [3], 4, 5, 6, 7, 9.
    if r.byte_opt()? != 0x15 {
        return None;
    }
    r.skip_varint_opt()?; // 1: type
    if r.byte_opt()? != 0x19 {
        return None;
    }
    r.skip_varint_list_canonical(5)?; // 2: encodings (list<i32>)

    b = r.byte_opt()?;
    if b == 0x19 {
        r.skip_binary_list_canonical()?; // 3: path_in_schema
        if r.byte_opt()? != 0x15 {
            return None;
        }
    } else if b != 0x25 {
        return None;
    }
    r.skip_varint_opt()?; // 4: codec

    if r.byte_opt()? != 0x16 {
        return None;
    }
    r.skip_varint_opt()?; // 5: num_values
    if r.byte_opt()? != 0x16 {
        return None;
    }
    r.skip_varint_opt()?; // 6: total_uncompressed_size
    if r.byte_opt()? != 0x16 {
        return None;
    }
    r.skip_varint_opt()?; // 7: total_compressed_size
    if r.byte_opt()? != 0x26 {
        return None;
    }
    r.skip_varint_opt()?; // 9: data_page_offset (field 8 absent)

    // Linear ascending cascade for optional ColumnMetaData fields 10..=16
    // avoids an indirect jump table on every optional field.
    b = r.byte_opt()?;
    if b != 0 {
        let mut ml = 9u8;
        if b == 0x16 {
            r.skip_varint_opt()?; // 10: index_page_offset
            ml = 10;
            b = r.byte_opt()?;
        }
        if b == ((11 - ml) << 4) | 6 {
            r.skip_varint_opt()?; // 11: dictionary_page_offset
            ml = 11;
            b = r.byte_opt()?;
        }
        if b == ((12 - ml) << 4) | 0x0c {
            skip_statistics_canonical(r)?; // 12: statistics
            ml = 12;
            b = r.byte_opt()?;
        }
        if b == ((13 - ml) << 4) | 9 {
            skip_encoding_stats_canonical(r)?; // 13: encoding_stats
            ml = 13;
            b = r.byte_opt()?;
        }
        if b == ((14 - ml) << 4) | 6 {
            r.skip_varint_opt()?; // 14: bloom_filter_offset
            ml = 14;
            b = r.byte_opt()?;
        }
        if b == ((15 - ml) << 4) | 5 {
            r.skip_varint_opt()?; // 15: bloom_filter_length
            ml = 15;
            b = r.byte_opt()?;
        }
        if b == ((16 - ml) << 4) | 0x0c {
            skip_size_statistics_canonical(r)?; // 16: size_statistics
            b = r.byte_opt()?;
        }
        if b != 0 {
            return None;
        }
    }

    // Optional ColumnChunk tail fields 4..=7 (page index locations).
    b = r.byte_opt()?;
    if b == 0 {
        return Some(());
    }
    last = 3;
    if b == 0x16 {
        r.skip_varint_opt()?; // 4: offset_index_offset
        last = 4;
        b = r.byte_opt()?;
    }
    if b == ((5 - last) << 4) | 5 {
        r.skip_varint_opt()?; // 5: offset_index_length
        last = 5;
        b = r.byte_opt()?;
    }
    if b == ((6 - last) << 4) | 6 {
        r.skip_varint_opt()?; // 6: column_index_offset
        last = 6;
        b = r.byte_opt()?;
    }
    if b == ((7 - last) << 4) | 5 {
        r.skip_varint_opt()?; // 7: column_index_length
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

#[inline(always)]
fn skip_column_chunk_straight_depth(r: &mut Decoder<'_>, depth: u8) -> ThriftResult<()> {
    if depth >= MIN_CANONICAL_DEPTH {
        let mut local = Decoder::new(r.as_slice());
        if try_skip_column_chunk_straight(&mut local).is_some() {
            *r = local;
            return Ok(());
        }
    }
    skip_column_chunk_fallback(r, depth)
}

#[cold]
#[inline(never)]
fn skip_column_chunk_fallback(r: &mut Decoder<'_>, depth: u8) -> ThriftResult<()> {
    r.skip_struct_depth(depth)
}

/// Skips a single Thrift `ColumnChunk` struct using the stateless
/// straight-line schema path, falling back to [`Decoder::skip`] for
/// non-canonical layouts or errors.
///
/// Consumes the exact same bytes and reports the same [`ThriftError`]
/// conditions (EOF, invalid types, 10-byte varint overflow, and
/// [`MAX_SKIP_DEPTH`]) as `decoder.skip(FieldType::Struct)`.
#[inline]
pub fn skip_column_chunk(decoder: &mut Decoder<'_>) -> ThriftResult<()> {
    skip_column_chunk_straight_depth(decoder, MAX_SKIP_DEPTH)
}

/// Skips Thrift `ColumnChunk` and `RowGroup` structs in wide Parquet footers
/// using pure safe Rust (`#![forbid(unsafe_code)]`, zero platform intrinsics,
/// zero heap allocation).
#[derive(Debug, Clone, Default)]
pub struct ColumnChunkSkipper;

impl ColumnChunkSkipper {
    /// Creates a skipper that walks canonical `ColumnChunk` fields through the
    /// straight-line cascade and falls back to [`Decoder::skip`] otherwise.
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Skips a single `ColumnChunk` struct from `decoder`.
    #[inline]
    pub fn skip_chunk(&mut self, decoder: &mut Decoder<'_>) -> ThriftResult<()> {
        self.skip_chunks_depth(decoder, 1, MAX_SKIP_DEPTH)
    }

    /// Skips `count` contiguous `ColumnChunk` structs from `decoder`.
    #[inline]
    pub fn skip_chunks(&mut self, decoder: &mut Decoder<'_>, count: usize) -> ThriftResult<()> {
        self.skip_chunks_depth(decoder, count, MAX_SKIP_DEPTH)
    }

    /// Skips a single `RowGroup` struct from `decoder`, routing its field 1
    /// (`columns: list<ColumnChunk>`) through [`Self::skip_chunks`].
    #[inline]
    pub fn skip_row_group(&mut self, decoder: &mut Decoder<'_>) -> ThriftResult<()> {
        self.skip_row_group_depth(decoder, MAX_SKIP_DEPTH)
    }

    /// Skips a `FileMetaData.row_groups` (`list<RowGroup>`) value after its
    /// field header and returns the number of row groups skipped.
    #[inline]
    pub fn skip_row_groups(&mut self, decoder: &mut Decoder<'_>) -> ThriftResult<usize> {
        let len = decoder.list_header()?.expect(ElementType::Struct)?;
        for _ in 0..len {
            self.skip_row_group_depth(decoder, MAX_SKIP_DEPTH)?;
        }
        Ok(len)
    }

    /// Skips a raw `FileMetaData.row_groups` list value with the same depth
    /// budget and element-type handling as `Decoder::skip(FieldType::List)`.
    /// Used when `row_groups` precedes `schema` and must be deferred verbatim.
    pub(super) fn skip_row_groups_raw(&self, decoder: &mut Decoder<'_>) -> ThriftResult<()> {
        let inner = MAX_SKIP_DEPTH - 1;
        let h = decoder.list_header()?;
        if h.len == 0 {
            return Ok(());
        }
        if h.elem == ElementType::Struct {
            for _ in 0..h.len {
                self.skip_row_group_depth(decoder, inner)?;
            }
            Ok(())
        } else {
            decoder.skip_elements_depth(h.elem, h.len, inner)
        }
    }

    fn skip_row_group_depth(&self, decoder: &mut Decoder<'_>, depth: u8) -> ThriftResult<()> {
        let rg_inner = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
        let mut last = 0i16;
        while let Some(f) = decoder.next_field(&mut last)? {
            if f.id == 1 && f.ty == FieldType::List {
                let list_inner = rg_inner.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
                let h = decoder.list_header()?;
                if h.len == 0 {
                    continue;
                }
                if h.elem == ElementType::Struct {
                    self.skip_chunks_depth(decoder, h.len, list_inner)?;
                } else {
                    decoder.skip_elements_depth(h.elem, h.len, list_inner)?;
                }
            } else {
                decoder.skip_value_depth(f.ty, rg_inner)?;
            }
        }
        Ok(())
    }

    fn skip_chunks_depth(
        &self,
        decoder: &mut Decoder<'_>,
        remaining: usize,
        depth: u8,
    ) -> ThriftResult<()> {
        let mut cur = Decoder::new(decoder.as_slice());
        for _ in 0..remaining {
            let res = skip_column_chunk_straight_depth(&mut cur, depth);
            if res.is_err() {
                *decoder = cur;
                return res;
            }
        }
        *decoder = cur;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::metadata::{
        ColumnChunkMetaData, FileMetaData, MetadataOptions, RowGroupMetaData, decode_file_metadata,
        decode_file_summary, encode_file_metadata,
    };
    use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use crate::thrift::StructEncoder;
    use crate::types::{Repetition, Type};

    fn make_schema(names_and_types: &[(&str, Type, Repetition)]) -> Arc<SchemaDescriptor> {
        let fields = names_and_types
            .iter()
            .map(|&(name, pt, rep)| {
                PrimitiveType::builder(name, pt)
                    .with_repetition(rep)
                    .build()
                    .unwrap()
                    .into()
            })
            .collect();
        Arc::new(SchemaDescriptor::new(
            GroupType::builder("schema")
                .with_fields(fields)
                .build()
                .unwrap(),
        ))
    }

    #[test]
    fn non_canonical_long_id_absent_file_offset_and_fastparquet_empty_list() {
        // Hand-craft a ColumnChunk omitting deprecated field 2 (`file_offset`)
        // with a fastparquet `0x00` empty encodings list and an unknown field.
        let mut chunk = vec![
            0x3c, // field 3 (delta 3): meta_data struct (field 1 & 2 absent)
            0x15, 0x08, // 1: type = FLOAT (4 -> zigzag 8)
            0x19, 0x00, // 2: encodings = fastparquet empty list (0x00)
            0x25, 0x00, // 4: codec = UNCOMPRESSED (field 3 absent)
            0x16, 0x00, // 5: num_values = 0
            0x16, 0x00, // 6: total_uncompressed_size = 0
            0x16, 0x00, // 7: total_compressed_size = 0
            0x26, 0x08, // 9: data_page_offset = 4
            0x00, // end ColumnMetaData
            0x00, // end ColumnChunk
        ];
        let mut d_fast = Decoder::new(&chunk);
        assert!(try_skip_column_chunk_straight(&mut d_fast).is_some());
        assert_eq!(d_fast.remaining(), 0);

        // Long field-id header (`delta == 0`, field id = 99) falls back cleanly.
        chunk.pop(); // remove outer stop
        chunk.extend([0x05, 0xc6, 0x01, 0x02, 0x00]); // field 99: i32 = 1, stop
        let mut d_gen = Decoder::new(&chunk);
        d_gen.skip(FieldType::Struct).unwrap();
        let mut d_str = Decoder::new(&chunk);
        skip_column_chunk(&mut d_str).unwrap();
        let mut d_sk = Decoder::new(&chunk);
        ColumnChunkSkipper::new().skip_chunk(&mut d_sk).unwrap();
        assert_eq!(
            (d_gen.remaining(), d_str.remaining(), d_sk.remaining()),
            (0, 0, 0)
        );
    }

    #[test]
    fn depth_limit_matches_generic_skip() {
        // Build a struct nested `MAX_SKIP_DEPTH + 1` levels deep.
        let mut deep = vec![0x1c; usize::from(MAX_SKIP_DEPTH) + 1];
        deep.extend(std::iter::repeat_n(0x00, usize::from(MAX_SKIP_DEPTH) + 1));

        assert_eq!(
            Decoder::new(&deep).skip(FieldType::Struct),
            Err(ThriftError::DepthLimit)
        );
        assert_eq!(
            skip_column_chunk(&mut Decoder::new(&deep)),
            Err(ThriftError::DepthLimit)
        );
        assert_eq!(
            ColumnChunkSkipper::new().skip_chunk(&mut Decoder::new(&deep)),
            Err(ThriftError::DepthLimit)
        );

        // Same check for a struct at `MAX_SKIP_DEPTH - 1` nested inside
        // `RowGroup.columns` (which consumes 2 extra levels: RowGroup + list).
        let inner_depth = usize::from(MAX_SKIP_DEPTH) - 1;
        let mut rg = vec![0x19, 0x1c]; // field 1: list<struct> of len 1
        rg.extend(std::iter::repeat_n(0x1c, inner_depth));
        rg.extend(std::iter::repeat_n(0x00, inner_depth));
        rg.push(0x00); // end RowGroup
        assert_eq!(
            Decoder::new(&rg).skip(FieldType::Struct),
            Err(ThriftError::DepthLimit)
        );
        assert_eq!(
            ColumnChunkSkipper::new().skip_row_group(&mut Decoder::new(&rg)),
            Err(ThriftError::DepthLimit)
        );
    }

    #[test]
    fn deferred_row_groups_before_schema_roundtrips() {
        // Encode a FileMetaData where field 4 (`row_groups`) precedes field 2 (`schema`).
        let schema = make_schema(&[("a", Type::INT32, Repetition::REQUIRED)]);
        let mut rg = RowGroupMetaData::with_capacity(1)
            .with_num_rows(7)
            .with_total_byte_size(28);
        let c = ColumnChunkMetaData::new()
            .with_num_values(7)
            .with_total_compressed_size(28)
            .with_total_uncompressed_size(28)
            .with_data_page_offset(4);
        rg.push_column(c);

        let fm = FileMetaData::new(1, 7, Some("test".into()), None, schema, None);
        let mut canonical = Vec::new();
        encode_file_metadata(&mut canonical, &fm, &[rg], true).unwrap();

        // Extract raw field 2 (schema list) and field 4 (row_groups list).
        let mut r = Decoder::new(&canonical);
        let mut last = 0;
        let (mut schema_raw, mut rg_raw) = (&[][..], &[][..]);
        while let Some(f) = r.next_field(&mut last).unwrap() {
            let start = r.as_slice();
            r.skip(f.ty).unwrap();
            let raw = &start[..start.len() - r.remaining()];
            match f.id {
                2 => schema_raw = raw,
                4 => rg_raw = raw,
                _ => {}
            }
        }

        let mut reordered = Vec::new();
        let mut w = StructEncoder::new(&mut reordered);
        w.i32(1, 1);
        w.i64(3, 7);
        // Append field 4 (delta 1, list = 0x19) before field 2 (long header, id 2).
        reordered.push(0x19);
        reordered.extend_from_slice(rg_raw);
        reordered.extend_from_slice(&[0x09, 0x04]); // long field header: id=2 (zigzag 4), list
        reordered.extend_from_slice(schema_raw);
        reordered.push(0x00);

        let decoded = decode_file_metadata(&reordered, &MetadataOptions::new()).unwrap();
        assert_eq!(decoded.num_row_groups(), 1);
        assert_eq!(decoded.row_group(0).num_rows(), 7);
        assert_eq!(decoded.row_group(0).column(0).data_page_offset(), 4);

        let summary = decode_file_summary(&reordered).unwrap();
        assert_eq!(summary.num_row_groups(), 1);
    }
}
