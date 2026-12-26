//! Fast, safe skipping of Thrift-encoded Parquet `ColumnChunk` and `RowGroup`
//! structs without allocating or decoding unprojected fields.
//!
//! # Why skipping is on the critical path
//!
//! Thrift Compact Protocol encodes every `RowGroup.columns` entry back-to-back
//! with variable-length varints and no column offset table. Reading a file
//! summary ([`decode_file_summary`](super::decode_file_summary)) or projecting
//! a handful of columns out of a wide footer must still find the byte end of
//! every skipped `ColumnChunk` in order to locate the next requested column or
//! row group.
//!
//! The generic [`Decoder::skip`] walks arbitrary nested Thrift through a
//! 14-way type switch on every field header. This module replaces it with two
//! specialized fast paths while preserving identical byte boundaries and error
//! semantics (including [`MAX_SKIP_DEPTH`] and 10-byte varint overflow
//! checks):
//!
//! 1. Straight-line schema skip ([`skip_column_chunk`]): checks the canonical
//!    ascending short-delta `ColumnChunk` and `ColumnMetaData` field headers
//!    in linear order, avoiding indirect jump tables and reusing the canonical
//!    `Statistics`, `PageEncodingStats`, `SizeStatistics`, and
//!    `GeospatialStatistics` skippers from [`super::row_group`]. Any
//!    non-canonical order, unknown field, long field header, or error rewinds
//!    the cursor and delegates to [`Decoder::skip`].
//! 2. Structural template match ([`ColumnChunkSkipper`]): records a
//!    whole-chunk `(bytes & mask) == pat` syntax fingerprint once from a valid
//!    `ColumnChunk`, then validates subsequent chunks using fixed-width
//!    unrolled 16-byte lanes.
//!
//! # Module layout
//!
//! - [`ColumnChunkSkipper`]: stateful adaptive skipper combining template
//!   matching, straight-line skipping, and generic fallback.
//! - [`skip_column_chunk`]: stateless straight-line skipper for isolated
//!   chunks.
//! - `Template` / `Recorder`: exact byte-level syntax mask builder and
//!   unrolled 16-byte matcher.

use std::fmt;

use super::row_group::{
    skip_encoding_stats_canonical, skip_geospatial_statistics_canonical,
    skip_size_statistics_canonical, skip_statistics_canonical,
};
use crate::metadata::fields::*;
use crate::thrift::{Decoder, ElementType, FieldType, MAX_SKIP_DEPTH, ThriftError, ThriftResult};

/// Longest `ColumnChunk` (in bytes) eligible for whole-chunk template
/// matching. Larger chunks (such as those carrying long byte-array min/max
/// statistics) bypass template recording and take the straight-line path.
const MAX_TEMPLATE_LEN: usize = 256;

/// Chunks evaluated per adaptive decision window.
///
/// Running each window inside a dedicated tight loop removes per-chunk mode
/// branches and avoids closure boundaries that would prevent LLVM from
/// inlining the unrolled 16-byte matcher before SLP vectorization.
const BATCH_LEN: usize = 128;

/// Minimum template hits inside a [`BATCH_LEN`]-chunk window required to stay
/// in template mode (`28 / 128 ≈ 21.9%`).
///
/// Because individual misses fall directly through to [`skip_column_chunk`]
/// instead of re-recording (~29 ns vs ~270 ns on ~107 B chunks, against a
/// ~4 ns template check), the read-only break-even hit rate is roughly
/// `4 / 29 ≈ 14%` (compared to `> 90%` if every miss re-recorded). `28` adds
/// headroom for branch noise before entering cooldown.
const MIN_BATCH_HITS: u16 = 28;

/// Consecutive misses before spending one template re-record.
///
/// Filtering out isolated misses preserves the dominant template on files with
/// scattered outliers (for example, ~10% dictionary-encoded columns or two
/// interleaved numeric types), while still re-learning once at durable layout
/// shifts (such as `file_offset` crossing a `2^7` varint width boundary or
/// sequential column names gaining a digit).
const RELEARN_STREAK: u16 = 4;

/// Maximum template recordings allowed inside a single [`BATCH_LEN`] window.
///
/// Three covers the initial learn plus two early digit-width shifts (such as
/// `"9" -> "10"` and `"99" -> "100"`) inside the first 128 columns, while
/// bounding probe overhead on heterogeneous files to under one microsecond per
/// window.
const MAX_RELEARNS_PER_BATCH: u8 = 3;

/// Initial straight-only cooldown length (in chunks) after a low-hit window.
const INITIAL_COOLDOWN: usize = 1024;

/// Upper bound on exponential-backoff straight-only cooldown (in chunks).
const MAX_COOLDOWN: usize = 16_384;

/// Minimum remaining container depth needed by the canonical straight-line
/// `ColumnChunk` skipper (`ColumnChunk -> ColumnMetaData -> encoding_stats
/// list -> PageEncodingStats`, or `ColumnChunk -> ColumnMetaData ->
/// GeospatialStatistics -> BoundingBox / geospatial_types`).
const MIN_CANONICAL_DEPTH: u8 = 4;

/// 32-byte aligned backing store for template `mask` and `pat` bytes so vector
/// loads stay aligned on both 16-byte (NEON/SSE2) and 32-byte (AVX2) buses.
#[derive(Clone, Copy)]
#[repr(align(32))]
struct AlignedBuf([u8; MAX_TEMPLATE_LEN]);

impl AlignedBuf {
    const fn zeroed() -> Self {
        Self([0; MAX_TEMPLATE_LEN])
    }
}

/// Exact byte-level Thrift Compact Protocol syntax mask `(bytes & mask) == pat`.
///
/// Unused trailing bytes in `len..padded_len` (`padded_len` is `len` rounded
/// up to the next multiple of 16) hold `mask = 0, pat = 0`, so full 16-byte
/// loads never branch inside a chunk once `buf.len() >= padded_len`.
#[derive(Clone, Copy)]
struct Template {
    mask: AlignedBuf,
    pat: AlignedBuf,
    len: usize,
    padded_len: usize,
    min_depth: u8,
}

impl Template {
    const fn empty() -> Self {
        Self {
            mask: AlignedBuf::zeroed(),
            pat: AlignedBuf::zeroed(),
            len: 0,
            padded_len: 0,
            min_depth: 0,
        }
    }

    fn finalize(&mut self, len: usize, min_depth: u8) {
        let padded = (len + 15) & !15;
        self.mask.0[len..padded].fill(0);
        self.pat.0[len..padded].fill(0);
        self.len = len;
        self.padded_len = padded;
        self.min_depth = min_depth;
    }

    /// Returns `true` iff `buf` begins with a syntactically valid Thrift
    /// struct of exactly `self.len` bytes matching the recorded grammar.
    #[inline(always)]
    fn matches(&self, buf: &[u8]) -> bool {
        if self.len == 0 {
            return false;
        }
        if buf.len() >= self.padded_len {
            return matches_unrolled_16(buf, &self.mask.0, &self.pat.0, self.padded_len);
        }
        self.matches_tail(buf)
    }

    /// Byte-wise check used only at the very end of the footer buffer when
    /// fewer than `padded_len` bytes remain.
    #[cold]
    #[inline(never)]
    fn matches_tail(&self, buf: &[u8]) -> bool {
        let Some(head) = buf.get(..self.len) else {
            return false;
        };
        let mut acc = 0u8;
        for ((&b, &m), &p) in head
            .iter()
            .zip(&self.mask.0[..self.len])
            .zip(&self.pat.0[..self.len])
        {
            acc |= (b & m) ^ p;
        }
        acc == 0
    }
}

#[inline(always)]
fn lane16(b: &[u8; 16], m: &[u8; 16], p: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = (b[i] & m[i]) ^ p[i];
        i += 1;
    }
    out
}

#[inline(always)]
fn or16(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = a[i] | b[i];
        i += 1;
    }
    out
}

/// Evaluates `(buf[..padded_len] & mask[..padded_len]) == pat[..padded_len]`
/// using balanced trees of 16-byte lanes in safe Rust.
///
/// Using `first_chunk::<N>()` + `as_chunks::<16>()` avoids panic landing pads
/// and emits NEON (`and.16b`/`eor.16b`/`orr.16b`) on `aarch64` and SSE2
/// (`pand`/`pxor`/`por`/`pcmpeqb`/`pmovmskb`) on default `x86-64`.
#[inline(always)]
fn matches_unrolled_16(
    buf: &[u8],
    mask: &[u8; MAX_TEMPLATE_LEN],
    pat: &[u8; MAX_TEMPLATE_LEN],
    padded_len: usize,
) -> bool {
    let (mc, _) = mask.as_chunks::<16>();
    let (pc, _) = pat.as_chunks::<16>();
    macro_rules! c {
        ($bc:expr, $idx:expr) => {
            lane16(&$bc[$idx], &mc[$idx], &pc[$idx])
        };
    }
    macro_rules! take {
        ($n:literal) => {{
            let Some(arr) = buf.first_chunk::<$n>() else {
                return false;
            };
            arr.as_chunks::<16>().0
        }};
    }

    let acc = match padded_len {
        16 => {
            let bc = take!(16);
            c!(bc, 0)
        }
        32 => {
            let bc = take!(32);
            or16(c!(bc, 0), c!(bc, 1))
        }
        48 => {
            let bc = take!(48);
            or16(or16(c!(bc, 0), c!(bc, 1)), c!(bc, 2))
        }
        64 => {
            let bc = take!(64);
            or16(or16(c!(bc, 0), c!(bc, 1)), or16(c!(bc, 2), c!(bc, 3)))
        }
        80 => {
            let bc = take!(80);
            or16(
                or16(or16(c!(bc, 0), c!(bc, 1)), or16(c!(bc, 2), c!(bc, 3))),
                c!(bc, 4),
            )
        }
        96 => {
            let bc = take!(96);
            let a = or16(c!(bc, 0), c!(bc, 1));
            let b = or16(c!(bc, 2), c!(bc, 3));
            let d = or16(c!(bc, 4), c!(bc, 5));
            or16(or16(a, b), d)
        }
        112 => {
            let bc = take!(112);
            let a = or16(c!(bc, 0), c!(bc, 1));
            let b = or16(c!(bc, 2), c!(bc, 3));
            let d = or16(c!(bc, 4), c!(bc, 5));
            or16(or16(a, b), or16(d, c!(bc, 6)))
        }
        128 => {
            let bc = take!(128);
            let a = or16(or16(c!(bc, 0), c!(bc, 1)), or16(c!(bc, 2), c!(bc, 3)));
            let b = or16(or16(c!(bc, 4), c!(bc, 5)), or16(c!(bc, 6), c!(bc, 7)));
            or16(a, b)
        }
        _ => {
            let Some(slice) = buf.get(..padded_len.min(MAX_TEMPLATE_LEN)) else {
                return false;
            };
            let (bc, _) = slice.as_chunks::<16>();
            let mut acc = [0u8; 16];
            for ((b, m), p) in bc.iter().zip(mc).zip(pc) {
                acc = or16(acc, lane16(b, m, p));
            }
            acc
        }
    };
    acc == [0u8; 16]
}

/// Builds a [`Template`] while validating one Thrift struct.
///
/// Any condition that would exceed [`MAX_TEMPLATE_LEN`], hit a rarely-seen
/// Thrift construct (maps or long field-id headers), or violate the wire
/// grammar aborts recording (`None`); the caller then skips the chunk
/// through [`skip_column_chunk_straight_depth`] / [`Decoder::skip`] so every
/// valid and invalid input behaves identically to the generic skipper.
struct Recorder {
    tmpl: Template,
    pos: usize,
    initial_depth: u8,
    min_remaining: u8,
}

impl Recorder {
    fn new(depth: u8) -> Self {
        Self {
            tmpl: Template::empty(),
            pos: 0,
            initial_depth: depth,
            min_remaining: depth,
        }
    }

    #[inline(always)]
    fn enter_container(&mut self, depth: u8) -> Option<u8> {
        let inner = depth.checked_sub(1)?;
        self.min_remaining = self.min_remaining.min(inner);
        Some(inner)
    }

    #[inline(always)]
    fn push(&mut self, mask: u8, pat: u8) -> Option<()> {
        if self.pos >= MAX_TEMPLATE_LEN {
            return None;
        }
        self.tmpl.mask.0[self.pos] = mask;
        self.tmpl.pat.0[self.pos] = pat;
        self.pos += 1;
        Some(())
    }

    #[inline(always)]
    fn push_any(&mut self, n: usize) -> Option<()> {
        let end = self.pos.checked_add(n)?;
        if end > MAX_TEMPLATE_LEN {
            return None;
        }
        self.tmpl.mask.0[self.pos..end].fill(0);
        self.tmpl.pat.0[self.pos..end].fill(0);
        self.pos = end;
        Some(())
    }

    fn finish(mut self) -> Option<Template> {
        if self.pos == 0 {
            return None;
        }
        let min_depth = self.initial_depth.saturating_sub(self.min_remaining);
        self.tmpl.finalize(self.pos, min_depth);
        Some(self.tmpl)
    }
}

#[inline(always)]
fn next_byte(buf: &mut &[u8]) -> Option<u8> {
    let (&b, rest) = buf.split_first()?;
    *buf = rest;
    Some(b)
}

/// Records an unsigned varint whose exact numeric value affects the struct
/// byte length (binary lengths and long list headers).
fn record_varint_exact(buf: &mut &[u8], rec: &mut Recorder) -> Option<u64> {
    let mut v = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let b = next_byte(buf)?;
        if i == 9 && b > 1 {
            return None;
        }
        rec.push(0xff, b)?;
        v |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return Some(v);
        }
        shift += 7;
    }
    None
}

/// Records an unsigned varint whose value is ignored: only the LEB128
/// continuation bit (`0x80`) is constrained so the varint keeps the same byte
/// width. For a 10-byte varint, mask `0xfe` also rejects overflow bits
/// (`b > 1`).
fn record_varint_masked(buf: &mut &[u8], rec: &mut Recorder) -> Option<()> {
    for i in 0..10 {
        let b = next_byte(buf)?;
        if b < 0x80 {
            if i == 9 {
                if b > 1 {
                    return None;
                }
                rec.push(0xfe, 0x00)?;
            } else {
                rec.push(0x80, 0x00)?;
            }
            return Some(());
        }
        rec.push(0x80, 0x80)?;
    }
    None
}

fn record_binary(buf: &mut &[u8], rec: &mut Recorder) -> Option<()> {
    let len = usize::try_from(record_varint_exact(buf, rec)?).ok()?;
    let (_, rest) = buf.split_at_checked(len)?;
    *buf = rest;
    rec.push_any(len)
}

fn record_list(buf: &mut &[u8], rec: &mut Recorder, depth: u8) -> Option<()> {
    let inner = rec.enter_container(depth)?;
    let header = next_byte(buf)?;
    rec.push(0xff, header)?;
    // Fastparquet writes an empty list as a single `0x00` byte.
    if header == 0 {
        return Some(());
    }
    let elem = ElementType::from_nibble(header & 0x0f)?;
    let short = header >> 4;
    let len = if short != 15 {
        usize::from(short)
    } else {
        usize::try_from(record_varint_exact(buf, rec)?).ok()?
    };
    if len > buf.len() / elem.min_len() {
        return None;
    }
    match elem {
        ElementType::Bool | ElementType::Byte => {
            let (_, rest) = buf.split_at_checked(len)?;
            *buf = rest;
            rec.push_any(len)
        }
        ElementType::Double => {
            let n = len.checked_mul(8)?;
            let (_, rest) = buf.split_at_checked(n)?;
            *buf = rest;
            rec.push_any(n)
        }
        ElementType::Uuid => {
            let n = len.checked_mul(16)?;
            let (_, rest) = buf.split_at_checked(n)?;
            *buf = rest;
            rec.push_any(n)
        }
        ElementType::I16 | ElementType::I32 | ElementType::I64 => {
            for _ in 0..len {
                record_varint_masked(buf, rec)?;
            }
            Some(())
        }
        ElementType::Binary => {
            for _ in 0..len {
                record_binary(buf, rec)?;
            }
            Some(())
        }
        ElementType::Struct => {
            for _ in 0..len {
                record_struct(buf, rec, inner)?;
            }
            Some(())
        }
        ElementType::List | ElementType::Set => {
            for _ in 0..len {
                record_list(buf, rec, inner)?;
            }
            Some(())
        }
        ElementType::Map => None,
    }
}

fn record_struct(buf: &mut &[u8], rec: &mut Recorder, depth: u8) -> Option<()> {
    let inner = rec.enter_container(depth)?;
    loop {
        let header = next_byte(buf)?;
        rec.push(0xff, header)?;
        let ty = header & 0x0f;
        if ty == 0 {
            return Some(());
        }
        // Bail on long field-id headers (`delta == 0`); callers fall back to
        // straight/generic skip.
        if header >> 4 == 0 {
            return None;
        }
        match ty {
            1 | 2 => {}
            3 => {
                next_byte(buf)?;
                rec.push_any(1)?;
            }
            4..=6 => record_varint_masked(buf, rec)?,
            7 => {
                let (_, rest) = buf.split_at_checked(8)?;
                *buf = rest;
                rec.push_any(8)?;
            }
            8 => record_binary(buf, rec)?,
            9 | 10 => record_list(buf, rec, inner)?,
            12 => record_struct(buf, rec, inner)?,
            13 => {
                let (_, rest) = buf.split_at_checked(16)?;
                *buf = rest;
                rec.push_any(16)?;
            }
            _ => return None,
        }
    }
}

/// Skips one `ColumnChunk` struct and, when it fits within
/// [`MAX_TEMPLATE_LEN`] using standard short-delta fields, returns its exact
/// structural [`Template`].
#[cold]
#[inline(never)]
fn skip_and_record(r: &mut Decoder<'_>, depth: u8) -> ThriftResult<Option<Template>> {
    let start = r.as_slice();
    let mut cursor = start;
    let mut rec = Recorder::new(depth);
    if record_struct(&mut cursor, &mut rec, depth).is_some()
        && let Some(tmpl) = rec.finish()
    {
        let consumed = start.len() - cursor.len();
        debug_assert_eq!(consumed, tmpl.len);
        let _ = r.take(consumed);
        return Ok(Some(tmpl));
    }
    skip_column_chunk_straight_depth(r, depth)?;
    Ok(None)
}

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
///       [17] geospatial_statistics struct     (fields 1..=2 ascending)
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
    if b == tag(FIELD_CC_FILE_PATH, 0, FieldType::Binary) {
        r.binary_opt()?;
        last = FIELD_CC_FILE_PATH as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CC_FILE_OFFSET, last, FieldType::I64) {
        r.skip_varint_opt()?;
        last = FIELD_CC_FILE_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b != short_tag(FIELD_CC_META_DATA, last, FieldType::Struct) {
        return None;
    }

    // ColumnMetaData required prefix: fields 1, 2, [3], 4, 5, 6, 7, 9.
    if r.byte_opt()? != tag(FIELD_CM_TYPE, 0, FieldType::I32) {
        return None;
    }
    r.skip_varint_opt()?;
    if r.byte_opt()? != tag(FIELD_CM_ENCODINGS, FIELD_CM_TYPE, FieldType::List) {
        return None;
    }
    r.skip_varint_list_canonical(5)?;

    b = r.byte_opt()?;
    if b == tag(FIELD_CM_PATH_IN_SCHEMA, FIELD_CM_ENCODINGS, FieldType::List) {
        r.skip_binary_list_canonical()?;
        if r.byte_opt()? != tag(FIELD_CM_CODEC, FIELD_CM_PATH_IN_SCHEMA, FieldType::I32) {
            return None;
        }
    } else if b != tag(FIELD_CM_CODEC, FIELD_CM_ENCODINGS, FieldType::I32) {
        return None;
    }
    r.skip_varint_opt()?;

    if r.byte_opt()? != tag(FIELD_CM_NUM_VALUES, FIELD_CM_CODEC, FieldType::I64) {
        return None;
    }
    r.skip_varint_opt()?;
    if r.byte_opt()? != tag(FIELD_CM_UNCOMPRESSED, FIELD_CM_NUM_VALUES, FieldType::I64) {
        return None;
    }
    r.skip_varint_opt()?;
    if r.byte_opt()? != tag(FIELD_CM_COMPRESSED, FIELD_CM_UNCOMPRESSED, FieldType::I64) {
        return None;
    }
    r.skip_varint_opt()?;
    if r.byte_opt()? != tag(FIELD_CM_DATA_OFFSET, FIELD_CM_COMPRESSED, FieldType::I64) {
        return None;
    }
    r.skip_varint_opt()?;

    // Linear ascending cascade for optional ColumnMetaData fields 10..=17
    // avoids an indirect jump table on every optional field.
    b = r.byte_opt()?;
    if b != 0 {
        let mut ml = FIELD_CM_DATA_OFFSET as u8;
        if b == short_tag(FIELD_CM_INDEX_OFFSET, ml, FieldType::I64) {
            r.skip_varint_opt()?;
            ml = FIELD_CM_INDEX_OFFSET as u8;
            b = r.byte_opt()?;
        }
        if b == short_tag(FIELD_CM_DICT_OFFSET, ml, FieldType::I64) {
            r.skip_varint_opt()?;
            ml = FIELD_CM_DICT_OFFSET as u8;
            b = r.byte_opt()?;
        }
        if b == short_tag(FIELD_CM_STATISTICS, ml, FieldType::Struct) {
            skip_statistics_canonical(r)?;
            ml = FIELD_CM_STATISTICS as u8;
            b = r.byte_opt()?;
        }
        if b == short_tag(FIELD_CM_ENCODING_STATS, ml, FieldType::List) {
            skip_encoding_stats_canonical(r)?;
            ml = FIELD_CM_ENCODING_STATS as u8;
            b = r.byte_opt()?;
        }
        if b == short_tag(FIELD_CM_BLOOM_FILTER_OFFSET, ml, FieldType::I64) {
            r.skip_varint_opt()?;
            ml = FIELD_CM_BLOOM_FILTER_OFFSET as u8;
            b = r.byte_opt()?;
        }
        if b == short_tag(FIELD_CM_BLOOM_FILTER_LENGTH, ml, FieldType::I32) {
            r.skip_varint_opt()?;
            ml = FIELD_CM_BLOOM_FILTER_LENGTH as u8;
            b = r.byte_opt()?;
        }
        if b == short_tag(FIELD_CM_SIZE_STATISTICS, ml, FieldType::Struct) {
            skip_size_statistics_canonical(r)?;
            ml = FIELD_CM_SIZE_STATISTICS as u8;
            b = r.byte_opt()?;
        }
        if b == short_tag(FIELD_CM_GEOSPATIAL_STATISTICS, ml, FieldType::Struct) {
            skip_geospatial_statistics_canonical(r)?;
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
    last = FIELD_CC_META_DATA as u8;
    if b == short_tag(FIELD_CC_OFFSET_INDEX_OFFSET, last, FieldType::I64) {
        r.skip_varint_opt()?;
        last = FIELD_CC_OFFSET_INDEX_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CC_OFFSET_INDEX_LENGTH, last, FieldType::I32) {
        r.skip_varint_opt()?;
        last = FIELD_CC_OFFSET_INDEX_LENGTH as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CC_COLUMN_INDEX_OFFSET, last, FieldType::I64) {
        r.skip_varint_opt()?;
        last = FIELD_CC_COLUMN_INDEX_OFFSET as u8;
        b = r.byte_opt()?;
    }
    if b == short_tag(FIELD_CC_COLUMN_INDEX_LENGTH, last, FieldType::I32) {
        r.skip_varint_opt()?;
        b = r.byte_opt()?;
    }
    (b == 0).then_some(())
}

#[inline(never)]
fn skip_column_chunk_straight_depth(r: &mut Decoder<'_>, depth: u8) -> ThriftResult<()> {
    skip_column_chunk_straight_inline(r, depth)
}

#[inline(always)]
fn skip_column_chunk_straight_inline(r: &mut Decoder<'_>, depth: u8) -> ThriftResult<()> {
    if depth >= MIN_CANONICAL_DEPTH {
        let mut local = Decoder::new(r.as_slice());
        if try_skip_column_chunk_straight(&mut local).is_some() {
            *r = local;
            return Ok(());
        }
    }
    skip_column_chunk_fallback(r, depth)
}

#[inline(never)]
fn skip_straight_run(decoder: &mut Decoder<'_>, count: usize, depth: u8) -> ThriftResult<()> {
    let mut cur = Decoder::new(decoder.as_slice());
    for _ in 0..count {
        let res = skip_column_chunk_straight_inline(&mut cur, depth);
        if res.is_err() {
            *decoder = cur;
            return res;
        }
    }
    *decoder = cur;
    Ok(())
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
/// [`MAX_SKIP_DEPTH`]) as `decoder.skip(FieldType::Struct)`, without keeping
/// any template state on the stack.
///
/// For contiguous runs of skipped chunks (or whole row groups), prefer
/// [`ColumnChunkSkipper`], which layers a safe auto-vectorized structural
/// template over this path.
#[inline]
pub fn skip_column_chunk(decoder: &mut Decoder<'_>) -> ThriftResult<()> {
    skip_column_chunk_straight_depth(decoder, MAX_SKIP_DEPTH)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    StraightOnly,
    Template,
    Cooldown { remaining: usize },
}

/// Skips Thrift `ColumnChunk` and `RowGroup` structs in Parquet footers
/// without decoding or allocating unprojected fields.
///
/// Every skipped `ColumnChunk` advances the [`Decoder`] to the exact same byte
/// offset and enforces the same [`ThriftError`] checks as [`Decoder::skip`].
///
/// # Skipping tiers
///
/// `ColumnChunkSkipper` combines three tiers, falling through automatically on
/// non-matching or non-canonical inputs:
///
/// 1. Template match: validates that the next chunk matches a previously
///    recorded structural byte mask `(bytes & mask) == pat` and advances past
///    it in one step. Only Thrift grammar bytes (field/list tags, binary
///    lengths, varint continuation bits, and struct stop bytes) are checked;
///    scalar and binary payloads are masked out, so two chunks match whenever
///    their field layout and varint/binary byte widths agree, even if payload
///    bytes contain `0x00` or `0x80`.
/// 2. Straight-line schema skip: scans canonical ascending short-delta
///    `ColumnChunk` and `ColumnMetaData` fields in linear order.
/// 3. Generic fallback: rewinds and delegates to [`Decoder::skip`] for
///    out-of-order, unknown, encrypted, or malformed structs.
///
/// Individual misses take the straight-line path without immediately
/// re-recording. When hit rates remain low on heterogeneous streams (such as
/// variable-length string statistics), the skipper backs off into straight-line
/// mode for a cooldown interval before probing template mode again.
///
/// Use [`ColumnChunkSkipper::straight_only`] when template probing is
/// unnecessary or fixed per-chunk behavior is preferred, or
/// [`skip_column_chunk`] for a stateless one-shot skip.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use par1_format::metadata::{
///     ColumnChunkMetadata, ColumnChunkSkipper, FileProperties, RowGroupMetadata,
///     encode_footer_body,
/// };
/// use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
/// use par1_format::thrift::{Decoder, FieldType};
/// use par1_format::types::{Repetition, PhysicalType};
///
/// let fields = (0..4)
///     .map(|i| {
///         PrimitiveType::builder(&format!("c{i}"), PhysicalType::FLOAT)
///             .with_repetition(Repetition::REQUIRED)
///             .build()
///             .unwrap()
///             .into()
///     })
///     .collect();
/// let schema = Arc::new(SchemaDescriptor::new(
///     GroupType::builder("root").with_fields(fields).build().unwrap(),
/// ));
/// let mut rg = RowGroupMetadata::with_capacity(4);
/// for _ in 0..4 {
///     rg.push_column(ColumnChunkMetadata::default());
/// }
/// let props = FileProperties::new(1, 0, None, None, None);
/// let mut footer = Vec::new();
/// encode_footer_body(&mut footer, &props, &schema, &[rg], true).unwrap();
///
/// let mut dec = Decoder::new(&footer);
/// let mut last = 0;
/// let mut skipper = ColumnChunkSkipper::new();
/// let mut row_groups = 0;
/// while let Some(f) = dec.next_field(&mut last)? {
///     if f.id == 4 && f.ty == FieldType::List {
///         row_groups = skipper.skip_row_groups(&mut dec)?;
///     } else {
///         dec.skip(f.ty)?;
///     }
/// }
/// assert_eq!((row_groups, dec.remaining()), (1, 0));
/// # Ok::<(), par1_format::thrift::ThriftError>(())
/// ```
#[derive(Clone)]
pub struct ColumnChunkSkipper {
    template: Template,
    mode: Mode,
    batch_count: u16,
    batch_hits: u16,
    miss_streak: u16,
    batch_relearns: u8,
    cooldown_len: usize,
}

impl Default for ColumnChunkSkipper {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ColumnChunkSkipper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColumnChunkSkipper")
            .field("mode", &self.mode)
            .field("template_len", &self.template.len)
            .field("batch_count", &self.batch_count)
            .field("batch_hits", &self.batch_hits)
            .field("cooldown_len", &self.cooldown_len)
            .finish()
    }
}

impl ColumnChunkSkipper {
    /// Creates an adaptive skipper that starts in structural template mode and
    /// cools down to straight-line skipping whenever a 128-chunk window falls
    /// below the hit threshold.
    #[inline]
    pub const fn new() -> Self {
        Self {
            template: Template::empty(),
            mode: Mode::Template,
            batch_count: 0,
            batch_hits: 0,
            miss_streak: 0,
            batch_relearns: 0,
            cooldown_len: INITIAL_COOLDOWN,
        }
    }

    /// Creates a skipper that always runs the straight-line schema path
    /// (falling back to [`Decoder::skip`] on non-canonical chunks) without
    /// recording or checking templates.
    #[inline]
    pub const fn straight_only() -> Self {
        Self {
            template: Template::empty(),
            mode: Mode::StraightOnly,
            batch_count: 0,
            batch_hits: 0,
            miss_streak: 0,
            batch_relearns: 0,
            cooldown_len: INITIAL_COOLDOWN,
        }
    }

    /// Clears any learned template and cooldown backoff so the skipper can be
    /// reused on an unrelated file. Keeps [`Self::straight_only`] mode intact.
    #[inline]
    pub fn reset(&mut self) {
        self.template.len = 0;
        self.template.padded_len = 0;
        self.template.min_depth = 0;
        self.batch_count = 0;
        self.batch_hits = 0;
        self.miss_streak = 0;
        self.batch_relearns = 0;
        self.cooldown_len = INITIAL_COOLDOWN;
        if self.mode != Mode::StraightOnly {
            self.mode = Mode::Template;
        }
    }

    /// Skips a single `ColumnChunk` struct from `decoder`.
    #[inline]
    pub fn skip_chunk(&mut self, decoder: &mut Decoder<'_>) -> ThriftResult<()> {
        self.skip_chunks_depth(decoder, 1, MAX_SKIP_DEPTH)
    }

    /// Skips `count` contiguous `ColumnChunk` structs from `decoder`.
    ///
    /// Processes chunks in direct per-mode loops so the compiler keeps the
    /// unrolled 16-byte template matcher inlined across every iteration.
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
    ///
    /// Preserves the learned template and cooldown state across row groups so
    /// uniform tables stay in template mode and heterogeneous tables stay in
    /// cooldown across the entire footer.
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
    pub(super) fn skip_row_groups_raw(&mut self, decoder: &mut Decoder<'_>) -> ThriftResult<()> {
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

    fn skip_row_group_depth(&mut self, decoder: &mut Decoder<'_>, depth: u8) -> ThriftResult<()> {
        let rg_inner = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
        let mut last = 0i16;
        while let Some(f) = decoder.next_field(&mut last)? {
            if f.id == FIELD_RG_COLUMNS && f.ty == FieldType::List {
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
        &mut self,
        decoder: &mut Decoder<'_>,
        mut remaining: usize,
        depth: u8,
    ) -> ThriftResult<()> {
        while remaining > 0 {
            match self.mode {
                Mode::StraightOnly => {
                    return skip_straight_run(decoder, remaining, depth);
                }
                Mode::Cooldown { remaining: cool } => {
                    let take = remaining.min(cool);
                    skip_straight_run(decoder, take, depth)?;
                    remaining -= take;
                    if take == cool {
                        // Drop the old template so the next window probes the
                        // current region of the footer fresh.
                        self.template.len = 0;
                        self.template.padded_len = 0;
                        self.template.min_depth = 0;
                        self.batch_count = 0;
                        self.batch_hits = 0;
                        self.miss_streak = 0;
                        self.batch_relearns = 0;
                        self.mode = Mode::Template;
                    } else {
                        self.mode = Mode::Cooldown {
                            remaining: cool - take,
                        };
                    }
                }
                Mode::Template => {
                    let room = BATCH_LEN - usize::from(self.batch_count);
                    let take = remaining.min(room);
                    let mut hits = self.batch_hits;
                    let mut streak = self.miss_streak;
                    let mut relearns = self.batch_relearns;

                    // Hoist buffer lookups across the batch without closure
                    // indirection so LLVM vectorizes `Template::matches` in place.
                    for _ in 0..take {
                        if depth >= self.template.min_depth
                            && self.template.matches(decoder.as_slice())
                        {
                            let _ = decoder.take(self.template.len);
                            hits += 1;
                            streak = 0;
                            continue;
                        }
                        streak = streak.saturating_add(1);
                        if (self.template.len == 0 || streak >= RELEARN_STREAK)
                            && relearns < MAX_RELEARNS_PER_BATCH
                        {
                            relearns += 1;
                            streak = 0;
                            if let Some(new_t) = skip_and_record(decoder, depth)? {
                                self.template = new_t;
                            }
                        } else {
                            skip_column_chunk_straight_depth(decoder, depth)?;
                        }
                    }

                    remaining -= take;
                    self.batch_count += take as u16;
                    self.batch_hits = hits;
                    self.miss_streak = streak;
                    self.batch_relearns = relearns;

                    if usize::from(self.batch_count) == BATCH_LEN {
                        if hits < MIN_BATCH_HITS {
                            let wait = self.cooldown_len;
                            self.cooldown_len = (wait * 2).min(MAX_COOLDOWN);
                            self.mode = Mode::Cooldown { remaining: wait };
                        } else {
                            self.cooldown_len = INITIAL_COOLDOWN;
                        }
                        self.batch_count = 0;
                        self.batch_hits = 0;
                        self.miss_streak = 0;
                        self.batch_relearns = 0;
                    }
                }
            }
        }
        Ok(())
    }

    /// Skips `count` contiguous `ColumnChunk` structs from `decoder`, pushing
    /// each chunk's end offset relative to a buffer of length `base_len` into
    /// `ends`.
    ///
    /// Preserves the template-matching hot loop so lazy footer indexing keeps
    /// the same skip throughput as summary scanning while recording exact
    /// chunk slices.
    pub(super) fn skip_chunks_recording(
        &mut self,
        decoder: &mut Decoder<'_>,
        mut remaining: usize,
        base_len: usize,
        ends: &mut Vec<u32>,
    ) -> ThriftResult<()> {
        let depth = MAX_SKIP_DEPTH - 2;
        while remaining > 0 {
            match self.mode {
                Mode::StraightOnly => {
                    for _ in 0..remaining {
                        skip_column_chunk_straight_depth(decoder, depth)?;
                        ends.push((base_len - decoder.remaining()) as u32);
                    }
                    return Ok(());
                }
                Mode::Cooldown { remaining: cool } => {
                    let take = remaining.min(cool);
                    for _ in 0..take {
                        skip_column_chunk_straight_depth(decoder, depth)?;
                        ends.push((base_len - decoder.remaining()) as u32);
                    }
                    remaining -= take;
                    if take == cool {
                        self.template.len = 0;
                        self.template.padded_len = 0;
                        self.template.min_depth = 0;
                        self.batch_count = 0;
                        self.batch_hits = 0;
                        self.miss_streak = 0;
                        self.batch_relearns = 0;
                        self.mode = Mode::Template;
                    } else {
                        self.mode = Mode::Cooldown {
                            remaining: cool - take,
                        };
                    }
                }
                Mode::Template => {
                    let room = BATCH_LEN - usize::from(self.batch_count);
                    let take = remaining.min(room);
                    let mut hits = self.batch_hits;
                    let mut streak = self.miss_streak;
                    let mut relearns = self.batch_relearns;

                    for _ in 0..take {
                        if depth >= self.template.min_depth
                            && self.template.matches(decoder.as_slice())
                        {
                            let _ = decoder.take(self.template.len);
                            hits += 1;
                            streak = 0;
                        } else {
                            streak = streak.saturating_add(1);
                            if (self.template.len == 0 || streak >= RELEARN_STREAK)
                                && relearns < MAX_RELEARNS_PER_BATCH
                            {
                                relearns += 1;
                                streak = 0;
                                if let Some(new_t) = skip_and_record(decoder, depth)? {
                                    self.template = new_t;
                                }
                            } else {
                                skip_column_chunk_straight_depth(decoder, depth)?;
                            }
                        }
                        ends.push((base_len - decoder.remaining()) as u32);
                    }

                    remaining -= take;
                    self.batch_count += take as u16;
                    self.batch_hits = hits;
                    self.miss_streak = streak;
                    self.batch_relearns = relearns;

                    if usize::from(self.batch_count) == BATCH_LEN {
                        if hits < MIN_BATCH_HITS {
                            let wait = self.cooldown_len;
                            self.cooldown_len = (wait * 2).min(MAX_COOLDOWN);
                            self.mode = Mode::Cooldown { remaining: wait };
                        } else {
                            self.cooldown_len = INITIAL_COOLDOWN;
                        }
                        self.batch_count = 0;
                        self.batch_hits = 0;
                        self.miss_streak = 0;
                        self.batch_relearns = 0;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::metadata::{
        ColumnChunkMetadata, FileProperties, LevelHistogram, MetadataOptions, PageEncodingStats,
        RowGroupMetadata, decode_file_summary, decode_footer_body, encode_footer_body,
    };
    use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use crate::statistics::{StatValue, Statistics};
    use crate::thrift::StructEncoder;
    use crate::types::{
        CompressionCodec, Encoding, EncodingMask, PageType, PhysicalType, Repetition,
    };

    fn locate_rg_list(footer: &[u8]) -> usize {
        let mut r = Decoder::new(footer);
        let mut last = 0;
        while let Some(f) = r.next_field(&mut last).unwrap() {
            if f.id == 4 && f.ty == FieldType::List {
                return footer.len() - r.remaining();
            }
            r.skip(f.ty).unwrap();
        }
        panic!("missing row_groups field");
    }

    fn assert_footer_skip_parity(footer: &[u8], expected_rgs: usize) {
        let off = locate_rg_list(footer);

        let mut d_gen = Decoder::new(&footer[off..]);
        let gen_len = d_gen
            .list_header()
            .unwrap()
            .expect(ElementType::Struct)
            .unwrap();
        assert_eq!(gen_len, expected_rgs);
        let mut ref_chunk_lens = Vec::new();
        for _ in 0..gen_len {
            let mut last = 0;
            while let Some(f) = d_gen.next_field(&mut last).unwrap() {
                if f.id == 1 && f.ty == FieldType::List {
                    let cols = d_gen
                        .list_header()
                        .unwrap()
                        .expect(ElementType::Struct)
                        .unwrap();
                    for _ in 0..cols {
                        let before = d_gen.remaining();
                        d_gen.skip(FieldType::Struct).unwrap();
                        ref_chunk_lens.push(before - d_gen.remaining());
                    }
                } else {
                    d_gen.skip(f.ty).unwrap();
                }
            }
        }
        let gen_rem = d_gen.remaining();

        // Whole-list skip: adaptive and straight-only.
        let mut d_adp = Decoder::new(&footer[off..]);
        let mut adp = ColumnChunkSkipper::new();
        assert_eq!(adp.skip_row_groups(&mut d_adp).unwrap(), expected_rgs);
        assert_eq!(d_adp.remaining(), gen_rem);

        let mut d_str = Decoder::new(&footer[off..]);
        let mut str_only = ColumnChunkSkipper::straight_only();
        assert_eq!(str_only.skip_row_groups(&mut d_str).unwrap(), expected_rgs);
        assert_eq!(d_str.remaining(), gen_rem);

        // Single-chunk skip parity against every recorded chunk length.
        let mut d_one = Decoder::new(&footer[off..]);
        let mut one_adp = ColumnChunkSkipper::new();
        let n = d_one
            .list_header()
            .unwrap()
            .expect(ElementType::Struct)
            .unwrap();
        let mut idx = 0;
        for _ in 0..n {
            let mut last = 0;
            while let Some(f) = d_one.next_field(&mut last).unwrap() {
                if f.id == 1 && f.ty == FieldType::List {
                    let cols = d_one
                        .list_header()
                        .unwrap()
                        .expect(ElementType::Struct)
                        .unwrap();
                    for _ in 0..cols {
                        let mut d_stateless = d_one.clone();
                        let before = d_one.remaining();
                        one_adp.skip_chunk(&mut d_one).unwrap();
                        let got_adp = before - d_one.remaining();
                        skip_column_chunk(&mut d_stateless).unwrap();
                        let got_str = before - d_stateless.remaining();
                        assert_eq!(got_adp, ref_chunk_lens[idx], "adaptive chunk {idx}");
                        assert_eq!(got_str, ref_chunk_lens[idx], "straight chunk {idx}");
                        idx += 1;
                    }
                } else {
                    d_one.skip(f.ty).unwrap();
                }
            }
        }
        assert_eq!(idx, ref_chunk_lens.len());
        assert_eq!(d_one.remaining(), gen_rem);

        // Summary decode exercises `skip_row_groups` end-to-end.
        let summary = decode_file_summary(footer).unwrap();
        assert_eq!(summary.num_row_groups(), expected_rgs);
    }

    fn make_schema(names_and_types: &[(&str, PhysicalType, Repetition)]) -> Arc<SchemaDescriptor> {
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
    fn parity_homogeneous_with_digit_and_varint_shifts() {
        // Crosses column-name lengths 1 -> 2 -> 3 (`9 -> 10`, `99 -> 100`) and
        // varint widths up through 9-byte offsets (`> 2^56`).
        let cols = 300;
        let names: Vec<String> = (0..cols).map(|i| i.to_string()).collect();
        let spec: Vec<_> = names
            .iter()
            .map(|s| (s.as_str(), PhysicalType::FLOAT, Repetition::OPTIONAL))
            .collect();
        let schema = make_schema(&spec);

        let mut enc = EncodingMask::default();
        enc.insert(Encoding::PLAIN);
        enc.insert(Encoding::RLE_DICTIONARY);
        let pes = vec![
            PageEncodingStats::new(PageType::DICTIONARY_PAGE, Encoding::PLAIN, 1),
            PageEncodingStats::new(PageType::DATA_PAGE, Encoding::RLE_DICTIONARY, 4),
        ];

        let mut rg = RowGroupMetadata::with_capacity(cols);
        for i in 0..cols {
            let shift = (i / 35).min(8) * 7;
            let off = (1i64 << shift).saturating_add(i as i64 * 128);
            let c = ColumnChunkMetadata::new()
                .with_file_offset(off)
                .with_data_page_offset(off.saturating_add(64))
                .with_dictionary_page_offset(Some(off))
                .with_index_page_offset((i % 50 == 0).then_some(off))
                .with_bloom_filter_offset((i % 40 == 0).then_some(off))
                .with_bloom_filter_length((i % 40 == 0).then_some(512))
                .with_encodings(enc)
                .with_compression(CompressionCodec::SNAPPY)
                .with_encoding_stats(Some(pes.clone()))
                .with_num_values(10_000)
                .with_total_uncompressed_size(40_000)
                .with_total_compressed_size(20_000)
                .with_column_index_offset(Some(off))
                .with_column_index_length(Some(128))
                .with_offset_index_offset(Some(off))
                .with_offset_index_length(Some(96))
                .with_statistics(Some(
                    Statistics::new(
                        Some(StatValue::from(i as f32)),
                        Some(StatValue::from(i as f32 + 1.0)),
                    )
                    .with_null_count(Some(3))
                    .with_distinct_count(Some(9_997))
                    .with_nan_count(Some(0)),
                ))
                .with_unencoded_byte_array_data_bytes(Some(12_345))
                .with_definition_level_histogram(Some(LevelHistogram::from(vec![3, 9_997])));
            rg.push_column(c);
        }

        let props = FileProperties::new(2, 10_000, Some("par1-test".into()), None, None);
        for write_path in [true, false] {
            let mut footer = Vec::new();
            encode_footer_body(
                &mut footer,
                &props,
                &schema,
                &[rg.clone(), rg.clone()],
                write_path,
            )
            .unwrap();
            assert_footer_skip_parity(&footer, 2);
        }
    }

    #[test]
    fn parity_heterogeneous_triggers_cooldown_and_recovers() {
        // 1,600 variable-length string chunks (including > MAX_TEMPLATE_LEN)
        // followed by 400 uniform float chunks so the skipper enters cooldown
        // and later re-probes back into Template mode.
        let cols = 200;
        let names: Vec<String> = (0..cols)
            .map(|i| format!("col_{i}_{}", "x".repeat(i % 19)))
            .collect();
        let spec: Vec<_> = names
            .iter()
            .map(|s| (s.as_str(), PhysicalType::BYTE_ARRAY, Repetition::REQUIRED))
            .collect();
        let schema = make_schema(&spec);

        let mut rgs = Vec::new();
        for r in 0..8 {
            let mut rg = RowGroupMetadata::with_capacity(cols);
            for i in 0..cols {
                let l1 = if i == 17 {
                    300
                } else {
                    1 + (i * 7 + r * 13) % 41
                };
                let l2 = 1 + (i * 11 + r * 5) % 37;
                let file_offset = (r * cols + i) as i64 * 1024;
                let mut c = ColumnChunkMetadata::new()
                    .with_file_path((i == 0).then(|| format!("part-{r}.parquet")))
                    .with_file_offset(file_offset)
                    .with_data_page_offset(file_offset + 16)
                    .with_statistics(Some(Statistics::new(
                        Some(StatValue::from_vec(vec![b'a'; l1])),
                        Some(StatValue::from_vec(vec![b'z'; l2])),
                    )));
                // Include a >14-entry encoding_stats list (long list header).
                if i == 5 {
                    c.set_encoding_stats(Some(
                        (0..16)
                            .map(|k| {
                                PageEncodingStats::new(PageType::DATA_PAGE, Encoding::PLAIN, k)
                            })
                            .collect(),
                    ));
                }
                rg.push_column(c);
            }
            rgs.push(rg);
        }

        let props = FileProperties::new(1, 800, None, None, None);
        let mut footer = Vec::new();
        encode_footer_body(&mut footer, &props, &schema, &rgs, true).unwrap();
        assert_footer_skip_parity(&footer, rgs.len());

        // Verify adaptive skipper backed off into cooldown on the
        // variable-length stream, and that `reset()` restores template mode.
        let off = locate_rg_list(&footer);
        let mut dec = Decoder::new(&footer[off..]);
        let mut skipper = ColumnChunkSkipper::new();
        skipper.skip_row_groups(&mut dec).unwrap();
        assert!(matches!(skipper.mode, Mode::Cooldown { .. }));
        assert!(skipper.cooldown_len > INITIAL_COOLDOWN);

        skipper.reset();
        assert_eq!(skipper.mode, Mode::Template);
        assert_eq!(skipper.cooldown_len, INITIAL_COOLDOWN);
        assert_eq!(skipper.template.len, 0);
    }

    #[test]
    fn template_soundness_and_edge_cases() {
        // Struct with i64 (2B varint), i32 (1B varint), binary(4) holding
        // fake stop bytes (0x00), and stop.
        let mut valid = vec![
            0x26, 0xd0, 0x0f, // field 2: i64
            0x15, 0x02, // field 3: i32
            0x18, 0x04, 0x00, 0x00, 0x00, 0x00, // field 4: binary(4)
            0x00, // stop
        ];
        let mut d = Decoder::new(&valid);
        let tmpl = skip_and_record(&mut d, MAX_SKIP_DEPTH).unwrap().unwrap();
        assert_eq!(d.remaining(), 0);
        // Short buffer (`len < padded_len`) exercises `matches_tail`.
        assert!(tmpl.matches(&valid));

        // Padded buffer exercises `matches_unrolled_16`.
        let mut padded = valid.clone();
        padded.resize(32, 0xee);
        assert!(tmpl.matches(&padded));

        // Mutating binary payload with stop/continuation/header bytes still matches.
        valid[7..11].copy_from_slice(&[0xff, 0x00, 0x26, 0x80]);
        assert!(tmpl.matches(&valid));
        padded[7..11].copy_from_slice(&[0xff, 0x00, 0x26, 0x80]);
        assert!(tmpl.matches(&padded));

        // Truncating at every byte boundary must reject.
        for cut in 0..valid.len() {
            assert!(!tmpl.matches(&valid[..cut]), "cut={cut}");
        }

        // Extending 2-byte varint to 3 bytes must reject.
        let mut longer = padded.clone();
        longer[2] |= 0x80;
        assert!(!tmpl.matches(&longer));

        // Mutating field header or binary length must reject.
        let mut bad_hdr = padded.clone();
        bad_hdr[3] = 0x16;
        assert!(!tmpl.matches(&bad_hdr));
        let mut bad_len = padded.clone();
        bad_len[6] = 0x05;
        assert!(!tmpl.matches(&bad_len));

        // 10-byte varint: 10th byte `0x01` fits u64; `0x02` overflows and must reject.
        let mut v10 = vec![0x16];
        v10.extend([0x80; 9]);
        v10.push(0x01);
        v10.push(0x00);
        let mut d10 = Decoder::new(&v10);
        let t10 = skip_and_record(&mut d10, MAX_SKIP_DEPTH).unwrap().unwrap();
        assert_eq!(d10.remaining(), 0);
        assert!(t10.matches(&v10));
        v10[10] = 0x02;
        assert!(!t10.matches(&v10));
        let mut d_ovf = Decoder::new(&v10);
        assert_eq!(
            skip_column_chunk(&mut d_ovf),
            Err(ThriftError::VarintOverflow)
        );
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

        // Long field-id header (`delta == 0`, field id = 99) falls back to generic skip.
        chunk.pop(); // remove outer stop
        chunk.extend([0x05, 0xc6, 0x01, 0x02, 0x00]); // field 99: i32 = 1, stop
        let mut d_gen = Decoder::new(&chunk);
        d_gen.skip(FieldType::Struct).unwrap();
        let mut d_str = Decoder::new(&chunk);
        skip_column_chunk(&mut d_str).unwrap();
        let mut d_adp = Decoder::new(&chunk);
        ColumnChunkSkipper::new().skip_chunk(&mut d_adp).unwrap();
        assert_eq!(
            (d_gen.remaining(), d_str.remaining(), d_adp.remaining()),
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
    fn template_replay_enforces_recorded_min_depth() {
        let levels = usize::from(MAX_SKIP_DEPTH);
        let mut chunk = vec![0x1c; levels - 1];
        chunk.extend(std::iter::repeat_n(0x00, levels));

        let mut skipper = ColumnChunkSkipper::new();
        let mut d_top = Decoder::new(&chunk);
        skipper.skip_chunk(&mut d_top).unwrap();
        assert_eq!(d_top.remaining(), 0);
        assert_eq!(skipper.template.len, chunk.len());
        assert_eq!(skipper.template.min_depth, MAX_SKIP_DEPTH);

        let mut rg = vec![0x19, 0x1c];
        rg.extend_from_slice(&chunk);
        rg.push(0x00);
        assert_eq!(
            skipper.skip_row_group(&mut Decoder::new(&rg)),
            Err(ThriftError::DepthLimit)
        );
        assert_eq!(
            skipper.skip_chunks_depth(&mut Decoder::new(&chunk), 1, MAX_SKIP_DEPTH - 1),
            Err(ThriftError::DepthLimit)
        );

        let mut d_exact = Decoder::new(&chunk);
        skipper
            .skip_chunks_depth(&mut d_exact, 1, MAX_SKIP_DEPTH)
            .unwrap();
        assert_eq!(d_exact.remaining(), 0);
        assert_eq!(skipper.batch_hits, 1);
    }

    #[test]
    fn deferred_row_groups_before_schema_roundtrips() {
        // Encode a FileMetaData where field 4 (`row_groups`) precedes field 2 (`schema`).
        let schema = make_schema(&[("a", PhysicalType::INT32, Repetition::REQUIRED)]);
        let mut rg = RowGroupMetadata::with_capacity(1)
            .with_num_rows(7)
            .with_total_byte_size(28);
        let c = ColumnChunkMetadata::new()
            .with_num_values(7)
            .with_total_compressed_size(28)
            .with_total_uncompressed_size(28)
            .with_data_page_offset(4);
        rg.push_column(c);

        let props = FileProperties::new(1, 7, Some("test".into()), None, None);
        let mut canonical = Vec::new();
        encode_footer_body(&mut canonical, &props, &schema, &[rg], true).unwrap();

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

        let decoded = decode_footer_body(&reordered, &MetadataOptions::new()).unwrap();
        assert_eq!(decoded.num_row_groups(), 1);
        assert_eq!(decoded.row_group(0).num_rows(), 7);
        assert_eq!(decoded.row_group(0).column(0).data_page_offset(), 4);
    }

    #[test]
    fn unrolled_matcher_covers_every_padded_bucket() {
        // Test every bucket from 16 B through 256 B (16..=128 unrolled arms + loop).
        for payload_len in [8, 20, 36, 52, 68, 84, 100, 116, 132, 180, 240] {
            let mut buf = vec![0x18];
            let mut len = payload_len as u64;
            loop {
                let mut b = (len & 0x7f) as u8;
                len >>= 7;
                if len != 0 {
                    b |= 0x80;
                }
                buf.push(b);
                if len == 0 {
                    break;
                }
            }
            buf.extend((0..payload_len).map(|i| (i & 0xff) as u8));
            buf.push(0x00);

            let mut d = Decoder::new(&buf);
            let tmpl = skip_and_record(&mut d, MAX_SKIP_DEPTH).unwrap().unwrap();
            assert_eq!(d.remaining(), 0);
            assert!(tmpl.matches(&buf), "tail payload_len={payload_len}");

            let mut padded = buf.clone();
            padded.resize(buf.len() + 32, 0xaa);
            assert!(tmpl.matches(&padded), "padded payload_len={payload_len}");

            // Flip the stop byte: must reject.
            let stop_idx = buf.len() - 1;
            padded[stop_idx] = 0x01;
            assert!(!tmpl.matches(&padded), "bad stop payload_len={payload_len}");
        }
    }

    const PAST_SKIPPER_FAILURES: &[u64] = &[];

    fn gen_column_chunk_val(
        rng: &mut crate::thrift::diff::tree::DiffRng,
    ) -> Vec<(i16, crate::thrift::diff::tree::ThriftVal)> {
        use crate::thrift::diff::tree::ThriftVal as V;
        let mut meta = Vec::new();
        // 1: type (i32)
        meta.push((1, V::I32(rng.below(8) as i32)));
        // 2: encodings (list<i32>)
        let enc_len = match rng.below(6) {
            0 => 0,
            1 => 15,
            _ => rng.range_usize(1, 5),
        };
        let encs = (0..enc_len)
            .map(|_| V::I32(*rng.pick(&[0, 2, 3, 4, 5, 6, 7, 8, 9, 42])))
            .collect();
        meta.push((2, V::List(ElementType::I32, encs)));
        // 3: path_in_schema (list<string>)
        if rng.chance(85) {
            let depth = rng.range_usize(1, 3);
            let parts = (0..depth)
                .map(|k| V::Binary(format!("c{k}_{}", rng.below(10_000)).into_bytes()))
                .collect();
            meta.push((3, V::List(ElementType::Binary, parts)));
        }
        // 4: codec, 5: num_values, 6: uncompressed, 7: compressed
        meta.push((4, V::I32(rng.below(8) as i32)));
        meta.push((5, V::I64(rng.boundary_i64())));
        meta.push((6, V::I64(rng.boundary_i64())));
        meta.push((7, V::I64(rng.boundary_i64())));
        // 8: key_value_metadata (optional list<KeyValue>)
        if rng.chance(15) {
            let kv = V::Struct(vec![
                (1, V::Binary(b"k".to_vec())),
                (2, V::Binary(rng.boundary_bytes(8))),
            ]);
            meta.push((8, V::List(ElementType::Struct, vec![kv])));
        }
        // 9: data_page_offset, 10: index, 11: dict
        meta.push((9, V::I64(rng.boundary_i64())));
        if rng.chance(25) {
            meta.push((10, V::I64(rng.boundary_i64())));
        }
        if rng.chance(60) {
            meta.push((11, V::I64(rng.boundary_i64())));
        }
        // 12: statistics
        if rng.chance(70) {
            let mut st = Vec::new();
            if rng.chance(30) {
                st.push((1, V::Binary(rng.boundary_bytes(24))));
            }
            if rng.chance(30) {
                st.push((2, V::Binary(rng.boundary_bytes(24))));
            }
            if rng.chance(80) {
                st.push((3, V::I64(rng.boundary_i64())));
            }
            if rng.chance(50) {
                st.push((4, V::I64(rng.boundary_i64())));
            }
            if rng.chance(75) {
                st.push((5, V::Binary(rng.boundary_bytes(32))));
            }
            if rng.chance(75) {
                st.push((6, V::Binary(rng.boundary_bytes(32))));
            }
            if rng.chance(50) {
                st.push((7, V::Bool(rng.chance(50))));
            }
            if rng.chance(50) {
                st.push((8, V::Bool(rng.chance(50))));
            }
            if rng.chance(30) {
                st.push((9, V::I64(rng.boundary_i64())));
            }
            meta.push((12, V::Struct(st)));
        }
        // 13: encoding_stats
        if rng.chance(55) {
            let n = match rng.below(6) {
                0 => 0,
                1 => 16,
                _ => rng.range_usize(1, 3),
            };
            let items = (0..n)
                .map(|_| {
                    V::Struct(vec![
                        (1, V::I32(*rng.pick(&[0, 1, 2, 3, 99]))),
                        (2, V::I32(*rng.pick(&[0, 3, 5, 8, 99]))),
                        (3, V::I32(rng.boundary_i32())),
                    ])
                })
                .collect();
            meta.push((13, V::List(ElementType::Struct, items)));
        }
        // 14/15: bloom_filter_offset / length
        if rng.chance(35) {
            meta.push((14, V::I64(rng.boundary_i64())));
            if rng.chance(85) {
                meta.push((15, V::I32(rng.boundary_i32())));
            }
        }
        // 16: size_statistics
        if rng.chance(40) {
            let mut ss = Vec::new();
            if rng.chance(60) {
                ss.push((1, V::I64(rng.boundary_i64())));
            }
            if rng.chance(50) {
                let h = (0..rng.range_usize(1, 4))
                    .map(|_| V::I64(rng.boundary_i64()))
                    .collect();
                ss.push((2, V::List(ElementType::I64, h)));
            }
            if rng.chance(50) {
                let h = (0..rng.range_usize(1, 4))
                    .map(|_| V::I64(rng.boundary_i64()))
                    .collect();
                ss.push((3, V::List(ElementType::I64, h)));
            }
            meta.push((16, V::Struct(ss)));
        }
        // 17: geospatial_statistics
        if rng.chance(40) {
            let mut gs = Vec::new();
            if rng.chance(75) {
                let mut bb = vec![
                    (1, V::Double(rng.boundary_f64_bits())),
                    (2, V::Double(rng.boundary_f64_bits())),
                    (3, V::Double(rng.boundary_f64_bits())),
                    (4, V::Double(rng.boundary_f64_bits())),
                ];
                if rng.chance(40) {
                    bb.push((5, V::Double(rng.boundary_f64_bits())));
                    bb.push((6, V::Double(rng.boundary_f64_bits())));
                }
                if rng.chance(40) {
                    bb.push((7, V::Double(rng.boundary_f64_bits())));
                    bb.push((8, V::Double(rng.boundary_f64_bits())));
                }
                gs.push((1, V::Struct(bb)));
            }
            if rng.chance(60) {
                let n = match rng.below(5) {
                    0 => 0,
                    1 => 16,
                    _ => rng.range_usize(1, 5),
                };
                let vals = (0..n).map(|_| V::I32(rng.boundary_i32())).collect();
                gs.push((2, V::List(ElementType::I32, vals)));
            }
            meta.push((17, V::Struct(gs)));
        }

        let mut chunk = Vec::new();
        if rng.chance(15) {
            chunk.push((
                1,
                V::Binary(format!("part-{}.parquet", rng.below(99)).into_bytes()),
            ));
        }
        if rng.chance(90) {
            chunk.push((2, V::I64(rng.boundary_i64())));
        }
        chunk.push((3, V::Struct(meta)));
        if rng.chance(45) {
            chunk.push((4, V::I64(rng.boundary_i64())));
            chunk.push((5, V::I32(rng.boundary_i32())));
        }
        if rng.chance(45) {
            chunk.push((6, V::I64(rng.boundary_i64())));
            chunk.push((7, V::I32(rng.boundary_i32())));
        }
        chunk
    }

    fn generic_skip_struct(buf: &[u8]) -> ThriftResult<usize> {
        let mut d = Decoder::new(buf);
        d.skip(FieldType::Struct)?;
        Ok(buf.len() - d.remaining())
    }

    fn generic_skip_row_groups(buf: &[u8]) -> ThriftResult<(usize, usize)> {
        let mut d = Decoder::new(buf);
        let n = d.list_header()?.expect(ElementType::Struct)?;
        for _ in 0..n {
            let mut last = 0i16;
            while let Some(f) = d.next_field(&mut last)? {
                d.skip_value_depth(f.ty, MAX_SKIP_DEPTH - 1)?;
            }
        }
        Ok((n, d.remaining()))
    }

    #[test]
    fn skipper_differential_random_and_mutated() {
        use crate::thrift::diff::tree::{
            DiffRng, EmitPolicy, emit_struct_with_tokens, emit_varint_padded,
            gen_deep_nested_bytes, mutate_tokens, run_cases,
        };

        run_cases(
            "metadata::decode::skip::tests::skipper_differential_random_and_mutated",
            0x5c19_0001_a1b2_c3d4,
            500,
            PAST_SKIPPER_FAILURES,
            |seed| {
                let mut rng = DiffRng::new(seed);

                // 1) Single-chunk template soundness + straight/adaptive exact parity.
                let chunk = gen_column_chunk_val(&mut rng);
                let policy = match rng.below(3) {
                    0 => EmitPolicy {
                        trailing_max: 32,
                        ..EmitPolicy::CANONICAL
                    },
                    1 => EmitPolicy::STANDARD_NON_CANONICAL,
                    _ => EmitPolicy::PARQUET_QUIRKS,
                };
                let emitted = emit_struct_with_tokens(&chunk, &mut rng, policy);
                let want_len = emitted.struct_bytes().len();
                assert_eq!(generic_skip_struct(&emitted.bytes), Ok(want_len));

                let mut d_rec = Decoder::new(&emitted.bytes);
                let tmpl = skip_and_record(&mut d_rec, MAX_SKIP_DEPTH).unwrap();
                assert_eq!(emitted.bytes.len() - d_rec.remaining(), want_len);

                if let Some(ref t) = tmpl {
                    assert_eq!(t.len, want_len);
                    assert!(
                        t.matches(&emitted.bytes),
                        "template must match its own source"
                    );
                    // Truncations must never match.
                    for cut in [0, 1, want_len / 2, want_len.saturating_sub(1)] {
                        assert!(
                            !t.matches(&emitted.bytes[..cut]),
                            "template matched cut={cut}"
                        );
                    }
                }

                // Hunt false positives on mutated copies of the learned chunk.
                for _ in 0..6 {
                    let mutated = if rng.chance(10) {
                        let depth = rng.range_usize(61, 67);
                        gen_deep_nested_bytes(&mut rng, depth)
                    } else {
                        mutate_tokens(&emitted, &mut rng)
                    };
                    let want = generic_skip_struct(&mutated);
                    if let Some(ref t) = tmpl
                        && t.matches(&mutated)
                    {
                        assert_eq!(
                            want,
                            Ok(t.len),
                            "Template::matches false positive on {mutated:02x?}"
                        );
                    }
                    let mut d_str = Decoder::new(&mutated);
                    let got_str =
                        skip_column_chunk(&mut d_str).map(|()| mutated.len() - d_str.remaining());
                    assert_eq!(got_str, want, "straight skip mismatch on {mutated:02x?}");

                    let mut sk = ColumnChunkSkipper::new();
                    if let Some(t) = tmpl {
                        sk.template = t;
                    }
                    let mut d_adp = Decoder::new(&mutated);
                    let got_adp = sk
                        .skip_chunk(&mut d_adp)
                        .map(|()| mutated.len() - d_adp.remaining());
                    assert_eq!(got_adp, want, "adaptive skip mismatch on {mutated:02x?}");
                }

                // 2) Multi-row-group list stream exercising Template, relearn, and Cooldown.
                let num_rgs = rng.range_usize(1, 3);
                let mut stream = Vec::new();
                if num_rgs < 15 && rng.chance(70) {
                    stream.push(((num_rgs as u8) << 4) | 0x0c);
                } else {
                    stream.push(0xfc);
                    emit_varint_padded(&mut stream, num_rgs as u64, 1);
                }
                let inject_corrupt = rng.chance(25);
                let corrupt_rg = rng.below(num_rgs);
                let base_chunk = gen_column_chunk_val(&mut rng);
                let base_bytes =
                    emit_struct_with_tokens(&base_chunk, &mut rng, EmitPolicy::CANONICAL);

                for rg_idx in 0..num_rgs {
                    let cols = rng.range_usize(0, 72);
                    let homogeneous = rng.chance(50);
                    // Field 1: list<ColumnChunk>
                    stream.push(0x19);
                    if cols == 0 && rng.chance(35) {
                        stream.push(0x00); // fastparquet empty list
                    } else if cols < 15 && rng.chance(70) {
                        stream.push(((cols as u8) << 4) | 0x0c);
                    } else {
                        stream.push(0xfc);
                        emit_varint_padded(&mut stream, cols as u64, 1);
                    }
                    let corrupt_col = if inject_corrupt && rg_idx == corrupt_rg && cols > 0 {
                        Some(rng.below(cols))
                    } else {
                        None
                    };
                    for c_idx in 0..cols {
                        if corrupt_col == Some(c_idx) {
                            let bad = mutate_tokens(&base_bytes, &mut rng);
                            stream.extend_from_slice(&bad);
                        } else if homogeneous && rng.chance(85) {
                            stream.extend_from_slice(base_bytes.struct_bytes());
                        } else {
                            let c = gen_column_chunk_val(&mut rng);
                            let p = if rng.chance(50) {
                                EmitPolicy::CANONICAL
                            } else {
                                EmitPolicy {
                                    trailing_max: 0,
                                    ..EmitPolicy::PARQUET_QUIRKS
                                }
                            };
                            stream.extend_from_slice(
                                emit_struct_with_tokens(&c, &mut rng, p).struct_bytes(),
                            );
                        }
                    }
                    // Field 2: total_byte_size, field 3: num_rows, stop.
                    stream.extend_from_slice(&[0x16, 0x00, 0x16, 0x00, 0x00]);
                }
                let pad = rng.below(24);
                for _ in 0..pad {
                    stream.push(rng.next_u64() as u8);
                }

                let want = generic_skip_row_groups(&stream);
                let mut d_adp = Decoder::new(&stream);
                let got_adp = ColumnChunkSkipper::new()
                    .skip_row_groups(&mut d_adp)
                    .map(|n| (n, d_adp.remaining()));
                assert_eq!(got_adp, want, "adaptive skip_row_groups mismatch");

                let mut d_str = Decoder::new(&stream);
                let got_str = ColumnChunkSkipper::straight_only()
                    .skip_row_groups(&mut d_str)
                    .map(|n| (n, d_str.remaining()));
                assert_eq!(got_str, want, "straight skip_row_groups mismatch");
            },
        );
    }

    #[test]
    fn skipper_handles_geospatial_statistics_at_every_tier_and_depth_boundary() {
        use crate::geospatial::{BoundingBox, GeospatialStatistics};
        use crate::types::LogicalType;

        let leaf = PrimitiveType::builder("geom", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::geometry(None))
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![leaf.into()])
                .build()
                .unwrap(),
        ));
        let geo = GeospatialStatistics::new(
            Some(
                BoundingBox::new(-180.0, 180.0, -90.0, 90.0)
                    .with_z_range(0.0, 1000.0)
                    .with_m_range(1.0, 2.0),
            ),
            Some(vec![1, 2, 1001, 2002]),
        );
        let chunk = ColumnChunkMetadata::new()
            .with_encodings(EncodingMask::new_from_encodings(
                [Encoding::PLAIN, Encoding::RLE].iter(),
            ))
            .with_num_values(42)
            .with_total_uncompressed_size(128)
            .with_total_compressed_size(96)
            .with_data_page_offset(4)
            .with_unencoded_byte_array_data_bytes(Some(80))
            .with_geospatial_statistics(Some(geo));
        let rg = RowGroupMetadata::from_columns([chunk]).with_num_rows(42);
        let props = FileProperties::new(2, 42, None, None, None);
        let mut footer = Vec::new();
        encode_footer_body(&mut footer, &props, &schema, &[rg], true).unwrap();

        let off = locate_rg_list(&footer);
        let mut d_rg = Decoder::new(&footer[off..]);
        assert_eq!(d_rg.list_header().unwrap().len, 1);
        let mut last = 0;
        let f = d_rg.next_field(&mut last).unwrap().unwrap();
        assert_eq!(f.id, FIELD_RG_COLUMNS);
        assert_eq!(d_rg.list_header().unwrap().len, 1);
        let chunk_slice = d_rg.as_slice();
        let expected_len = generic_skip_struct(chunk_slice).unwrap();

        // Tier 2 (straight-line canonical) must succeed directly.
        let mut d_straight = Decoder::new(chunk_slice);
        assert!(try_skip_column_chunk_straight(&mut d_straight).is_some());
        assert_eq!(chunk_slice.len() - d_straight.remaining(), expected_len);

        // Tier 1 (template record + match) must succeed on identical geometry chunks.
        let mut d_rec = Decoder::new(chunk_slice);
        let tmpl = skip_and_record(&mut d_rec, MAX_SKIP_DEPTH)
            .unwrap()
            .expect("geospatial chunk fits template");
        assert_eq!(tmpl.len, expected_len);
        assert_eq!(tmpl.min_depth, 4);
        assert!(tmpl.matches(chunk_slice));

        // Depth boundary: depth 4 succeeds, depth 3 hits DepthLimit identically to Decoder::skip.
        let mut d_ok = Decoder::new(chunk_slice);
        assert_eq!(skip_column_chunk_straight_depth(&mut d_ok, 4), Ok(()));
        assert_eq!(chunk_slice.len() - d_ok.remaining(), expected_len);

        let mut d_err = Decoder::new(chunk_slice);
        assert_eq!(
            skip_column_chunk_straight_depth(&mut d_err, 3),
            Err(ThriftError::DepthLimit)
        );
        let mut d_gen = Decoder::new(chunk_slice);
        assert_eq!(d_gen.skip_struct_depth(3), Err(ThriftError::DepthLimit));
    }
}
