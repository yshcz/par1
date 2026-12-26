//! Thrift deserialization of the footer and page index, straight from a byte
//! slice into the native types. Each struct is decoded with a single `match`
//! on field id and no intermediate Thrift struct.
//!
//! # Submodules & fast-path invariant
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`footer`] | Tail magic/length check, `FileMetaData` & `FileSummary` entry points |
//! | [`schema`] | Flattened `SchemaElement` list → `Arc<SchemaDescriptor>` |
//! | [`row_group`] | `RowGroup` / `ColumnChunk` / `ColumnMetaData` decode & canonical skip |
//! | [`skip`] | Three-tier safe `ColumnChunk` / `RowGroup` skipper (template, straight-line cascade, generic fallback) |
//! | [`page_index`] | Out-of-line `ColumnIndex` & `OffsetIndex` decoding & overlap checks |
//!
//! Fast paths in `row_group` and `skip` target canonical ascending short-delta
//! field headers and return `Option<T>` / `Option<()>`. On any unexpected
//! header, unknown field, EOF, or overflow, the caller rewinds the [`Decoder`]
//! cursor and delegates to the general field loop or [`Decoder::skip`], so
//! byte boundaries, duplicate-field rules, and error variants stay identical.
//!
//! # Untrusted input & resource bounds
//!
//! Every count, length, and offset in the input is untrusted:
//! - No input can cause a panic or arithmetic overflow.
//! - List pre-allocations are capped by how many smallest-possible elements
//!   the remaining bytes can encode; valid large footers (e.g. millions of
//!   row groups) are not artificially limited.
//! - Two amplification vectors are bounded: schema leaf descriptors (each
//!   holding its full path) may take at most 64x the footer size, and page
//!   index byte ranges in a file must not overlap so each byte is decoded
//!   at most once.
//!
//! # Duplicate fields
//!
//! Repeating a field id in a struct (or a member in a union) is always an
//! error. Valid Thrift writers never emit a field twice, and allowing either
//! occurrence to win could let a second schema invalidate row groups decoded
//! against the first or merge two `ColumnMetaData` structs. Duplicate tracking
//! covers field ids `0..64` (every field defined here); ids outside `0..64`
//! are skipped unchecked.
//!
//! # Forward compatibility
//!
//! Unknown fields, unknown union members, and known fields with an unexpected
//! wire type are skipped (a required field with a wrong wire type then fails
//! as missing). Unknown enum/type values are handled as follows:
//! - `LogicalType`, `ColumnOrder`, `ConvertedType`: read as their
//!   `_Unknown`-style variant (`Time`/`Timestamp` with an unknown unit reads
//!   as [`LogicalType::_Unknown`](crate::types::LogicalType::_Unknown)). Next to an unknown `LogicalType`, a known
//!   `ConvertedType` wins (as a fallback for older readers); an unknown
//!   `ConvertedType` is always dropped (schema builders only accept the
//!   converted type implied by a known logical type).
//! - `ColumnMetaData.encodings`: unknown codes are omitted from
//!   [`EncodingMask`](crate::types::EncodingMask).
//! - `ColumnMetaData.encoding_stats`: reads as `None` if any entry has an
//!   unknown page type or encoding, rather than returning a partial list.
//! - `BoundaryOrder`: unknown values read as [`BoundaryOrder::UNORDERED`](crate::types::BoundaryOrder::UNORDERED).
//! - Physical types, repetitions, and compression codecs: errors, since
//!   the data cannot be read without knowing them.
//!
//! # Unstored & unsupported fields
//!
//! - Validated but not stored: `ColumnMetaData.type` (checked against the
//!   schema leaf).
//! - Skipped: `path_in_schema` (optional for writers), column key-value
//!   metadata, and footer encryption fields.
//! - Rejected: encrypted column chunks return
//!   [`ParquetErrorKind::NYI`](crate::errors::ParquetErrorKind::NYI).
//!
//! # Statistics
//!
//! - Uses `min_value`/`max_value` when either is set; otherwise falls back to
//!   the deprecated `min`/`max`.
//! - Fixed-width values are cut to the type's width (`BOOLEAN` to `0` or `1`).
//!   A value shorter than the width drops min/max while keeping counts, and
//!   negative counts read as unknown.
//! - Flags are preserved so re-writing the statistics emits the same fields.
//!
//! # Level histograms
//!
//! A histogram must have one entry per level of its leaf (`0..=max_level`),
//! or one per `(level, page)` in a column index. Histograms of any other
//! length are dropped while keeping the rest of the chunk or index, so
//! histograms summed across row groups always share the same length. When the
//! leaf is unknown ([`decode_column_index`]), only divisibility by the page
//! count is checked; [`decode_leaf_column_index`] is given the leaf.
//!
//! # Logical types
//!
//! A logical type that the specification does not define on the leaf's
//! physical type reads as [`LogicalType::_Unknown`](crate::types::LogicalType::_Unknown)
//! (see [`schema_from_elements`](crate::schema::schema_from_elements)).

mod footer;
mod lazy;
mod page_index;
mod row_group;
mod schema;
mod skip;

pub use footer::{
    FOOTER_TAIL_LEN, FileSummary, FooterLocation, decode_file_summary, decode_footer,
    decode_footer_body, locate_footer,
};
pub use lazy::{
    ChunkIndexLocations, RowGroupSummary, ThriftFooter, decode_lazy_footer, decode_lazy_footer_body,
};
pub use page_index::{
    column_index_range, decode_column_index, decode_leaf_column_index, decode_offset_index,
    decode_page_indexes, offset_index_range,
};
pub use skip::{ColumnChunkSkipper, skip_column_chunk};

use std::fmt;

use crate::errors::ParquetError;
use crate::thrift::{self, Decoder, ElementType, Fields, ThriftError};
use crate::types::PhysicalType;

/// A decode error without heap data, for the hot paths. It converts into a
/// [`ParquetError`] at the boundary, with context.
#[derive(Debug, Clone, Copy)]
struct DecodeError {
    kind: ErrorKind,
    /// The column chunk the error is in.
    column: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
enum ErrorKind {
    Thrift(ThriftError),
    Nyi(&'static str),
    ColumnCount { schema: usize, row_group: usize },
}

type DecodeResult<T> = std::result::Result<T, DecodeError>;

impl From<ThriftError> for DecodeError {
    #[inline]
    fn from(e: ThriftError) -> Self {
        Self {
            kind: ErrorKind::Thrift(e),
            column: None,
        }
    }
}

impl From<ErrorKind> for DecodeError {
    #[inline]
    fn from(kind: ErrorKind) -> Self {
        Self { kind, column: None }
    }
}

impl DecodeError {
    fn in_column(self, column: usize) -> Self {
        Self {
            column: self.column.or(Some(column)),
            ..self
        }
    }

    #[cold]
    #[inline(never)]
    fn into_parquet(self, context: fmt::Arguments<'_>) -> ParquetError {
        let column = self
            .column
            .map_or_else(String::new, |c| format!(", column {c}"));
        let message = match self.kind {
            ErrorKind::Thrift(e) => format!("{context}{column}: {e}"),
            ErrorKind::Nyi(what) => format!("{context}{column}: {what}"),
            ErrorKind::ColumnCount { schema, row_group } => format!(
                "{context}: Column count mismatch. Schema has {schema} columns while Row Group has {row_group}"
            ),
        };
        // A collection longer than the input (`TooManyElements`) is General
        // here, where the input is always the whole footer or index, and EOF
        // in the page header reader, which may be given a prefix.
        match self.kind {
            ErrorKind::Thrift(ThriftError::Eof) => ParquetError::eof(message),
            ErrorKind::Nyi(_) => ParquetError::nyi(message),
            _ => ParquetError::general(message),
        }
    }
}

#[cold]
#[inline(never)]
fn footer_error(e: impl Into<DecodeError>) -> ParquetError {
    e.into().into_parquet(format_args!("Parquet footer"))
}

#[inline]
fn invalid(what: &'static str) -> DecodeError {
    ThriftError::Invalid(what).into()
}

/// [`thrift::require`] with the error of this module.
#[inline]
fn require<const N: usize>(seen: u8, names: &[&'static str; N]) -> DecodeResult<()> {
    Ok(thrift::require(seen, names)?)
}

/// What [`decode_footer_body`] leaves out of each column chunk.
///
/// The statistics of wide files dominate the decode time of their footers;
/// a reader that does not prune by them can skip them. Skipped fields read
/// as `None`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MetadataOptions {
    skip_statistics: bool,
    skip_size_statistics: bool,
    skip_encoding_stats: bool,
    skip_geospatial_statistics: bool,
}

impl MetadataOptions {
    /// Options that decode every field.
    pub const fn new() -> Self {
        Self {
            skip_statistics: false,
            skip_size_statistics: false,
            skip_encoding_stats: false,
            skip_geospatial_statistics: false,
        }
    }

    /// Sets whether `ColumnMetaData.statistics` is skipped.
    pub const fn with_skip_statistics(self, skip: bool) -> Self {
        Self {
            skip_statistics: skip,
            ..self
        }
    }

    /// Sets whether `ColumnMetaData.size_statistics` (the unencoded byte
    /// array size and the level histograms) is skipped.
    pub const fn with_skip_size_statistics(self, skip: bool) -> Self {
        Self {
            skip_size_statistics: skip,
            ..self
        }
    }

    /// Sets whether `ColumnMetaData.encoding_stats` is skipped.
    pub const fn with_skip_encoding_stats(self, skip: bool) -> Self {
        Self {
            skip_encoding_stats: skip,
            ..self
        }
    }

    /// Sets whether `ColumnMetaData.geospatial_statistics` is skipped.
    pub const fn with_skip_geospatial_statistics(self, skip: bool) -> Self {
        Self {
            skip_geospatial_statistics: skip,
            ..self
        }
    }

    /// Whether the statistics are skipped.
    pub const fn skip_statistics(&self) -> bool {
        self.skip_statistics
    }

    /// Whether the size statistics are skipped.
    pub const fn skip_size_statistics(&self) -> bool {
        self.skip_size_statistics
    }

    /// Whether the encoding stats are skipped.
    pub const fn skip_encoding_stats(&self) -> bool {
        self.skip_encoding_stats
    }

    /// Whether the geospatial statistics are skipped.
    pub const fn skip_geospatial_statistics(&self) -> bool {
        self.skip_geospatial_statistics
    }
}

/// A string that need not be UTF-8, for the informational fields.
#[inline]
fn lossy_string(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => String::from_utf8_lossy(bytes).into_owned(),
    }
}

/// The capacity to reserve for a list of `len` elements of at least
/// `min_len` bytes each, of which the `remaining` bytes can hold only so
/// many. The `MIN_*_LEN` constants of the submodules give `min_len`: a
/// field takes at least a header byte and a value byte, a `bool` field one
/// byte, a struct a stop byte.
#[inline]
fn capacity(len: usize, remaining: usize, min_len: usize) -> usize {
    len.min(remaining / min_len.max(1))
}

/// Reads a list of `elem` elements with `read`.
#[inline]
fn read_list<'a, T>(
    r: &mut Decoder<'a>,
    elem: ElementType,
    min_len: usize,
    mut read: impl FnMut(&mut Decoder<'a>) -> DecodeResult<T>,
) -> DecodeResult<Vec<T>> {
    let len = r.list_header()?.expect(elem)?;
    let mut out = Vec::with_capacity(capacity(len, r.remaining(), min_len));
    for _ in 0..len {
        out.push(read(r)?);
    }
    Ok(out)
}

#[inline]
fn read_i64_list(r: &mut Decoder<'_>) -> DecodeResult<Vec<i64>> {
    let len = r.list_header()?.expect(ElementType::I64)?;
    if len <= r.remaining() {
        let mut out = Vec::with_capacity(len);
        r.read_i64s_into(&mut out, len)?;
        return Ok(out);
    }
    let mut out = Vec::with_capacity(capacity(len, r.remaining(), 1));
    for _ in 0..len {
        out.push(r.i64_inline()?);
    }
    Ok(out)
}

#[inline]
fn physical_type(code: i32) -> DecodeResult<PhysicalType> {
    PhysicalType::from_code(code).ok_or_else(|| invalid("unknown physical type"))
}
