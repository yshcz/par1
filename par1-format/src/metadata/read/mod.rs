//! Thrift deserialization of the footer and page index, straight from a byte
//! slice into the native types. Each struct is decoded with a single `match`
//! on field id and no intermediate Thrift struct.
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
//! - Physical types, repetitions, and compression codecs: **errors**, since
//!   the data cannot be read without knowing them.
//!
//! # Unstored & unsupported fields
//!
//! - Validated but not stored: `ColumnMetaData.type` (checked against the
//!   schema leaf).
//! - Skipped: `path_in_schema` (optional for writers), column key-value
//!   metadata, geospatial statistics, `RowGroup.total_compressed_size` (sum of
//!   its chunks), and footer encryption fields.
//! - Rejected: encrypted column chunks return [`ParquetError::NYI`].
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
//! leaf is unknown ([`read_column_index`]), only divisibility by the page
//! count is checked.

mod footer;
mod page_index;
mod row_group;
mod schema;

pub use footer::{
    FOOTER_TAIL_LEN, FileSummary, FooterLocation, locate_footer, read_file_metadata,
    read_file_summary, read_footer,
};
pub use page_index::{
    column_index_range, offset_index_range, read_column_index, read_offset_index, read_page_indexes,
};

use std::fmt;

use crate::errors::ParquetError;
use crate::thrift::{ElementType, FieldHeader, FieldType, Reader, ThriftError, ThriftResult};
use crate::types::Type;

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
        match self.kind {
            ErrorKind::Thrift(ThriftError::Eof) => ParquetError::EOF(message),
            ErrorKind::Nyi(_) => ParquetError::NYI(message),
            _ => ParquetError::General(message),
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

/// The fields of a struct as they are read: [`Reader::next_field`], and an
/// error for a field id from 0 to 63 (every field this crate reads) that
/// occurs a second time.
#[derive(Default)]
struct Fields {
    last: i16,
    seen: u64,
}

impl Fields {
    #[inline]
    fn next(&mut self, r: &mut Reader<'_>) -> ThriftResult<Option<FieldHeader>> {
        let Some(f) = r.next_field(&mut self.last)? else {
            return Ok(None);
        };
        if let Ok(id @ 0..64) = u8::try_from(f.id) {
            let bit = 1 << id;
            if self.seen & bit != 0 {
                return Err(ThriftError::Invalid("a field occurs twice in a struct"));
            }
            self.seen |= bit;
        }
        Ok(Some(f))
    }
}

/// Fails with the first of `names` whose bit is not set in `seen`.
#[inline]
fn require(seen: u8, names: &[&'static str]) -> DecodeResult<()> {
    let all = (1u8 << names.len()) - 1;
    if seen & all == all {
        return Ok(());
    }
    let first = (!seen & all).trailing_zeros() as usize;
    Err(ThriftError::MissingField(names[first]).into())
}

/// What [`read_file_metadata`] leaves out of each column chunk.
///
/// The statistics of wide files dominate the decode time of their footers;
/// a reader that does not prune by them can skip them. Skipped fields read
/// as `None`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MetadataOptions {
    skip_statistics: bool,
    skip_size_statistics: bool,
    skip_encoding_stats: bool,
}

impl MetadataOptions {
    /// Options that decode every field.
    pub const fn new() -> Self {
        Self {
            skip_statistics: false,
            skip_size_statistics: false,
            skip_encoding_stats: false,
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
}

/// Skips a value and returns its bytes.
fn skip_raw<'a>(r: &mut Reader<'a>, ty: FieldType) -> ThriftResult<&'a [u8]> {
    let start = r.as_slice();
    r.skip(ty)?;
    Ok(&start[..start.len() - r.remaining()])
}

/// A string that need not be UTF-8, for the informational fields.
fn lossy_string(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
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
fn read_list<'a, T>(
    r: &mut Reader<'a>,
    elem: ElementType,
    min_len: usize,
    mut read: impl FnMut(&mut Reader<'a>) -> DecodeResult<T>,
) -> DecodeResult<Vec<T>> {
    let len = r.list_header()?.expect(elem)?;
    let mut out = Vec::with_capacity(capacity(len, r.remaining(), min_len));
    for _ in 0..len {
        out.push(read(r)?);
    }
    Ok(out)
}

fn read_i64_list(r: &mut Reader<'_>) -> DecodeResult<Vec<i64>> {
    read_list(r, ElementType::I64, 1, |r| Ok(r.i64()?))
}

/// The variant of `variants` whose code is `code`: `TryFrom<i32>` without
/// the allocation of its error for an unknown code.
fn from_code<T: Copy + Into<i32>>(variants: &[T], code: i32) -> Option<T> {
    variants.iter().copied().find(|&v| v.into() == code)
}

fn physical_type(code: i32) -> DecodeResult<Type> {
    from_code(Type::VARIANTS, code).ok_or_else(|| invalid("unknown physical type"))
}
