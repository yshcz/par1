//! Decoding of page headers, straight from the bytes in front of a page body
//! into borrowed native types, with one pass and no allocation.

use std::fmt;

use super::PageStatistics;
use crate::errors::{ParquetError, Result};
use crate::thrift::{FieldType, Fields, Reader, ThriftError, ThriftResult, require};
use crate::types::{Encoding, PageType};

#[cfg(test)]
mod tests;

/// An encoding as a page header stores it: a Thrift code, which may be one
/// this crate does not know (an encoding newer than it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EncodingCode(i32);

impl EncodingCode {
    /// The encoding of the code `code`, known or not.
    #[inline]
    pub const fn new(code: i32) -> Self {
        Self(code)
    }

    /// The Thrift code.
    #[inline]
    pub const fn code(self) -> i32 {
        self.0
    }

    /// The encoding, `None` if this crate does not know the code.
    #[inline]
    pub fn known(self) -> Option<Encoding> {
        Encoding::VARIANTS
            .iter()
            .copied()
            .find(|&e| i32::from(e) == self.0)
    }

    /// The encoding, or a [`ParquetError::NYI`] if this crate does not know
    /// the code.
    #[inline]
    pub fn encoding(self) -> Result<Encoding> {
        self.known().ok_or_else(|| self.unknown_error())
    }

    #[cold]
    #[inline(never)]
    fn unknown_error(self) -> ParquetError {
        ParquetError::NYI(format!("Encoding {} is not supported", self.0))
    }
}

impl From<Encoding> for EncodingCode {
    #[inline]
    fn from(e: Encoding) -> Self {
        Self(e.into())
    }
}

impl PartialEq<Encoding> for EncodingCode {
    #[inline]
    fn eq(&self, other: &Encoding) -> bool {
        self.0 == i32::from(*other)
    }
}

impl fmt::Display for EncodingCode {
    /// The name of a known encoding, the code of another.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.known() {
            Some(e) => write!(f, "{e}"),
            None => write!(f, "unknown encoding {}", self.0),
        }
    }
}

/// What [`read_page_header`] decodes besides the fields every reader needs.
///
/// Page statistics are skipped by default: most reads do not look at them
/// (the column index holds the same values for pruning), and they are most
/// of the bytes of a header that has them.
///
/// Skipping is cheap because the statistics struct is then skipped as a
/// Thrift value, not decoded: its framing is checked (wire types, lengths,
/// nesting depth), but not what only decoding notices, a field that occurs
/// twice or a field id past `i16::MAX`. A header whose statistics are
/// malformed in such a way reads with the statistics skipped and fails with
/// them decoded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PageHeaderOptions {
    statistics: bool,
}

impl PageHeaderOptions {
    /// Options that skip the statistics.
    pub const fn new() -> Self {
        Self { statistics: false }
    }

    /// Sets whether the statistics of data pages are decoded; when they are
    /// not, they read as `None`, and a duplicate field or a field id
    /// overflow inside them goes unnoticed (see [`PageHeaderOptions`]).
    pub const fn with_statistics(self, read: bool) -> Self {
        Self { statistics: read }
    }

    /// Whether the statistics are decoded.
    pub const fn statistics(&self) -> bool {
        self.statistics
    }
}

/// A page header read by [`read_page_header`]. Sizes exclude the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHeader<'a> {
    /// The size of the body after decompression (Thrift
    /// `uncompressed_page_size`); for a Data Page v2, the level bytes
    /// included.
    pub uncompressed_size: usize,
    /// The size of the body in the file (Thrift `compressed_page_size`):
    /// the next page starts this many bytes after the header.
    pub compressed_size: usize,
    /// The CRC-32 of the body as stored in the file, if the writer wrote one.
    pub crc: Option<u32>,
    /// The page type and its fields.
    pub kind: PageKind<'a>,
}

impl<'a> PageHeader<'a> {
    /// The statistics of a data page, if it has them and they were decoded.
    #[inline]
    pub fn statistics(&self) -> Option<&PageStatistics<'a>> {
        match &self.kind {
            PageKind::DataPage(h) => h.statistics.as_ref(),
            PageKind::DataPageV2(h) => h.statistics.as_ref(),
            _ => None,
        }
    }
}

/// The type of a page, with the fields of its page-specific header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageKind<'a> {
    /// A Data Page v1.
    DataPage(DataPageV1Fields<'a>),
    /// An index page, which no writer is known to produce; skip it.
    IndexPage,
    /// A dictionary page.
    DictionaryPage(DictionaryPageFields),
    /// A Data Page v2.
    DataPageV2(DataPageV2Fields<'a>),
    /// A page type this crate does not know, by its code; skip it.
    Unknown(i32),
}

impl PageKind<'_> {
    /// The Thrift code of the page type.
    #[inline]
    pub fn code(&self) -> i32 {
        match self {
            Self::DataPage(_) => PageType::DATA_PAGE.into(),
            Self::IndexPage => PageType::INDEX_PAGE.into(),
            Self::DictionaryPage(_) => PageType::DICTIONARY_PAGE.into(),
            Self::DataPageV2(_) => PageType::DATA_PAGE_V2.into(),
            Self::Unknown(code) => *code,
        }
    }

    /// The number of values (levels) of a data page, or of entries of a
    /// dictionary page; `None` for an index page and an unknown page type.
    #[inline]
    pub fn num_values(&self) -> Option<u32> {
        match self {
            Self::DataPage(h) => Some(h.num_values),
            Self::DictionaryPage(h) => Some(h.num_values),
            Self::DataPageV2(h) => Some(h.num_values),
            Self::IndexPage | Self::Unknown(_) => None,
        }
    }

    /// The page type, `None` for [`PageKind::Unknown`].
    #[inline]
    pub fn page_type(&self) -> Option<PageType> {
        Some(match self {
            Self::DataPage(_) => PageType::DATA_PAGE,
            Self::IndexPage => PageType::INDEX_PAGE,
            Self::DictionaryPage(_) => PageType::DICTIONARY_PAGE,
            Self::DataPageV2(_) => PageType::DATA_PAGE_V2,
            Self::Unknown(_) => return None,
        })
    }
}

/// The Thrift `DataPageHeader` of a Data Page v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataPageV1Fields<'a> {
    /// The number of values, nulls included: the number of levels.
    pub num_values: u32,
    /// The encoding of the values.
    pub encoding: EncodingCode,
    /// The encoding of the definition levels.
    pub def_level_encoding: EncodingCode,
    /// The encoding of the repetition levels.
    pub rep_level_encoding: EncodingCode,
    /// The statistics, `None` when absent or not decoded.
    pub statistics: Option<PageStatistics<'a>>,
}

/// The Thrift `DictionaryPageHeader` of a dictionary page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictionaryPageFields {
    /// The number of values in the dictionary.
    pub num_values: u32,
    /// The encoding of the values.
    pub encoding: EncodingCode,
    /// Whether the values are sorted in ascending order; `false` when the
    /// field is absent.
    pub is_sorted: bool,
}

/// The Thrift `DataPageHeaderV2` of a Data Page v2. The levels come first
/// in the body, uncompressed: repetition levels, then definition levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataPageV2Fields<'a> {
    /// The number of values, nulls included: the number of levels. At least
    /// `num_nulls` (when known) and `num_rows`.
    pub num_values: u32,
    /// The number of nulls, `None` when the header stores a negative
    /// number. parquet-java (1.15 and later) writes -1 in every Data Page v2
    /// header of a column whose statistics are disabled. The count is a
    /// hint: the definition levels say which values are null.
    pub num_nulls: Option<u32>,
    /// The number of rows; pages of this kind start at a row boundary.
    pub num_rows: u32,
    /// The encoding of the values.
    pub encoding: EncodingCode,
    /// The length of the definition levels. With `rep_levels_byte_len`, at
    /// most both sizes of the page.
    pub def_levels_byte_len: u32,
    /// The length of the repetition levels.
    pub rep_levels_byte_len: u32,
    /// Whether the values (the bytes after the levels) are compressed;
    /// `true` when the field is absent.
    pub is_compressed: bool,
    /// The statistics, `None` when absent or not decoded.
    pub statistics: Option<PageStatistics<'a>>,
}

/// Reads the page header at the front of `buf` and returns it with its
/// length in bytes; the page body follows.
///
/// Binary statistics borrow from `buf`.
///
/// # Errors
///
/// [`ParquetError::EOF`] when the slice ends before the header does, which
/// includes a binary field or a collection that claims more bytes than the
/// slice has left: a caller that holds only a prefix of the page can come
/// back with more bytes. Every other error is [`ParquetError::General`], and
/// more bytes cannot change it: such an error depends only on the bytes read
/// before it.
///
/// # Reading from a prefix
///
/// A caller that does not hold the column chunk can read from a prefix of
/// it and fetch more bytes on `EOF`. `EOF` does not say how many more the
/// header needs, and a header can claim to be as long as it likes (a
/// statistics value or an unknown list of a gigabyte). Such a caller:
/// - grows the prefix geometrically (doubles it), so that a header of `n`
///   bytes takes `O(log n)` attempts and `O(n)` bytes parsed in all;
/// - never fetches past the end of the column chunk, and treats `EOF` with
///   everything up to that end in the slice as a corrupt header.
///
/// A claim alone allocates nothing here: binaries borrow from `buf`, and
/// unknown lists, sets and maps are skipped in place.
///
/// # What is validated
///
/// What the header alone shows to be wrong is an error: a missing required
/// field, a field that occurs twice, a negative size or count (except
/// `num_nulls`, which reads as unknown), a data page,
/// dictionary page or Data Page v2 without its page-specific struct or with
/// that of another page type (an index page or a page of an unknown type
/// may carry any), a Data Page v2 whose level
/// bytes do not fit in its compressed or uncompressed size, or that has more
/// nulls or rows than values.
///
/// Left to the caller, which knows the column chunk and its type:
/// - `compressed_size` against the bytes left in the chunk, and
///   `uncompressed_size` against a memory limit (both are claims).
/// - The encodings: whether they are known ([`EncodingCode::encoding`]),
///   and valid for the physical type and the page (levels in `RLE` or
///   `BIT_PACKED`, a dictionary in `PLAIN` or `PLAIN_DICTIONARY`).
/// - Counts against the chunk (`num_values`), the level bytes of a Data
///   Page v1 (they are in its body), the position of the dictionary page,
///   `is_compressed` against the codec, and the CRC of the body.
/// - Statistics, which are the raw Thrift fields: their values, their sort
///   order and whether to trust them. When they are skipped, duplicate
///   fields and field id overflows inside them are not checked
///   ([`PageHeaderOptions`]).
///
/// # Forward compatibility
///
/// Unknown fields are skipped, and so are known fields with an unexpected
/// wire type (a required one then fails as missing). A page type this crate
/// does not know reads as [`PageKind::Unknown`] and an index page as
/// [`PageKind::IndexPage`]: the caller skips `compressed_size` bytes, as the
/// specification asks. An encoding this crate does not know keeps its code
/// in [`EncodingCode`], so the header still reads and the caller decides
/// (a page it skips anyway needs no known encoding).
#[inline]
pub fn read_page_header<'a>(
    buf: &'a [u8],
    options: &PageHeaderOptions,
) -> Result<(PageHeader<'a>, usize)> {
    let mut r = Reader::new(buf);
    match decode_page_header(&mut r, options) {
        Ok(header) => Ok((header, buf.len() - r.remaining())),
        Err(e) => Err(page_header_error(e)),
    }
}

#[cold]
#[inline(never)]
fn page_header_error(e: ThriftError) -> ParquetError {
    let message = format!("Parquet page header: {e}");
    match e {
        // Both say that the header goes on past the end of the slice, which
        // may be a prefix: more bytes can make either read. The footer
        // reader, whose input is always whole, reports `TooManyElements` as
        // General instead (see `ThriftError::TooManyElements`).
        ThriftError::Eof | ThriftError::TooManyElements => ParquetError::EOF(message),
        _ => ParquetError::General(message),
    }
}

/// A count or size, which must not be negative.
#[inline]
fn non_negative(v: i32, what: &'static str) -> ThriftResult<u32> {
    u32::try_from(v).map_err(|_| ThriftError::Invalid(what))
}

#[inline]
fn size(v: i32, what: &'static str) -> ThriftResult<usize> {
    let v = non_negative(v, what)?;
    usize::try_from(v).map_err(|_| ThriftError::Invalid(what))
}

fn decode_page_header<'a>(
    r: &mut Reader<'a>,
    options: &PageHeaderOptions,
) -> ThriftResult<PageHeader<'a>> {
    const REQUIRED: [&str; 3] = [
        "PageHeader.type",
        "PageHeader.uncompressed_page_size",
        "PageHeader.compressed_page_size",
    ];
    let (mut page_type, mut uncompressed, mut compressed) = (0, 0, 0);
    let mut crc = None;
    let (mut v1, mut index, mut dictionary, mut v2) = (None, false, None, None);
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I32) => {
                page_type = r.i32()?;
                seen |= 1;
            }
            (2, FieldType::I32) => {
                uncompressed = r.i32()?;
                seen |= 2;
            }
            (3, FieldType::I32) => {
                compressed = r.i32()?;
                seen |= 4;
            }
            // An unsigned 32-bit value in a Thrift i32.
            (4, FieldType::I32) => crc = Some(r.i32()? as u32),
            (5, FieldType::Struct) => v1 = Some(read_data_page_v1(r, options)?),
            (6, FieldType::Struct) => {
                r.skip(f.ty)?;
                index = true;
            }
            (7, FieldType::Struct) => dictionary = Some(read_dictionary_page(r)?),
            (8, FieldType::Struct) => v2 = Some(read_data_page_v2(r, options)?),
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    let uncompressed_size = size(uncompressed, "negative uncompressed_page_size")?;
    let compressed_size = size(compressed, "negative compressed_page_size")?;

    // The page-specific struct of a page that is read is required and no
    // other may be set. The caller skips an index page and a page of a type
    // it does not know whatever structs they carry, so for them any is
    // accepted: the struct of an index page has no fields, and a future
    // page type may carry the struct of a known type as well as its own.
    let present = usize::from(v1.is_some())
        + usize::from(index)
        + usize::from(dictionary.is_some())
        + usize::from(v2.is_some());
    let (kind, own) = match page_type {
        0 => match v1 {
            Some(h) => (PageKind::DataPage(h), 1),
            None => return Err(ThriftError::MissingField("PageHeader.data_page_header")),
        },
        1 => (PageKind::IndexPage, present),
        2 => match dictionary {
            Some(h) => (PageKind::DictionaryPage(h), 1),
            None => {
                return Err(ThriftError::MissingField(
                    "PageHeader.dictionary_page_header",
                ));
            }
        },
        3 => match v2 {
            Some(h) => {
                let levels = u64::from(h.def_levels_byte_len) + u64::from(h.rep_levels_byte_len);
                if levels > uncompressed_size as u64 || levels > compressed_size as u64 {
                    return Err(ThriftError::Invalid(
                        "Data Page v2 levels are longer than the page",
                    ));
                }
                (PageKind::DataPageV2(h), 1)
            }
            None => return Err(ThriftError::MissingField("PageHeader.data_page_header_v2")),
        },
        code => (PageKind::Unknown(code), present),
    };
    if present != own {
        return Err(ThriftError::Invalid(
            "a page header holds the header of another page type",
        ));
    }

    Ok(PageHeader {
        uncompressed_size,
        compressed_size,
        crc,
        kind,
    })
}

fn read_data_page_v1<'a>(
    r: &mut Reader<'a>,
    options: &PageHeaderOptions,
) -> ThriftResult<DataPageV1Fields<'a>> {
    const REQUIRED: [&str; 4] = [
        "DataPageHeader.num_values",
        "DataPageHeader.encoding",
        "DataPageHeader.definition_level_encoding",
        "DataPageHeader.repetition_level_encoding",
    ];
    let mut h = DataPageV1Fields {
        num_values: 0,
        encoding: EncodingCode(0),
        def_level_encoding: EncodingCode(0),
        rep_level_encoding: EncodingCode(0),
        statistics: None,
    };
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I32) => {
                h.num_values = non_negative(r.i32()?, "negative DataPageHeader.num_values")?;
                seen |= 1;
            }
            (2, FieldType::I32) => {
                h.encoding = EncodingCode(r.i32()?);
                seen |= 2;
            }
            (3, FieldType::I32) => {
                h.def_level_encoding = EncodingCode(r.i32()?);
                seen |= 4;
            }
            (4, FieldType::I32) => {
                h.rep_level_encoding = EncodingCode(r.i32()?);
                seen |= 8;
            }
            (5, FieldType::Struct) if options.statistics => {
                h.statistics = Some(read_statistics(r)?);
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(h)
}

fn read_dictionary_page(r: &mut Reader<'_>) -> ThriftResult<DictionaryPageFields> {
    const REQUIRED: [&str; 2] = [
        "DictionaryPageHeader.num_values",
        "DictionaryPageHeader.encoding",
    ];
    let mut h = DictionaryPageFields {
        num_values: 0,
        encoding: EncodingCode(0),
        is_sorted: false,
    };
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I32) => {
                h.num_values = non_negative(r.i32()?, "negative DictionaryPageHeader.num_values")?;
                seen |= 1;
            }
            (2, FieldType::I32) => {
                h.encoding = EncodingCode(r.i32()?);
                seen |= 2;
            }
            (3, FieldType::BooleanTrue | FieldType::BooleanFalse) => h.is_sorted = f.bool()?,
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    Ok(h)
}

fn read_data_page_v2<'a>(
    r: &mut Reader<'a>,
    options: &PageHeaderOptions,
) -> ThriftResult<DataPageV2Fields<'a>> {
    const REQUIRED: [&str; 6] = [
        "DataPageHeaderV2.num_values",
        "DataPageHeaderV2.num_nulls",
        "DataPageHeaderV2.num_rows",
        "DataPageHeaderV2.encoding",
        "DataPageHeaderV2.definition_levels_byte_length",
        "DataPageHeaderV2.repetition_levels_byte_length",
    ];
    let mut h = DataPageV2Fields {
        num_values: 0,
        num_nulls: None,
        num_rows: 0,
        encoding: EncodingCode(0),
        def_levels_byte_len: 0,
        rep_levels_byte_len: 0,
        is_compressed: true,
        statistics: None,
    };
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::I32) => {
                h.num_values = non_negative(r.i32()?, "negative DataPageHeaderV2.num_values")?;
                seen |= 1;
            }
            (2, FieldType::I32) => {
                h.num_nulls = u32::try_from(r.i32()?).ok();
                seen |= 2;
            }
            (3, FieldType::I32) => {
                h.num_rows = non_negative(r.i32()?, "negative DataPageHeaderV2.num_rows")?;
                seen |= 4;
            }
            (4, FieldType::I32) => {
                h.encoding = EncodingCode(r.i32()?);
                seen |= 8;
            }
            (5, FieldType::I32) => {
                h.def_levels_byte_len = non_negative(
                    r.i32()?,
                    "negative DataPageHeaderV2.definition_levels_byte_length",
                )?;
                seen |= 16;
            }
            (6, FieldType::I32) => {
                h.rep_levels_byte_len = non_negative(
                    r.i32()?,
                    "negative DataPageHeaderV2.repetition_levels_byte_length",
                )?;
                seen |= 32;
            }
            (7, FieldType::BooleanTrue | FieldType::BooleanFalse) => h.is_compressed = f.bool()?,
            (8, FieldType::Struct) if options.statistics => {
                h.statistics = Some(read_statistics(r)?);
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &REQUIRED)?;
    // Every row has at least one level, and a null is a level.
    if h.num_nulls.is_some_and(|n| n > h.num_values) {
        return Err(ThriftError::Invalid(
            "Data Page v2 has more nulls than values",
        ));
    }
    if h.num_rows > h.num_values {
        return Err(ThriftError::Invalid(
            "Data Page v2 has more rows than values",
        ));
    }
    Ok(h)
}

fn read_statistics<'a>(r: &mut Reader<'a>) -> ThriftResult<PageStatistics<'a>> {
    let mut s = PageStatistics::default();
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (1, FieldType::Binary) => s.max = Some(r.binary()?),
            (2, FieldType::Binary) => s.min = Some(r.binary()?),
            (3, FieldType::I64) => s.null_count = Some(r.i64()?),
            (4, FieldType::I64) => s.distinct_count = Some(r.i64()?),
            (5, FieldType::Binary) => s.max_value = Some(r.binary()?),
            (6, FieldType::Binary) => s.min_value = Some(r.binary()?),
            (7, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                s.is_max_value_exact = Some(f.bool()?);
            }
            (8, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                s.is_min_value_exact = Some(f.bool()?);
            }
            (9, FieldType::I64) => s.nan_count = Some(r.i64()?),
            _ => r.skip(f.ty)?,
        }
    }
    Ok(s)
}
