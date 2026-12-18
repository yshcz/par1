//! Thrift Compact Protocol encoding and decoding of Parquet page headers.
//!
//! Every page inside a Parquet column chunk begins with an inline `PageHeader`
//! struct describing the page kind ([`PageKind`]: Data Page v1, Data Page v2,
//! dictionary page, or skipped index/unknown pages), uncompressed and
//! compressed payload sizes, optional CRC-32, encodings ([`EncodingCode`]),
//! and optional per-page [`PageStatistics`].
//!
//! Encode headers into a `Vec<u8>` with [`encode_data_page_v1_header`],
//! [`encode_data_page_v2_header`], or [`encode_dictionary_page_header`].
//! Decode from a borrowed byte prefix with [`decode_page_header`], which
//! allocates nothing, borrows [`PageStatistics`] slices directly from the
//! input buffer, and skips page statistics by default (configurable via
//! [`PageHeaderOptions`]). Truncated inputs return
//! [`ParquetErrorKind::EOF`](crate::errors::ParquetErrorKind::EOF) so callers
//! streaming from a prefix know to fetch more bytes.
//!
//! # Example
//!
//! ```
//! use par1_format::page_header::{
//!     DataPageV1Header, PageHeaderOptions, PageKind, decode_page_header,
//!     encode_data_page_v1_header,
//! };
//! use par1_format::types::Encoding;
//!
//! let header = DataPageV1Header {
//!     uncompressed_size: 400,
//!     compressed_size: 256,
//!     crc: None,
//!     num_values: 100,
//!     encoding: Encoding::PLAIN,
//!     def_level_encoding: Encoding::RLE,
//!     rep_level_encoding: Encoding::RLE,
//!     statistics: None,
//! };
//! let mut buf = Vec::new();
//! let written = encode_data_page_v1_header(&mut buf, &header)?;
//!
//! let (decoded, consumed) = decode_page_header(&buf, &PageHeaderOptions::new())?;
//! assert_eq!(written, consumed);
//! assert_eq!(decoded.uncompressed_size, 400);
//! assert_eq!(decoded.compressed_size, 256);
//! assert!(matches!(
//!     decoded.kind,
//!     PageKind::DataPage(f) if f.num_values == 100 && f.encoding == Encoding::PLAIN
//! ));
//! # Ok::<(), par1_format::errors::ParquetError>(())
//! ```

mod decode;
mod encode;

pub use decode::{
    DataPageV1Fields, DataPageV2Fields, DictionaryPageFields, EncodingCode, PageHeader,
    PageHeaderOptions, PageKind, decode_page_header,
};
pub use encode::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, encode_data_page_v1_header,
    encode_data_page_v2_header, encode_dictionary_page_header,
};

use crate::statistics::Statistics;
use crate::thrift::{MAX_VARINT_LEN, StructEncoder};

/// The thrift `Statistics` struct of a data page header. Each field is
/// written only when it is `Some`, and reads as `Some` only when present.
///
/// The fields are the raw Thrift values: [`decode_page_header`] does not
/// interpret them (counts may be negative, values of any length).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageStatistics<'a> {
    max: Option<&'a [u8]>,
    min: Option<&'a [u8]>,
    null_count: Option<i64>,
    distinct_count: Option<i64>,
    max_value: Option<&'a [u8]>,
    min_value: Option<&'a [u8]>,
    is_max_value_exact: Option<bool>,
    is_min_value_exact: Option<bool>,
    nan_count: Option<i64>,
}

impl<'a> PageStatistics<'a> {
    /// Empty page statistics with all fields unset.
    #[inline]
    pub const fn new() -> Self {
        Self {
            max: None,
            min: None,
            null_count: None,
            distinct_count: None,
            max_value: None,
            min_value: None,
            is_max_value_exact: None,
            is_min_value_exact: None,
            nan_count: None,
        }
    }

    /// Deprecated `max`, field 1.
    #[inline]
    pub const fn max(&self) -> Option<&'a [u8]> {
        self.max
    }

    /// Deprecated `min`, field 2.
    #[inline]
    pub const fn min(&self) -> Option<&'a [u8]> {
        self.min
    }

    /// `null_count`, field 3.
    #[inline]
    pub const fn null_count(&self) -> Option<i64> {
        self.null_count
    }

    /// `distinct_count`, field 4.
    #[inline]
    pub const fn distinct_count(&self) -> Option<i64> {
        self.distinct_count
    }

    /// `max_value`, field 5.
    #[inline]
    pub const fn max_value(&self) -> Option<&'a [u8]> {
        self.max_value
    }

    /// `min_value`, field 6.
    #[inline]
    pub const fn min_value(&self) -> Option<&'a [u8]> {
        self.min_value
    }

    /// `is_max_value_exact`, field 7.
    #[inline]
    pub const fn is_max_value_exact(&self) -> Option<bool> {
        self.is_max_value_exact
    }

    /// `is_min_value_exact`, field 8.
    #[inline]
    pub const fn is_min_value_exact(&self) -> Option<bool> {
        self.is_min_value_exact
    }

    /// `nan_count`, field 9.
    #[inline]
    pub const fn nan_count(&self) -> Option<i64> {
        self.nan_count
    }

    /// Sets deprecated `max`, field 1.
    #[inline]
    pub fn set_max(&mut self, max: Option<&'a [u8]>) {
        self.max = max;
    }

    /// Sets deprecated `min`, field 2.
    #[inline]
    pub fn set_min(&mut self, min: Option<&'a [u8]>) {
        self.min = min;
    }

    /// Sets `null_count`, field 3.
    #[inline]
    pub fn set_null_count(&mut self, null_count: Option<i64>) {
        self.null_count = null_count;
    }

    /// Sets `distinct_count`, field 4.
    #[inline]
    pub fn set_distinct_count(&mut self, distinct_count: Option<i64>) {
        self.distinct_count = distinct_count;
    }

    /// Sets `max_value`, field 5.
    #[inline]
    pub fn set_max_value(&mut self, max_value: Option<&'a [u8]>) {
        self.max_value = max_value;
    }

    /// Sets `min_value`, field 6.
    #[inline]
    pub fn set_min_value(&mut self, min_value: Option<&'a [u8]>) {
        self.min_value = min_value;
    }

    /// Sets `is_max_value_exact`, field 7.
    #[inline]
    pub fn set_is_max_value_exact(&mut self, exact: Option<bool>) {
        self.is_max_value_exact = exact;
    }

    /// Sets `is_min_value_exact`, field 8.
    #[inline]
    pub fn set_is_min_value_exact(&mut self, exact: Option<bool>) {
        self.is_min_value_exact = exact;
    }

    /// Sets `nan_count`, field 9.
    #[inline]
    pub fn set_nan_count(&mut self, nan_count: Option<i64>) {
        self.nan_count = nan_count;
    }

    /// Returns a copy with deprecated `max` set.
    #[inline]
    pub const fn with_max(mut self, max: Option<&'a [u8]>) -> Self {
        self.max = max;
        self
    }

    /// Returns a copy with deprecated `min` set.
    #[inline]
    pub const fn with_min(mut self, min: Option<&'a [u8]>) -> Self {
        self.min = min;
        self
    }

    /// Returns a copy with `null_count` set.
    #[inline]
    pub const fn with_null_count(mut self, null_count: Option<i64>) -> Self {
        self.null_count = null_count;
        self
    }

    /// Returns a copy with `distinct_count` set.
    #[inline]
    pub const fn with_distinct_count(mut self, distinct_count: Option<i64>) -> Self {
        self.distinct_count = distinct_count;
        self
    }

    /// Returns a copy with `max_value` set.
    #[inline]
    pub const fn with_max_value(mut self, max_value: Option<&'a [u8]>) -> Self {
        self.max_value = max_value;
        self
    }

    /// Returns a copy with `min_value` set.
    #[inline]
    pub const fn with_min_value(mut self, min_value: Option<&'a [u8]>) -> Self {
        self.min_value = min_value;
        self
    }

    /// Returns a copy with `is_max_value_exact` set.
    #[inline]
    pub const fn with_is_max_value_exact(mut self, exact: Option<bool>) -> Self {
        self.is_max_value_exact = exact;
        self
    }

    /// Returns a copy with `is_min_value_exact` set.
    #[inline]
    pub const fn with_is_min_value_exact(mut self, exact: Option<bool>) -> Self {
        self.is_min_value_exact = exact;
        self
    }

    /// Returns a copy with `nan_count` set.
    #[inline]
    pub const fn with_nan_count(mut self, nan_count: Option<i64>) -> Self {
        self.nan_count = nan_count;
        self
    }

    /// Converts [`Statistics`] into page header statistics fields.
    pub fn from_statistics(stats: &'a Statistics) -> Self {
        let min = stats.min_bytes();
        let max = stats.max_bytes();
        let encoding = stats.min_max_encoding();

        Self {
            max: max.filter(|_| encoding.writes_deprecated()),
            min: min.filter(|_| encoding.writes_deprecated()),
            null_count: stats.null_count().and_then(|v| i64::try_from(v).ok()),
            distinct_count: stats.distinct_count().and_then(|v| i64::try_from(v).ok()),
            max_value: max.filter(|_| encoding.writes_current()),
            min_value: min.filter(|_| encoding.writes_current()),
            is_max_value_exact: stats.max_is_exact_field(),
            is_min_value_exact: stats.min_is_exact_field(),
            nan_count: stats.nan_count().and_then(|v| i64::try_from(v).ok()),
        }
    }

    /// An upper bound on the encoded length of this struct.
    pub fn max_len(&self) -> usize {
        let binary = |b: Option<&[u8]>| b.map_or(0, |b| 1 + MAX_VARINT_LEN + b.len());
        let int = |v: Option<i64>| if v.is_some() { 1 + MAX_VARINT_LEN } else { 0 };
        let flag = |v: Option<bool>| usize::from(v.is_some());

        binary(self.max)
            + binary(self.min)
            + int(self.null_count)
            + int(self.distinct_count)
            + binary(self.max_value)
            + binary(self.min_value)
            + flag(self.is_max_value_exact)
            + flag(self.is_min_value_exact)
            + int(self.nan_count)
            + 1
    }

    pub(crate) fn encode(&self, w: &mut StructEncoder<'_>) {
        w.opt_binary(1, self.max);
        w.opt_binary(2, self.min);
        w.opt_i64(3, self.null_count);
        w.opt_i64(4, self.distinct_count);
        w.opt_binary(5, self.max_value);
        w.opt_binary(6, self.min_value);
        w.opt_bool(7, self.is_max_value_exact);
        w.opt_bool(8, self.is_min_value_exact);
        w.opt_i64(9, self.nan_count);
        w.end();
    }
}
