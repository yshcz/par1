//! Thrift compact-protocol serialization and decoding of Parquet page headers.

mod decode;
mod encode;

pub use decode::{
    DataPageV1Fields, DataPageV2Fields, DictionaryPageFields, EncodingCode, PageHeader,
    PageHeaderOptions, PageKind, decode_page_header,
};
#[cfg(test)]
pub(crate) use encode::tests;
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
    /// Deprecated `max`, field 1.
    pub max: Option<&'a [u8]>,
    /// Deprecated `min`, field 2.
    pub min: Option<&'a [u8]>,
    /// `null_count`, field 3.
    pub null_count: Option<i64>,
    /// `distinct_count`, field 4.
    pub distinct_count: Option<i64>,
    /// `max_value`, field 5.
    pub max_value: Option<&'a [u8]>,
    /// `min_value`, field 6.
    pub min_value: Option<&'a [u8]>,
    /// `is_max_value_exact`, field 7.
    pub is_max_value_exact: Option<bool>,
    /// `is_min_value_exact`, field 8.
    pub is_min_value_exact: Option<bool>,
    /// `nan_count`, field 9.
    pub nan_count: Option<i64>,
}

impl<'a> PageStatistics<'a> {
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
