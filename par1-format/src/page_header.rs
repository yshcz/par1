//! Thrift compact-protocol serialization of Parquet page headers, and
//! [`read_page_header`] to decode them.

mod read;

pub use read::{
    DataPageV1Fields, DataPageV2Fields, DictionaryPageFields, EncodingCode, PageHeader,
    PageHeaderOptions, PageKind, read_page_header,
};

use crate::errors::{ParquetError, Result};
use crate::statistics::Statistics;
use crate::thrift::{MAX_I32_LEN, MAX_VARINT_LEN, StructWriter};
use crate::types::{Encoding, PageType};

/// The thrift `Statistics` struct of a data page header. Each field is
/// written only when it is `Some`, and reads as `Some` only when present.
///
/// The fields are the raw Thrift values: [`read_page_header`] does not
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
            is_max_value_exact: Some(stats.max_is_exact()),
            is_min_value_exact: Some(stats.min_is_exact()),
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

    pub(crate) fn write(&self, w: &mut StructWriter<'_>) {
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

/// Header of a Data Page v1. Sizes exclude the header itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataPageV1Header<'a> {
    pub uncompressed_size: usize,
    pub compressed_size: usize,
    pub crc: Option<u32>,
    pub num_values: u32,
    pub encoding: Encoding,
    pub def_level_encoding: Encoding,
    pub rep_level_encoding: Encoding,
    pub statistics: Option<PageStatistics<'a>>,
}

impl DataPageV1Header<'_> {
    /// An upper bound on the encoded length of this header.
    pub fn max_len(&self) -> usize {
        // num_values, three encodings, statistics field header, stop.
        PAGE_HEADER_MAX_LEN + 4 * I32_FIELD_MAX_LEN + stats_max_len(self.statistics.as_ref()) + 1
    }

    /// An upper bound on the encoded length of any header without
    /// statistics (`None`) or with statistics whose binary fields are at most
    /// `Some(value_len)` bytes long.
    pub fn max_len_for(value_len: Option<usize>) -> usize {
        let binary = |len: usize| 1 + MAX_VARINT_LEN + len;
        let stats = value_len.map_or(0, |len| {
            1 + 4 * binary(len) + 3 * (1 + MAX_VARINT_LEN) + 2 + 1
        });
        PAGE_HEADER_MAX_LEN + 4 * I32_FIELD_MAX_LEN + stats + 1
    }
}

/// Header of a dictionary page. Sizes exclude the header itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictionaryPageHeader {
    pub uncompressed_size: usize,
    pub compressed_size: usize,
    pub crc: Option<u32>,
    pub num_values: u32,
    pub encoding: Encoding,
    /// Always written.
    pub is_sorted: bool,
}

impl DictionaryPageHeader {
    /// An upper bound on the encoded length of this header.
    pub const MAX_LEN: usize = PAGE_HEADER_MAX_LEN + 2 * I32_FIELD_MAX_LEN + 1 + 1;
}

/// Header of a Data Page v2. Sizes exclude the header itself and include
/// the level bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataPageV2Header<'a> {
    pub uncompressed_size: usize,
    pub compressed_size: usize,
    pub crc: Option<u32>,
    pub num_values: u32,
    pub num_nulls: u32,
    pub num_rows: u32,
    pub encoding: Encoding,
    pub def_levels_byte_len: u32,
    pub rep_levels_byte_len: u32,
    /// Always written.
    pub is_compressed: bool,
    pub statistics: Option<PageStatistics<'a>>,
}

impl DataPageV2Header<'_> {
    /// An upper bound on the encoded length of this header.
    pub fn max_len(&self) -> usize {
        PAGE_HEADER_MAX_LEN
            + 6 * I32_FIELD_MAX_LEN
            + 1
            + stats_max_len(self.statistics.as_ref())
            + 1
    }

    /// An upper bound on the encoded length of any header without
    /// statistics (`None`) or with statistics whose binary fields are at most
    /// `Some(value_len)` bytes long.
    pub fn max_len_for(value_len: Option<usize>) -> usize {
        // The extra counts and level lengths, and `is_compressed`.
        DataPageV1Header::max_len_for(value_len) + 3 * I32_FIELD_MAX_LEN + 1
    }
}

/// Appends the thrift `PageHeader` of a Data Page v1 to `out` and returns
/// its length.
pub fn write_data_page_v1_header(out: &mut Vec<u8>, h: &DataPageV1Header<'_>) -> Result<usize> {
    let fixed = Fixed::new(PageType::DATA_PAGE, h.uncompressed_size, h.compressed_size)?;
    let num_values = to_i32("num_values", h.num_values)?;
    out.reserve(h.max_len());
    let start = out.len();
    let mut w = StructWriter::new(out);
    fixed.write(&mut w, h.crc);
    let mut inner = w.begin_struct(5);
    inner.i32(1, num_values);
    inner.i32(2, h.encoding.into());
    inner.i32(3, h.def_level_encoding.into());
    inner.i32(4, h.rep_level_encoding.into());

    if let Some(stats) = &h.statistics {
        stats.write(&mut inner.begin_struct(5));
    }

    inner.end();
    w.end();

    Ok(out.len() - start)
}

/// Appends the thrift `PageHeader` of a dictionary page to `out` and returns
/// its length.
pub fn write_dictionary_page_header(out: &mut Vec<u8>, h: &DictionaryPageHeader) -> Result<usize> {
    let fixed = Fixed::new(
        PageType::DICTIONARY_PAGE,
        h.uncompressed_size,
        h.compressed_size,
    )?;
    let num_values = to_i32("num_values", h.num_values)?;
    out.reserve(DictionaryPageHeader::MAX_LEN);
    let start = out.len();
    let mut w = StructWriter::new(out);
    fixed.write(&mut w, h.crc);
    let mut inner = w.begin_struct(7);
    inner.i32(1, num_values);
    inner.i32(2, h.encoding.into());
    inner.bool(3, h.is_sorted);
    inner.end();
    w.end();

    Ok(out.len() - start)
}

/// Appends the thrift `PageHeader` of a Data Page v2 to `out` and returns
/// its length.
pub fn write_data_page_v2_header(out: &mut Vec<u8>, h: &DataPageV2Header<'_>) -> Result<usize> {
    let fixed = Fixed::new(
        PageType::DATA_PAGE_V2,
        h.uncompressed_size,
        h.compressed_size,
    )?;
    let num_values = to_i32("num_values", h.num_values)?;
    let num_nulls = to_i32("num_nulls", h.num_nulls)?;
    let num_rows = to_i32("num_rows", h.num_rows)?;
    let def_len = to_i32("definition levels byte length", h.def_levels_byte_len)?;
    let rep_len = to_i32("repetition levels byte length", h.rep_levels_byte_len)?;
    out.reserve(h.max_len());
    let start = out.len();
    let mut w = StructWriter::new(out);
    fixed.write(&mut w, h.crc);
    let mut inner = w.begin_struct(8);
    inner.i32(1, num_values);
    inner.i32(2, num_nulls);
    inner.i32(3, num_rows);
    inner.i32(4, h.encoding.into());
    inner.i32(5, def_len);
    inner.i32(6, rep_len);
    inner.bool(7, h.is_compressed);

    if let Some(stats) = &h.statistics {
        stats.write(&mut inner.begin_struct(8));
    }

    inner.end();
    w.end();

    Ok(out.len() - start)
}

/// Field header plus a zigzag varint of an `i32`. Every page header field
/// id is at most 9 above the previous one, so headers take one byte.
const I32_FIELD_MAX_LEN: usize = 1 + MAX_I32_LEN;
/// Type, both sizes, CRC, the page-specific struct's field header and the
/// stop byte of `PageHeader`.
const PAGE_HEADER_MAX_LEN: usize = 4 * I32_FIELD_MAX_LEN + 1 + 1;

fn stats_max_len(stats: Option<&PageStatistics<'_>>) -> usize {
    stats.map_or(0, |s| 1 + s.max_len())
}

fn to_i32(what: &str, v: impl TryInto<i32> + Copy + std::fmt::Display) -> Result<i32> {
    v.try_into()
        .map_err(|_| ParquetError::General(format!("Page {what} overflow: {v}")))
}

/// The fields every page header starts with.
struct Fixed {
    page_type: i32,
    uncompressed: i32,
    compressed: i32,
}

impl Fixed {
    fn new(page_type: PageType, uncompressed: usize, compressed: usize) -> Result<Self> {
        Ok(Self {
            page_type: page_type.into(),
            uncompressed: to_i32("uncompressed size", uncompressed)?,
            compressed: to_i32("compressed size", compressed)?,
        })
    }

    fn write(&self, w: &mut StructWriter<'_>, crc: Option<u32>) {
        w.i32(1, self.page_type);
        w.i32(2, self.uncompressed);
        w.i32(3, self.compressed);

        // The CRC is an unsigned 32-bit value stored in a thrift i32.
        if let Some(crc) = crc {
            w.i32(4, crc as i32);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use bytes::Bytes;
    use parquet::basic as pq;
    use parquet::column::page::{CompressedPage, Page, PageWriter};
    use parquet::data_type::ByteArray;
    use parquet::file::statistics::{Statistics as PqStatistics, ValueStatistics};
    use parquet::file::writer::{SerializedPageWriter, TrackedWrite};

    use crate::statistics::{MinMaxEncoding, StatValue};

    pub(super) fn pq_encoding(e: Encoding) -> pq::Encoding {
        *pq::Encoding::VARIANTS
            .iter()
            .find(|o| **o as i32 == i32::from(e))
            .unwrap()
    }

    /// The native statistics of the same fields as `stats`.
    fn native_statistics(stats: &PqStatistics) -> Statistics {
        let encoding = match (
            stats.is_min_max_deprecated(),
            stats.is_min_max_backwards_compatible(),
        ) {
            (true, _) => MinMaxEncoding::DeprecatedOnly,
            (false, true) => MinMaxEncoding::CurrentAndDeprecated,
            (false, false) => MinMaxEncoding::Current,
        };
        Statistics::new(
            stats.min_bytes_opt().map(StatValue::new),
            stats.max_bytes_opt().map(StatValue::new),
        )
        .with_distinct_count(stats.distinct_count_opt())
        .with_null_count(stats.null_count_opt())
        .with_min_max_encoding(encoding)
        .with_min_is_exact(stats.min_is_exact())
        .with_max_is_exact(stats.max_is_exact())
        .with_nan_count(stats.nan_count_opt())
    }

    /// Keeps the first bytes written to it, so pages with huge bodies can be
    /// written without copying the body.
    struct Prefix {
        keep: usize,
        bytes: Vec<u8>,
    }

    impl std::io::Write for Prefix {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let take = buf.len().min(self.keep - self.bytes.len());
            self.bytes.extend_from_slice(&buf[..take]);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// The header bytes `SerializedPageWriter` writes for `page`.
    pub(crate) fn reference_header(
        page: Page,
        uncompressed_size: usize,
    ) -> parquet::errors::Result<Vec<u8>> {
        let body = page.buffer().len();
        let mut sink = TrackedWrite::new(Prefix {
            keep: 4096,
            bytes: Vec::new(),
        });

        let spec = SerializedPageWriter::new(&mut sink)
            .write_page(CompressedPage::new(page, uncompressed_size))?;
        let header_len = spec.bytes_written as usize - body;
        assert_eq!(spec.compressed_size, body + header_len);
        assert_eq!(spec.uncompressed_size, uncompressed_size + header_len);
        let mut bytes = sink.into_inner()?.bytes;
        bytes.truncate(header_len);

        Ok(bytes)
    }

    #[expect(deprecated, reason = "BIT_PACKED is still a valid header value")]
    pub(super) const ENCODINGS: [Encoding; 9] = [
        Encoding::PLAIN,
        Encoding::PLAIN_DICTIONARY,
        Encoding::RLE,
        Encoding::BIT_PACKED,
        Encoding::DELTA_BINARY_PACKED,
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
        Encoding::RLE_DICTIONARY,
        Encoding::BYTE_STREAM_SPLIT,
    ];

    /// Sizes around every varint length boundary of a zigzag i32, plus the
    /// largest allowed size.
    pub(super) const SIZES: [usize; 12] = [
        0,
        1,
        63,
        64,
        8191,
        8192,
        (1 << 20) - 1,
        1 << 20,
        (1 << 27) - 1,
        1 << 27,
        1 << 30,
        i32::MAX as usize,
    ];

    pub(super) const COUNTS: [u32; 8] = [0, 1, 63, 64, 8192, 1 << 20, 1 << 27, i32::MAX as u32];

    /// A zeroed body of `len` bytes; large ones are never touched, so the
    /// allocator can leave them unmapped.
    pub(super) fn body(len: usize) -> Bytes {
        Bytes::from(vec![0u8; len])
    }

    pub(super) fn statistics() -> Vec<PqStatistics> {
        let long = ByteArray::from(vec![b'x'; 300]);
        let mut v = vec![
            PqStatistics::int32(Some(1), Some(2), None, Some(0), false),
            PqStatistics::int32(Some(-5), Some(i32::MAX), Some(7), Some(3), false),
            PqStatistics::int32(Some(1), Some(2), None, None, false),
            PqStatistics::int32(None, None, None, Some(10), false),
            PqStatistics::int32(Some(1), Some(2), Some(3), Some(4), true),
            PqStatistics::int64(Some(i64::MIN), Some(i64::MAX), None, Some(u64::MAX), false),
            PqStatistics::int64(Some(0), Some(0), Some(1 << 40), Some(1 << 62), false),
            PqStatistics::byte_array(Some(long.clone()), Some(long), None, Some(1), false),
            PqStatistics::byte_array(
                Some(ByteArray::from("")),
                Some(ByteArray::from("zz")),
                None,
                Some(0),
                false,
            ),
            PqStatistics::boolean(Some(false), Some(true), None, Some(0), false),
            PqStatistics::Double(
                ValueStatistics::new(Some(-0.0), Some(1.5), None, Some(2), false)
                    .with_nan_count(Some(3)),
            ),
            PqStatistics::Float(
                ValueStatistics::new(None, None, None, Some(2), false).with_nan_count(Some(5)),
            ),
        ];
        let more: Vec<_> = v
            .iter()
            .flat_map(|s| {
                let s = match s {
                    PqStatistics::Int32(s) => s.clone(),
                    _ => return vec![],
                };

                vec![
                    PqStatistics::Int32(s.clone().with_backwards_compatible_min_max(true)),
                    PqStatistics::Int32(s.clone().with_min_is_exact(false)),
                    PqStatistics::Int32(s.with_max_is_exact(false).with_min_is_exact(false)),
                ]
            })
            .collect();

        v.extend(more);
        v
    }

    /// The length of the longest binary field of `s`.
    fn max_value_len(s: PageStatistics<'_>) -> usize {
        [s.max, s.min, s.max_value, s.min_value]
            .iter()
            .map(|v| v.map_or(0, <[u8]>::len))
            .max()
            .unwrap_or(0)
    }

    fn check_v1(
        size: usize,
        num_values: u32,
        encodings: [Encoding; 3],
        stats: Option<&PqStatistics>,
    ) {
        let compressed = size.min(1 << 27);
        let reference = reference_header(
            Page::DataPage {
                buf: body(compressed),
                num_values,
                encoding: pq_encoding(encodings[0]),
                def_level_encoding: pq_encoding(encodings[1]),
                rep_level_encoding: pq_encoding(encodings[2]),
                statistics: stats.cloned(),
            },
            size,
        )
        .unwrap();
        let native = stats.map(native_statistics);
        let header = DataPageV1Header {
            uncompressed_size: size,
            compressed_size: compressed,
            crc: None,
            num_values,
            encoding: encodings[0],
            def_level_encoding: encodings[1],
            rep_level_encoding: encodings[2],
            statistics: native.as_ref().map(PageStatistics::from_statistics),
        };
        let mut out = vec![0xAB];
        let len = write_data_page_v1_header(&mut out, &header).unwrap();
        assert_eq!(&out[1..], reference, "{header:?}");
        assert_eq!(len, reference.len());
        assert!(len <= header.max_len());
        let value_len = header.statistics.map(max_value_len);
        assert!(header.max_len() <= DataPageV1Header::max_len_for(value_len));
    }

    fn check_v2(size: usize, counts: [u32; 5], is_compressed: bool, stats: Option<&PqStatistics>) {
        let compressed = size.min(1 << 27);
        let [num_values, num_nulls, num_rows, def_len, rep_len] = counts;
        let native = stats.map(native_statistics);

        for encoding in ENCODINGS {
            let reference = reference_header(
                Page::DataPageV2 {
                    buf: body(compressed),
                    num_values,
                    encoding: pq_encoding(encoding),
                    num_nulls,
                    num_rows,
                    def_levels_byte_len: def_len,
                    rep_levels_byte_len: rep_len,
                    is_compressed,
                    statistics: stats.cloned(),
                },
                size,
            )
            .unwrap();
            let header = DataPageV2Header {
                uncompressed_size: size,
                compressed_size: compressed,
                crc: None,
                num_values,
                num_nulls,
                num_rows,
                encoding,
                def_levels_byte_len: def_len,
                rep_levels_byte_len: rep_len,
                is_compressed,
                statistics: native.as_ref().map(PageStatistics::from_statistics),
            };
            let mut out = Vec::new();
            let len = write_data_page_v2_header(&mut out, &header).unwrap();
            assert_eq!(out, reference, "{header:?}");
            assert_eq!(len, out.len());
            assert!(len <= header.max_len());
            let value_len = header.statistics.map(max_value_len);
            assert!(header.max_len() <= DataPageV2Header::max_len_for(value_len));
        }
    }

    #[test]
    fn data_page_v1_matches_parquet() {
        for size in SIZES {
            for num_values in COUNTS {
                check_v1(
                    size,
                    num_values,
                    [Encoding::PLAIN, Encoding::RLE, Encoding::RLE],
                    None,
                );
            }
        }

        for a in ENCODINGS {
            for b in ENCODINGS {
                check_v1(100, 10, [a, b, ENCODINGS[(a as usize + 3) % 9]], None);
            }
        }

        for stats in statistics() {
            for size in [0, 64, 1 << 20] {
                check_v1(
                    size,
                    1000,
                    [Encoding::RLE_DICTIONARY, Encoding::RLE, Encoding::RLE],
                    Some(&stats),
                );
            }
        }
    }

    #[test]
    fn data_page_v2_matches_parquet() {
        for size in SIZES {
            for count in COUNTS {
                check_v2(
                    size,
                    [count, count / 2, count / 3, count / 5, 0],
                    false,
                    None,
                );
                check_v2(size, [1, 0, count, 0, count], true, None);
            }
        }

        for stats in statistics() {
            check_v2(5000, [100, 3, 100, 20, 0], true, Some(&stats));
            check_v2(70, [10, 0, 10, 0, 0], false, Some(&stats));
        }
    }

    #[test]
    fn dictionary_page_matches_parquet() {
        for size in SIZES {
            for num_values in COUNTS {
                for encoding in ENCODINGS {
                    for is_sorted in [false, true] {
                        let compressed = size.min(1 << 27);
                        let reference = reference_header(
                            Page::DictionaryPage {
                                buf: body(compressed),
                                num_values,
                                encoding: pq_encoding(encoding),
                                is_sorted,
                            },
                            size,
                        )
                        .unwrap();
                        let header = DictionaryPageHeader {
                            uncompressed_size: size,
                            compressed_size: compressed,
                            crc: None,
                            num_values,
                            encoding,
                            is_sorted,
                        };
                        let mut out = Vec::new();
                        let len = write_dictionary_page_header(&mut out, &header).unwrap();
                        assert_eq!(out, reference, "{header:?}");
                        assert_eq!(len, out.len());
                        assert!(len <= DictionaryPageHeader::MAX_LEN);
                    }
                }
            }
        }
    }

    #[test]
    fn size_overflow_errors_like_parquet() {
        let too_big = i32::MAX as usize + 1;
        let page = || Page::DictionaryPage {
            buf: body(4),
            num_values: 1,
            encoding: pq::Encoding::PLAIN,
            is_sorted: false,
        };

        let reference = reference_header(page(), too_big).unwrap_err().to_string();
        let mut out = Vec::new();
        let header = DictionaryPageHeader {
            uncompressed_size: too_big,
            compressed_size: 4,
            crc: None,
            num_values: 1,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        };

        let err = write_dictionary_page_header(&mut out, &header).unwrap_err();
        assert_eq!(err.to_string(), reference);
        let header = DictionaryPageHeader {
            uncompressed_size: 4,
            compressed_size: too_big,
            ..header
        };

        let err = write_dictionary_page_header(&mut out, &header).unwrap_err();
        assert!(err.to_string().contains("compressed size overflow"));
        assert!(out.is_empty());

        // `parquet` wraps counts above `i32::MAX` to negative numbers; this
        // writer rejects them.
        let header = DataPageV2Header {
            uncompressed_size: 1,
            compressed_size: 1,
            crc: None,
            num_values: 1,
            num_nulls: 0,
            num_rows: u32::MAX,
            encoding: Encoding::PLAIN,
            def_levels_byte_len: 0,
            rep_levels_byte_len: 0,
            is_compressed: false,
            statistics: None,
        };

        assert!(write_data_page_v2_header(&mut out, &header).is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn crc_is_field_4() {
        // `parquet` never writes a CRC, so check against hand-encoded bytes:
        // type 0, sizes 3 and 3, then field 4 as zigzag i32.
        for (crc, encoded) in [
            (0u32, vec![0x00]),
            (1, vec![0x02]),
            (0x7fff_ffff, vec![0xfe, 0xff, 0xff, 0xff, 0x0f]),
            (0x8000_0000, vec![0xff, 0xff, 0xff, 0xff, 0x0f]),
            (u32::MAX, vec![0x01]),
        ] {
            let header = DataPageV1Header {
                uncompressed_size: 3,
                compressed_size: 3,
                crc: Some(crc),
                num_values: 1,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            };

            let mut out = Vec::new();
            write_data_page_v1_header(&mut out, &header).unwrap();
            let mut expected = vec![0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x15];
            expected.extend(&encoded);

            // Field 5 (struct) at delta 1, then the data page header.
            expected.extend([
                0x1c, 0x15, 0x02, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x00, 0x00,
            ]);
            assert_eq!(out, expected, "crc {crc:#x}");
            assert!(out.len() <= header.max_len());

            let mut without = Vec::new();
            let header = DataPageV1Header {
                crc: None,
                ..header
            };

            write_data_page_v1_header(&mut without, &header).unwrap();

            assert_eq!(
                without,
                reference_header(
                    Page::DataPage {
                        buf: body(3),
                        num_values: 1,
                        encoding: pq::Encoding::PLAIN,
                        def_level_encoding: pq::Encoding::RLE,
                        rep_level_encoding: pq::Encoding::RLE,
                        statistics: None,
                    },
                    3,
                )
                .unwrap()
            );
        }
    }

    /// The writer sizes the gap in front of a page body with these bounds,
    /// with and without a CRC.
    #[test]
    fn bounds_cover_the_longest_crc() {
        // Every field, with the longest varints.
        let count = Some(i64::MAX as u64);
        let stats = Statistics::new(
            Some(StatValue::new(&[0xff; 64])),
            Some(StatValue::new(&[0xff; 64])),
        )
        .with_distinct_count(count)
        .with_null_count(count)
        .with_min_max_encoding(MinMaxEncoding::CurrentAndDeprecated)
        .with_nan_count(count);
        let max = i32::MAX as usize;

        // 0x7fff_ffff zigzag-encodes to the longest varint.
        for crc in [None, Some(0x7fff_ffff)] {
            for statistics in [None, Some(PageStatistics::from_statistics(&stats))] {
                let value_len = statistics.map(|_| 64);
                let v1 = DataPageV1Header {
                    uncompressed_size: max,
                    compressed_size: max,
                    crc,
                    num_values: i32::MAX as u32,
                    encoding: Encoding::RLE_DICTIONARY,
                    def_level_encoding: Encoding::RLE,
                    rep_level_encoding: Encoding::RLE,
                    statistics,
                };
                let mut out = Vec::new();
                let len = write_data_page_v1_header(&mut out, &v1).unwrap();
                assert!(len <= DataPageV1Header::max_len_for(value_len), "{v1:?}");

                let v2 = DataPageV2Header {
                    uncompressed_size: max,
                    compressed_size: max,
                    crc,
                    num_values: i32::MAX as u32,
                    num_nulls: i32::MAX as u32,
                    num_rows: i32::MAX as u32,
                    encoding: Encoding::RLE_DICTIONARY,
                    def_levels_byte_len: i32::MAX as u32,
                    rep_levels_byte_len: i32::MAX as u32,
                    is_compressed: true,
                    statistics,
                };
                out.clear();
                let len = write_data_page_v2_header(&mut out, &v2).unwrap();
                assert!(len <= DataPageV2Header::max_len_for(value_len), "{v2:?}");
            }

            let dictionary = DictionaryPageHeader {
                uncompressed_size: max,
                compressed_size: max,
                crc,
                num_values: i32::MAX as u32,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            };
            let mut out = Vec::new();
            let len = write_dictionary_page_header(&mut out, &dictionary).unwrap();
            assert!(len <= DictionaryPageHeader::MAX_LEN, "{dictionary:?}");
        }
    }

    #[test]
    fn hand_made_statistics() {
        // Field combinations `from_statistics` never produces.
        let stats = PageStatistics {
            max: Some(b"b"),
            min: None,
            null_count: Some(-1),
            distinct_count: None,
            max_value: None,
            min_value: Some(b""),
            is_max_value_exact: None,
            is_min_value_exact: Some(false),
            nan_count: Some(i64::MIN),
        };

        let mut out = Vec::new();
        let mut w = StructWriter::new(&mut out);
        stats.write(&mut w);
        let mut expected = vec![0x18, 0x01, b'b', 0x26, 0x01, 0x38, 0x00, 0x22, 0x16];
        expected.extend([0xff; 9]);
        expected.extend([0x01, 0x00]);
        assert_eq!(out, expected);
        assert!(out.len() <= stats.max_len());
        assert_eq!(PageStatistics::default().max_len(), 1);
    }

    #[test]
    fn no_allocation_with_reserved_capacity() {
        let stats = Statistics::new(Some(1i64.into()), Some(2i64.into())).with_null_count(Some(0));
        let header = DataPageV1Header {
            uncompressed_size: 1 << 20,
            compressed_size: 1 << 20,
            crc: None,
            num_values: 20_000,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: Some(PageStatistics::from_statistics(&stats)),
        };

        let mut out = Vec::with_capacity(header.max_len());
        let ptr = out.as_ptr();
        write_data_page_v1_header(&mut out, &header).unwrap();
        assert_eq!(out.as_ptr(), ptr);
    }
}
