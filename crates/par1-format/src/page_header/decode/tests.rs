//! The page header decoder against the three header writers, against the
//! headers and files of `parquet` 60.2.0, and against malformed input.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Builder, ListBuilder, RecordBatch,
    StringArray,
};
use bytes::Bytes;
use parquet::arrow::ArrowWriter;
use parquet::basic as pq;
use parquet::column::page::Page;
use parquet::file::properties::{
    EnabledStatistics, ReaderProperties, WriterProperties, WriterVersion,
};
use parquet::file::reader::FileReader;
use parquet::file::serialized_reader::{ReadOptionsBuilder, SerializedFileReader};
use parquet::file::statistics::Statistics as PqStatistics;
use parquet::schema::types::ColumnPath;

use super::*;
use crate::page_header::encode::tests::{COUNTS, ENCODINGS, SIZES, body, pq_encoding, statistics};
use crate::page_header::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, encode_data_page_v1_header,
    encode_data_page_v2_header, encode_dictionary_page_header,
};
use crate::test_util::reference_header;
use crate::thrift::{ElementType, StructEncoder, encode_varint, encode_zigzag};

const ALL: PageHeaderOptions = PageHeaderOptions::new().with_statistics(true);
const SKIP: PageHeaderOptions = PageHeaderOptions::new();

const CRCS: [Option<u32>; 6] = [
    None,
    Some(0),
    Some(1),
    Some(0x7fff_ffff),
    Some(0x8000_0000),
    Some(u32::MAX),
];

fn known(e: EncodingCode) -> Encoding {
    e.known().unwrap_or_else(|| panic!("{e}"))
}

/// The writer's struct with the fields of `h`, a Data Page v1.
fn as_v1<'a>(h: &PageHeader<'a>) -> DataPageV1Header<'a> {
    let PageKind::DataPage(d) = h.kind else {
        panic!("{h:?}")
    };
    DataPageV1Header {
        uncompressed_size: h.uncompressed_size,
        compressed_size: h.compressed_size,
        crc: h.crc,
        num_values: d.num_values,
        encoding: known(d.encoding),
        def_level_encoding: known(d.def_level_encoding),
        rep_level_encoding: known(d.rep_level_encoding),
        statistics: d.statistics,
    }
}

fn as_v2<'a>(h: &PageHeader<'a>) -> DataPageV2Header<'a> {
    let PageKind::DataPageV2(d) = h.kind else {
        panic!("{h:?}")
    };
    DataPageV2Header {
        uncompressed_size: h.uncompressed_size,
        compressed_size: h.compressed_size,
        crc: h.crc,
        num_values: d.num_values,
        num_nulls: d.num_nulls.unwrap(),
        num_rows: d.num_rows,
        encoding: known(d.encoding),
        def_levels_byte_len: d.def_levels_byte_len,
        rep_levels_byte_len: d.rep_levels_byte_len,
        is_compressed: d.is_compressed,
        statistics: d.statistics,
    }
}

fn as_dictionary(h: &PageHeader<'_>) -> DictionaryPageHeader {
    let PageKind::DictionaryPage(d) = h.kind else {
        panic!("{h:?}")
    };
    DictionaryPageHeader {
        uncompressed_size: h.uncompressed_size,
        compressed_size: h.compressed_size,
        crc: h.crc,
        num_values: d.num_values,
        encoding: known(d.encoding),
        is_sorted: d.is_sorted,
    }
}

/// Reads `buf` with and without statistics, which must agree but for the
/// statistics, and returns the header with them.
fn read_both(buf: &[u8]) -> (PageHeader<'_>, usize) {
    let (with, len) = decode_page_header(buf, &ALL).unwrap_or_else(|e| panic!("{e}: {buf:?}"));
    let (without, skipped_len) = decode_page_header(buf, &SKIP).unwrap();
    assert_eq!(len, skipped_len);
    assert_eq!(without.statistics(), None);
    let mut stripped = with;
    match &mut stripped.kind {
        PageKind::DataPage(d) => d.statistics = None,
        PageKind::DataPageV2(d) => d.statistics = None,
        _ => {}
    }
    assert_eq!(without, stripped);
    (with, len)
}

/// [`read_both`] of a buffer that lives as long as the test.
fn read_owned(buf: Vec<u8>) -> PageHeader<'static> {
    read_both(buf.leak()).0
}

/// Every strict prefix of the header `header` reads as `EOF`.
fn check_prefixes(header: &[u8]) {
    for end in 0..header.len() {
        for options in [ALL, SKIP] {
            match decode_page_header(&header[..end], &options).map_err(ParquetError::into_kind) {
                Err(crate::errors::ParquetErrorKind::EOF(_)) => {}
                other => panic!("prefix {end} of {header:?}: {other:?}"),
            }
        }
    }
}

/// Reads the header `header`, followed by a body, as written.
fn read_written(header: &[u8]) -> PageHeader<'_> {
    check_prefixes(header);
    let (h, len) = read_both(header);
    assert_eq!(len, header.len());
    let mut followed = header.to_vec();
    followed.extend_from_slice(&[0x15, 0x00, 0xff]);
    let (again, len) = read_both(&followed);
    assert_eq!((again.kind.code(), len), (h.kind.code(), header.len()));
    h
}

fn round_trip_v1(h: &DataPageV1Header<'_>) {
    let mut out = Vec::new();
    encode_data_page_v1_header(&mut out, h).unwrap();
    assert_eq!(as_v1(&read_written(&out)), *h, "{out:?}");
}

fn round_trip_v2(h: &DataPageV2Header<'_>) {
    let mut out = Vec::new();
    encode_data_page_v2_header(&mut out, h).unwrap();
    assert_eq!(as_v2(&read_written(&out)), *h, "{out:?}");
}

fn round_trip_dictionary(h: &DictionaryPageHeader) {
    let mut out = Vec::new();
    encode_dictionary_page_header(&mut out, h).unwrap();
    assert_eq!(as_dictionary(&read_written(&out)), *h, "{out:?}");
}

/// Statistics with the fields of the bits of `mask` set.
fn statistics_of_mask(mask: u32, long: &[u8]) -> PageStatistics<'_> {
    let bit = |i: u32| mask & (1 << i) != 0;
    PageStatistics {
        max: bit(0).then_some(&long[..3]),
        min: bit(1).then_some(&long[..0]),
        null_count: bit(2).then_some(-1),
        distinct_count: bit(3).then_some(i64::MAX),
        max_value: bit(4).then_some(long),
        min_value: bit(5).then_some(&long[..1]),
        is_max_value_exact: bit(6).then_some(mask & 0x200 != 0),
        is_min_value_exact: bit(7).then_some(mask & 0x400 == 0),
        nan_count: bit(8).then_some(i64::MIN),
    }
}

#[test]
fn data_page_v1_round_trip() {
    let v1 = |uncompressed_size, compressed_size, crc, num_values| DataPageV1Header {
        uncompressed_size,
        compressed_size,
        crc,
        num_values,
        encoding: Encoding::PLAIN,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    };
    for size in SIZES {
        for compressed in [0, 64, 8192, i32::MAX as usize] {
            for crc in CRCS {
                for count in COUNTS {
                    round_trip_v1(&v1(size, compressed, crc, count));
                }
            }
        }
    }
    for a in ENCODINGS {
        for b in ENCODINGS {
            for c in ENCODINGS {
                round_trip_v1(&DataPageV1Header {
                    encoding: a,
                    def_level_encoding: b,
                    rep_level_encoding: c,
                    ..v1(10, 10, None, 3)
                });
            }
        }
    }
    let long = vec![0xa5; 300];
    for mask in 0..1 << 11 {
        round_trip_v1(&DataPageV1Header {
            statistics: Some(statistics_of_mask(mask, &long)),
            ..v1(1000, 900, CRCS[mask as usize % 6], 50)
        });
    }
    round_trip_v1(&DataPageV1Header {
        statistics: Some(PageStatistics::default()),
        ..v1(0, 0, None, 0)
    });
}

#[test]
fn data_page_v2_round_trip() {
    let v2 = |size: usize, counts: [u32; 5]| DataPageV2Header {
        uncompressed_size: size,
        compressed_size: size,
        crc: None,
        num_values: counts[0],
        num_nulls: counts[1],
        num_rows: counts[2],
        encoding: Encoding::RLE_DICTIONARY,
        def_levels_byte_len: counts[3],
        rep_levels_byte_len: counts[4],
        is_compressed: true,
        statistics: None,
    };
    for size in SIZES {
        let level = (size / 2).min(u32::MAX as usize) as u32;
        for count in COUNTS {
            for counts in [
                [count, count / 2, count / 3, level, level / 3],
                [count, count, count, 0, 0],
                [count, 0, count / 7, level / 9, level],
                [count, count, 0, 0, level],
            ] {
                for crc in CRCS {
                    for is_compressed in [false, true] {
                        let h = DataPageV2Header {
                            crc,
                            is_compressed,
                            ..v2(size, counts)
                        };
                        round_trip_v2(&h);
                        round_trip_v2(&DataPageV2Header {
                            uncompressed_size: i32::MAX as usize,
                            ..h
                        });
                    }
                }
            }
        }
    }
    for encoding in ENCODINGS {
        round_trip_v2(&DataPageV2Header {
            encoding,
            ..v2(7, [3, 1, 2, 4, 3])
        });
    }
    let long = vec![0x5a; 200];
    for mask in 0..1 << 11 {
        round_trip_v2(&DataPageV2Header {
            statistics: Some(statistics_of_mask(mask, &long)),
            is_compressed: mask % 3 == 0,
            ..v2(100, [10, 2, 5, 3, 1])
        });
    }
}

#[test]
fn dictionary_page_round_trip() {
    for size in SIZES {
        for count in COUNTS {
            for encoding in ENCODINGS {
                for crc in CRCS {
                    for is_sorted in [false, true] {
                        round_trip_dictionary(&DictionaryPageHeader {
                            uncompressed_size: size,
                            compressed_size: size / 3,
                            crc,
                            num_values: count,
                            encoding,
                            is_sorted,
                        });
                    }
                }
            }
        }
    }
}

/// `ours` holds the fields of `theirs`, as `parquet` reads or writes them.
fn check_statistics(ours: Option<&PageStatistics<'_>>, theirs: Option<&PqStatistics>) {
    let (s, t) = match (ours, theirs) {
        (None, None) => return,
        (Some(s), Some(t)) => (s, t),
        other => panic!("{other:?}"),
    };
    // `parquet` leaves out the counts above `i64::MAX`.
    let count = |v: Option<i64>| v.map(|v| u64::try_from(v).unwrap());
    let theirs = |v: Option<u64>| v.filter(|&v| i64::try_from(v).is_ok());
    assert_eq!(
        count(s.null_count),
        theirs(t.null_count_opt()),
        "{s:?} {t:?}"
    );
    assert_eq!(count(s.distinct_count), theirs(t.distinct_count_opt()));
    assert_eq!(count(s.nan_count), theirs(t.nan_count_opt()));
    let current = s.min_value.is_some() || s.max_value.is_some();
    let (min, max) = if current {
        (s.min_value, s.max_value)
    } else {
        (s.min, s.max)
    };
    assert_eq!(min, t.min_bytes_opt(), "{s:?} {t:?}");
    assert_eq!(max, t.max_bytes_opt());
    if min.is_some() || max.is_some() {
        assert_eq!(current, !t.is_min_max_deprecated());
    }
    if t.is_min_max_backwards_compatible() && !t.is_min_max_deprecated() {
        assert_eq!((s.min, s.max), (s.min_value, s.max_value));
    }
    if let Some(exact) = s.is_min_value_exact {
        assert_eq!(exact, t.min_is_exact());
    }
    if let Some(exact) = s.is_max_value_exact {
        assert_eq!(exact, t.max_is_exact());
    }
}

/// `h` is the header `parquet` wrote, or read, for `page`.
fn check_against_page(h: &PageHeader<'_>, page: &Page) {
    match (&h.kind, page) {
        (
            PageKind::DataPage(d),
            Page::DataPage {
                num_values,
                encoding,
                def_level_encoding,
                rep_level_encoding,
                statistics,
                ..
            },
        ) => {
            assert_eq!(d.num_values, *num_values);
            assert_eq!(d.encoding.code(), *encoding as i32);
            assert_eq!(d.def_level_encoding.code(), *def_level_encoding as i32);
            assert_eq!(d.rep_level_encoding.code(), *rep_level_encoding as i32);
            check_statistics(d.statistics.as_ref(), statistics.as_ref());
        }
        (
            PageKind::DataPageV2(d),
            Page::DataPageV2 {
                num_values,
                encoding,
                num_nulls,
                num_rows,
                def_levels_byte_len,
                rep_levels_byte_len,
                is_compressed,
                statistics,
                ..
            },
        ) => {
            assert_eq!(d.num_values, *num_values);
            assert_eq!(d.encoding.code(), *encoding as i32);
            assert_eq!(d.num_nulls, Some(*num_nulls));
            assert_eq!(d.num_rows, *num_rows);
            assert_eq!(d.def_levels_byte_len, *def_levels_byte_len);
            assert_eq!(d.rep_levels_byte_len, *rep_levels_byte_len);
            assert_eq!(d.is_compressed, *is_compressed);
            check_statistics(d.statistics.as_ref(), statistics.as_ref());
        }
        (
            PageKind::DictionaryPage(d),
            Page::DictionaryPage {
                num_values,
                encoding,
                is_sorted,
                ..
            },
        ) => {
            assert_eq!(d.num_values, *num_values);
            assert_eq!(d.encoding.code(), *encoding as i32);
            assert_eq!(d.is_sorted, *is_sorted);
        }
        other => panic!("{other:?}"),
    }
}

/// Reads the header `parquet` writes for `page` with a body of `size`
/// bytes capped at 1 MiB, and checks it against the fields of `page`.
fn check_parquet_header(page: Page, size: usize) {
    let compressed = page.buffer().len();
    let header = reference_header(page.clone(), size).unwrap();
    let h = read_written(&header);
    assert_eq!((h.uncompressed_size, h.compressed_size), (size, compressed));
    assert_eq!(h.crc, None);
    check_against_page(&h, &page);
}

#[test]
fn reads_headers_written_by_parquet() {
    let cap = |size: usize| size.min(1 << 20);
    for size in SIZES {
        for count in COUNTS {
            check_parquet_header(
                Page::DataPage {
                    buf: body(cap(size)),
                    num_values: count,
                    encoding: pq::Encoding::PLAIN,
                    def_level_encoding: pq::Encoding::RLE,
                    rep_level_encoding: pq::Encoding::RLE,
                    statistics: None,
                },
                size,
            );
            let level = (cap(size) / 3) as u32;
            check_parquet_header(
                Page::DataPageV2 {
                    buf: body(cap(size)),
                    num_values: count,
                    encoding: pq::Encoding::RLE_DICTIONARY,
                    num_nulls: count / 2,
                    num_rows: count / 3,
                    def_levels_byte_len: level,
                    rep_levels_byte_len: level / 2,
                    is_compressed: count % 2 == 0,
                    statistics: None,
                },
                size,
            );
            for encoding in ENCODINGS {
                check_parquet_header(
                    Page::DictionaryPage {
                        buf: body(cap(size)),
                        num_values: count,
                        encoding: pq_encoding(encoding),
                        is_sorted: count % 2 == 1,
                    },
                    size,
                );
            }
        }
    }
    for a in ENCODINGS {
        for b in ENCODINGS {
            check_parquet_header(
                Page::DataPage {
                    buf: body(10),
                    num_values: 10,
                    encoding: pq_encoding(a),
                    def_level_encoding: pq_encoding(b),
                    rep_level_encoding: pq_encoding(ENCODINGS[(a as usize + 5) % 9]),
                    statistics: None,
                },
                100,
            );
        }
    }
    for stats in statistics() {
        check_parquet_header(
            Page::DataPage {
                buf: body(64),
                num_values: 1000,
                encoding: pq::Encoding::RLE_DICTIONARY,
                def_level_encoding: pq::Encoding::RLE,
                rep_level_encoding: pq::Encoding::RLE,
                statistics: Some(stats.clone()),
            },
            70,
        );
        check_parquet_header(
            Page::DataPageV2 {
                buf: body(5000),
                num_values: 100,
                encoding: pq::Encoding::PLAIN,
                num_nulls: 3,
                num_rows: 100,
                def_levels_byte_len: 20,
                rep_levels_byte_len: 0,
                is_compressed: true,
                statistics: Some(stats),
            },
            6000,
        );
    }
}

/// `parquet` writes counts above `i32::MAX` as negative numbers; they are
/// errors here.
#[test]
fn counts_parquet_wraps_are_errors() {
    let header = reference_header(
        Page::DataPage {
            buf: body(4),
            num_values: u32::MAX,
            encoding: pq::Encoding::PLAIN,
            def_level_encoding: pq::Encoding::RLE,
            rep_level_encoding: pq::Encoding::RLE,
            statistics: None,
        },
        4,
    )
    .unwrap();
    assert!(general(&header).contains("negative DataPageHeader.num_values"));
    let header = reference_header(
        Page::DataPageV2 {
            buf: body(4),
            num_values: 10,
            encoding: pq::Encoding::PLAIN,
            num_nulls: 0,
            num_rows: 1 << 31,
            def_levels_byte_len: 0,
            rep_levels_byte_len: 0,
            is_compressed: true,
            statistics: None,
        },
        4,
    )
    .unwrap();
    assert!(general(&header).contains("negative DataPageHeaderV2.num_rows"));
}

/// Files written by `ArrowWriter` in several configurations.
fn parquet_files() -> Vec<Vec<u8>> {
    let n = 700;
    let mut lists = ListBuilder::new(Int64Builder::new());
    for i in 0..n {
        for j in 0..i % 4 {
            lists.values().append_value(i * 10 + j);
        }
        lists.append(i % 7 != 0);
    }
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "i",
            Arc::new(Int32Array::from_iter(
                (0..n).map(|i| (i % 5 != 0).then_some(i as i32 - 300)),
            )),
        ),
        (
            "s",
            Arc::new(StringArray::from_iter(
                (0..n).map(|i| (i % 11 != 0).then(|| format!("s{}", i % 37))),
            )),
        ),
        (
            "b",
            Arc::new(BooleanArray::from_iter((0..n).map(|i| Some(i % 3 == 0)))),
        ),
        (
            "f",
            Arc::new(Float64Array::from_iter_values((0..n).map(|i| {
                if i % 13 == 0 {
                    f64::NAN
                } else {
                    i as f64 * -0.5
                }
            }))),
        ),
        ("l", Arc::new(lists.finish())),
    ];
    let batch = RecordBatch::try_from_iter(columns).unwrap();

    let mut files = Vec::new();
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        for config in 0..4 {
            let mut props = WriterProperties::builder()
                .set_writer_version(version)
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_write_page_header_statistics(config != 3)
                .set_data_page_row_count_limit(64)
                .set_write_batch_size(32)
                .set_max_row_group_row_count(Some(400));
            props = match config {
                1 => props
                    .set_dictionary_enabled(false)
                    .set_column_encoding(ColumnPath::from("i"), pq::Encoding::DELTA_BINARY_PACKED)
                    .set_column_encoding(ColumnPath::from("s"), pq::Encoding::DELTA_BYTE_ARRAY)
                    .set_column_encoding(ColumnPath::from("f"), pq::Encoding::BYTE_STREAM_SPLIT),
                2 => props
                    .set_dictionary_page_size_limit(64)
                    .set_column_encoding(
                        ColumnPath::from("s"),
                        pq::Encoding::DELTA_LENGTH_BYTE_ARRAY,
                    ),
                _ => props,
            };
            let mut out = Vec::new();
            let mut writer =
                ArrowWriter::try_new(&mut out, batch.schema(), Some(props.build())).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            files.push(out);
        }
    }
    files
}

/// Walks every column chunk of `parquet`'s files by the headers read here,
/// next to `parquet`'s page reader, and compares page by page.
#[test]
fn reads_files_written_by_parquet() {
    let (mut kinds, mut with_statistics) = ([0; 4], 0);
    for file in parquet_files() {
        let options = ReadOptionsBuilder::new()
            .with_reader_properties(
                ReaderProperties::builder()
                    .set_read_page_statistics(true)
                    .build(),
            )
            .build();
        let reader =
            SerializedFileReader::new_with_options(Bytes::from(file.clone()), options).unwrap();
        for (i, rg) in reader.metadata().row_groups().iter().enumerate() {
            let row_group = reader.get_row_group(i).unwrap();
            for (j, chunk) in rg.columns().iter().enumerate() {
                let (start, len) = chunk.byte_range();
                let bytes = &file[start as usize..(start + len) as usize];
                let mut pages = row_group.get_column_page_reader(j).unwrap();
                let mut pos = 0;
                while pos < bytes.len() {
                    let (h, header_len) = read_both(&bytes[pos..]);
                    let page = pages.get_next_page().unwrap().unwrap();
                    check_against_page(&h, &page);
                    // Uncompressed, so the body is as large as the page.
                    assert_eq!(h.compressed_size, h.uncompressed_size);
                    assert_eq!(page.buffer().len(), h.uncompressed_size);
                    check_prefixes(&bytes[pos..pos + header_len]);
                    kinds[h.kind.code() as usize] += 1;
                    with_statistics += usize::from(h.statistics().is_some());
                    pos += header_len + h.compressed_size;
                }
                assert_eq!(pos, bytes.len());
                assert!(pages.get_next_page().unwrap().is_none());
            }
        }
    }
    assert!(kinds[0] > 50 && kinds[2] > 10 && kinds[3] > 50, "{kinds:?}");
    assert!(with_statistics > 100, "{with_statistics}");
}

/// A hand-made `PageHeader` with the fields `fields` writes.
fn hand(fields: impl FnOnce(&mut StructEncoder<'_>)) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = StructEncoder::new(&mut out);
    fields(&mut w);
    w.end();
    out
}

/// The fields every page header starts with.
fn fixed(w: &mut StructEncoder<'_>, page_type: i32, uncompressed: i32, compressed: i32) {
    w.i32(1, page_type);
    w.i32(2, uncompressed);
    w.i32(3, compressed);
}

/// A `DataPageHeader` as field `id`.
fn v1_struct(w: &mut StructEncoder<'_>, id: i16, num_values: i32, encodings: [i32; 3]) {
    let mut s = w.begin_struct(id);
    s.i32(1, num_values);
    s.i32(2, encodings[0]);
    s.i32(3, encodings[1]);
    s.i32(4, encodings[2]);
    s.end();
}

/// A `DataPageHeaderV2` as field `id` with the six required fields.
fn v2_struct(w: &mut StructEncoder<'_>, id: i16, fields: [i32; 6]) {
    let mut s = w.begin_struct(id);
    for (field, v) in (1..).zip(fields) {
        s.i32(field, v);
    }
    s.end();
}

fn dictionary_struct(w: &mut StructEncoder<'_>, id: i16, num_values: i32, encoding: i32) {
    let mut s = w.begin_struct(id);
    s.i32(1, num_values);
    s.i32(2, encoding);
    s.end();
}

fn v1_page(num_values: i32, encodings: [i32; 3]) -> Vec<u8> {
    hand(|w| {
        fixed(w, 0, 10, 10);
        v1_struct(w, 5, num_values, encodings);
    })
}

fn v2_page(sizes: [i32; 2], fields: [i32; 6]) -> Vec<u8> {
    hand(|w| {
        fixed(w, 3, sizes[0], sizes[1]);
        v2_struct(w, 8, fields);
    })
}

/// The message of the `General` error both options return for `buf`.
fn general(buf: &[u8]) -> String {
    let message = |options| match decode_page_header(buf, &options).map_err(ParquetError::into_kind)
    {
        Err(crate::errors::ParquetErrorKind::General(m)) => m.into_owned(),
        other => panic!("{buf:?}: {other:?}"),
    };
    let m = message(ALL);
    assert_eq!(message(SKIP), m);
    assert!(m.starts_with("Parquet page header: "), "{m}");
    m
}

fn is_eof(buf: &[u8], options: &PageHeaderOptions) -> bool {
    matches!(
        (decode_page_header(buf, options))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(crate::errors::ParquetErrorKind::EOF(_))
    )
}

#[test]
fn negative_sizes_and_counts_are_errors() {
    for v in [-1, i32::MIN] {
        let m = general(&hand(|w| {
            fixed(w, 2, v, 4);
            dictionary_struct(w, 7, 1, 0);
        }));
        assert!(m.contains("negative uncompressed_page_size"), "{m}");
        let m = general(&hand(|w| {
            fixed(w, 2, 4, v);
            dictionary_struct(w, 7, 1, 0);
        }));
        assert!(m.contains("negative compressed_page_size"), "{m}");
        let m = general(&hand(|w| {
            fixed(w, 2, 4, 4);
            dictionary_struct(w, 7, v, 0);
        }));
        assert!(
            m.contains("negative DictionaryPageHeader.num_values"),
            "{m}"
        );
        let m = general(&v1_page(v, [0, 3, 3]));
        assert!(m.contains("negative DataPageHeader.num_values"), "{m}");
        // A negative `num_nulls` and the encoding are not errors.
        for (i, name) in [
            "num_values",
            "",
            "num_rows",
            "",
            "definition_levels_byte_length",
            "repetition_levels_byte_length",
        ]
        .iter()
        .enumerate()
        {
            if name.is_empty() {
                continue;
            }
            let mut fields = [5, 0, 0, 0, 0, 0];
            fields[i] = v;
            let m = general(&v2_page([10, 10], fields));
            assert!(
                m.contains(&format!("negative DataPageHeaderV2.{name}")),
                "{m}"
            );
        }
    }
    // A negative page type is a type this crate does not know.
    let h = read_owned(hand(|w| fixed(w, -1, 0, 7)));
    assert_eq!(h.kind, PageKind::Unknown(-1));
}

#[test]
fn missing_required_fields_are_errors() {
    for (skip, name) in [
        (1, "PageHeader.type"),
        (2, "PageHeader.uncompressed_page_size"),
        (3, "PageHeader.compressed_page_size"),
    ] {
        let buf = hand(|w| {
            for (id, v) in [(1, 2), (2, 4), (3, 4)] {
                if id != skip {
                    w.i32(id, v);
                }
            }
            dictionary_struct(w, 7, 1, 0);
        });
        let m = general(&buf);
        assert!(
            m.ends_with(&format!("Required Thrift field {name} is missing")),
            "{m}"
        );
    }
    let names = [
        "DataPageHeader.num_values",
        "DataPageHeader.encoding",
        "DataPageHeader.definition_level_encoding",
        "DataPageHeader.repetition_level_encoding",
    ];
    for (skip, name) in (1..).zip(names) {
        let buf = hand(|w| {
            fixed(w, 0, 4, 4);
            let mut s = w.begin_struct(5);
            for id in 1..=4 {
                if id != skip {
                    s.i32(id, 0);
                }
            }
            s.end();
        });
        assert!(general(&buf).contains(name), "{name}");
    }
    let names = [
        "DataPageHeaderV2.num_values",
        "DataPageHeaderV2.num_nulls",
        "DataPageHeaderV2.num_rows",
        "DataPageHeaderV2.encoding",
        "DataPageHeaderV2.definition_levels_byte_length",
        "DataPageHeaderV2.repetition_levels_byte_length",
    ];
    for (skip, name) in (1..).zip(names) {
        let buf = hand(|w| {
            fixed(w, 3, 4, 4);
            let mut s = w.begin_struct(8);
            for id in 1..=6 {
                if id != skip {
                    s.i32(id, 0);
                }
            }
            s.end();
        });
        assert!(general(&buf).contains(name), "{name}");
    }
    for (skip, name) in [
        (1, "DictionaryPageHeader.num_values"),
        (2, "DictionaryPageHeader.encoding"),
    ] {
        let buf = hand(|w| {
            fixed(w, 2, 4, 4);
            let mut s = w.begin_struct(7);
            for id in 1..=2 {
                if id != skip {
                    s.i32(id, 0);
                }
            }
            s.end();
        });
        assert!(general(&buf).contains(name), "{name}");
    }

    // A required field of another wire type is skipped, then missing.
    let buf = hand(|w| {
        w.i64(1, 2);
        w.i32(2, 4);
        w.i32(3, 4);
        dictionary_struct(w, 7, 1, 0);
    });
    assert!(general(&buf).contains("PageHeader.type is missing"));
    let buf = hand(|w| {
        fixed(w, 0, 4, 4);
        w.binary(5, b"not a struct");
    });
    assert!(general(&buf).contains("PageHeader.data_page_header is missing"));
}

#[test]
fn the_page_specific_struct_matches_the_type() {
    let v1 = |w: &mut StructEncoder<'_>| v1_struct(w, 5, 1, [0, 3, 3]);
    let index = |w: &mut StructEncoder<'_>| w.empty_struct(6);
    let dictionary = |w: &mut StructEncoder<'_>| dictionary_struct(w, 7, 1, 0);
    let v2 = |w: &mut StructEncoder<'_>| v2_struct(w, 8, [1, 0, 1, 0, 0, 0]);
    let structs: [&dyn Fn(&mut StructEncoder<'_>); 4] = [&v1, &index, &dictionary, &v2];
    let names = [
        "data_page_header",
        "",
        "dictionary_page_header",
        "data_page_header_v2",
    ];
    for page_type in [0, 1, 2, 3, 4, 99, -3] {
        for mask in 0..16u32 {
            let buf = hand(|w| {
                fixed(w, page_type, 4, 4);
                for (i, s) in structs.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        s(w);
                    }
                }
            });
            let own = usize::try_from(page_type).ok().filter(|&t| t < 4);
            let own_bit = own.map_or(0, |t| 1 << t);
            let result = decode_page_header(&buf, &ALL);
            // A page the caller skips may carry any page-specific struct.
            let skipped = matches!(own, Some(1) | None);
            if skipped {
                assert!(result.is_ok(), "{page_type} {mask}");
            } else if mask & !own_bit != 0 {
                if let Some(t) = own.filter(|_| mask & own_bit == 0) {
                    assert!(general(&buf).contains(names[t]), "{page_type} {mask}");
                } else {
                    assert!(general(&buf).contains("the header of another page type"));
                }
                continue;
            }
            match own {
                _ if skipped => {}
                Some(t) if mask & own_bit == 0 => {
                    let m = general(&buf);
                    assert!(
                        m.contains(&format!("PageHeader.{} is missing", names[t])),
                        "{m}"
                    );
                }
                _ => assert!(result.is_ok()),
            }
            if let Ok((h, len)) = result {
                assert_eq!(len, buf.len());
                assert_eq!(h.kind.code(), page_type);
                let expected = PageType::VARIANTS
                    .iter()
                    .copied()
                    .find(|&t| i32::from(t) == page_type);
                assert_eq!(h.kind.page_type(), expected);
            }
        }
    }

    // An index page reads with or without its empty struct, and a page of
    // an unknown type with its fields skipped: both are skipped by size.
    let h = read_owned(hand(|w| {
        fixed(w, 1, 30, 20);
        let mut s = w.begin_struct(6);
        s.i64(1, 5);
        s.end();
        w.i32(4, 7);
    }));
    assert_eq!(
        h,
        PageHeader {
            uncompressed_size: 30,
            compressed_size: 20,
            crc: Some(7),
            kind: PageKind::IndexPage,
        }
    );
    let h = read_owned(hand(|w| {
        fixed(w, 4, 100, 50);
        let mut s = w.begin_struct(9);
        s.i32(1, 1);
        s.binary(2, b"future");
        s.end();
    }));
    assert_eq!((h.kind, h.compressed_size), (PageKind::Unknown(4), 50));
}

#[test]
fn data_page_v2_levels_and_counts_are_checked() {
    // [num_values, num_nulls, num_rows, encoding, def, rep]
    for (sizes, fields, ok) in [
        ([10, 10], [5, 5, 5, 0, 6, 4], true),
        ([10, 10], [5, 5, 5, 0, 6, 5], false),
        ([10, 9], [5, 5, 5, 0, 6, 4], false),
        ([9, 10], [5, 5, 5, 0, 6, 4], false),
        ([10, 0], [5, 5, 5, 0, 0, 0], true),
        ([0, 10], [5, 0, 1, 0, 0, 1], false),
        ([i32::MAX, i32::MAX], [5, 0, 1, 0, i32::MAX, 0], true),
        ([i32::MAX, i32::MAX], [5, 0, 1, 0, i32::MAX, 1], false),
        (
            [i32::MAX, i32::MAX],
            [5, 0, 1, 0, i32::MAX, i32::MAX],
            false,
        ),
        ([10, 10], [5, 6, 1, 0, 0, 0], false),
        ([10, 10], [5, 1, 6, 0, 0, 0], false),
        ([10, 10], [0, 0, 0, 0, 0, 0], true),
        ([10, 10], [i32::MAX, i32::MAX, i32::MAX, 0, 0, 0], true),
    ] {
        let buf = v2_page(sizes, fields);
        if ok {
            read_both(&buf);
        } else {
            let m = general(&buf);
            assert!(m.contains("Data Page v2 "), "{m}");
        }
    }
}

#[test]
fn unknown_encodings_still_read() {
    for code in [1, 11, 99, -1, i32::MIN, i32::MAX] {
        let unknown = EncodingCode::new(code);
        assert_eq!(unknown.known(), None);
        assert!(matches!(
            (unknown.encoding()).as_ref().map_err(|e| e.kind()),
            Err(crate::errors::ParquetErrorKind::NYI(_))
        ));
        assert_eq!(unknown.to_string(), format!("unknown encoding {code}"));
        for at in 0..3 {
            let mut encodings = [0, 3, 3];
            encodings[at] = code;
            let h = read_owned(v1_page(1, encodings));
            let PageKind::DataPage(d) = h.kind else {
                panic!()
            };
            let read = [d.encoding, d.def_level_encoding, d.rep_level_encoding];
            assert_eq!(read[at], unknown);
            assert_eq!(read.map(EncodingCode::code), encodings);
        }
        let h = read_owned(v2_page([4, 4], [1, 0, 1, code, 0, 0]));
        let PageKind::DataPageV2(d) = h.kind else {
            panic!()
        };
        assert_eq!(d.encoding, unknown);
        let h = read_owned(hand(|w| {
            fixed(w, 2, 4, 4);
            dictionary_struct(w, 7, 1, code);
        }));
        let PageKind::DictionaryPage(d) = h.kind else {
            panic!()
        };
        assert_eq!(d.encoding.code(), code);
    }
    for &e in Encoding::VARIANTS {
        let code = EncodingCode::from(e);
        assert_eq!(code.known(), Some(e));
        assert_eq!(code, e);
        assert_eq!(code.encoding().unwrap(), e);
        assert_eq!(code.to_string(), e.to_string());
    }
}

#[test]
fn optional_fields_have_their_defaults() {
    let h = read_owned(v2_page([4, 4], [1, 0, 1, 0, 0, 0]));
    assert_eq!(h.crc, None);
    let PageKind::DataPageV2(d) = h.kind else {
        panic!()
    };
    assert!(d.is_compressed);
    assert_eq!(d.statistics, None);
    let h = read_owned(hand(|w| {
        fixed(w, 2, 4, 4);
        dictionary_struct(w, 7, 1, 0);
    }));
    let PageKind::DictionaryPage(d) = h.kind else {
        panic!()
    };
    assert!(!d.is_sorted);
    assert_eq!(h.statistics(), None);
}

#[test]
fn unknown_fields_and_wire_types_are_skipped() {
    let clean = hand(|w| {
        fixed(w, 0, 40, 30);
        let mut s = w.begin_struct(5);
        s.i32(1, 9);
        s.i32(2, 8);
        s.i32(3, 3);
        s.i32(4, 3);
        let mut stats = s.begin_struct(5);
        stats.i64(3, 2);
        stats.binary(5, b"max");
        stats.end();
        s.end();
    });
    let noisy = hand(|w| {
        fixed(w, 0, 40, 30);
        // CRC of another wire type.
        w.binary(4, b"crc");
        let mut s = w.begin_struct(5);
        s.i32(1, 9);
        s.double(9, 1.5);
        s.i32(2, 8);
        s.i32(3, 3);
        s.i32(4, 3);
        let mut stats = s.begin_struct(5);
        stats.i32(1, 7);
        stats.i64(3, 2);
        stats.binary(5, b"max");
        let mut future = stats.begin_struct(20);
        future.i32(1, 1);
        future.end();
        stats.end();
        s.end();
        w.binary(9, b"future field");
        let mut list = w.begin_list(100, ElementType::Struct, 2);
        for _ in 0..2 {
            let mut e = list.begin_struct();
            e.i64(1, -1);
            e.end();
        }
        w.i64(i16::MAX, 1);
    });
    let (a, _) = read_both(&clean);
    let (b, len) = read_both(&noisy);
    assert_eq!(a, b);
    assert_eq!(len, noisy.len());
    check_prefixes(&noisy);
    assert_eq!(
        b.statistics().copied(),
        Some(PageStatistics {
            null_count: Some(2),
            max_value: Some(b"max"),
            ..Default::default()
        })
    );

    // Fields in any order, the page-specific struct first.
    let reordered = hand(|w| {
        v2_struct(w, 8, [3, 1, 2, 0, 1, 1]);
        w.i32(3, 4);
        w.i32(1, 3);
        w.i32(2, 5);
    });
    let (h, _) = read_both(&reordered);
    assert_eq!((h.uncompressed_size, h.compressed_size), (5, 4));
    assert!(matches!(h.kind, PageKind::DataPageV2(_)));
}

#[test]
fn repeated_fields_are_errors() {
    let m = general(&hand(|w| {
        fixed(w, 2, 4, 4);
        dictionary_struct(w, 7, 1, 0);
        w.i32(1, 2);
    }));
    assert!(m.contains("a field occurs twice"), "{m}");
    let m = general(&hand(|w| {
        fixed(w, 0, 4, 4);
        v1_struct(w, 5, 1, [0, 3, 3]);
        v1_struct(w, 5, 1, [0, 3, 3]);
    }));
    assert!(m.contains("a field occurs twice"), "{m}");
    // Skipped statistics are not looked into.
    let buf = hand(|w| {
        fixed(w, 0, 4, 4);
        let mut s = w.begin_struct(5);
        s.i32(1, 1);
        s.i32(2, 0);
        s.i32(3, 3);
        s.i32(4, 3);
        let mut stats = s.begin_struct(5);
        stats.i64(3, 1);
        stats.i64(3, 1);
        stats.end();
        s.end();
    });
    assert!(decode_page_header(&buf, &SKIP).is_ok());
    assert!(
        matches!((decode_page_header(&buf, &ALL)).as_ref().map_err(|e| e.kind()), Err(crate::errors::ParquetErrorKind::General(m)) if m.contains("twice"))
    );
}

#[test]
fn truncation_is_eof_and_corruption_is_not() {
    assert!(is_eof(&[], &ALL));
    // A statistics value or an unknown list longer than the input: EOF, as
    // more bytes could hold it.
    let mut huge_binary = vec![0x15, 0x00, 0x15, 0x08, 0x15, 0x08, 0x1c, 0x15, 0x02];
    huge_binary.extend([0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x1c, 0x58]);
    encode_varint(&mut huge_binary, 1 << 40);
    huge_binary.extend([0; 16]);
    let mut huge_list = vec![0x15, 0x00, 0x15, 0x08, 0x15, 0x08, 0x79, 0xf6];
    encode_varint(&mut huge_list, 1 << 40);
    huge_list.extend([0; 16]);
    for buf in [&huge_binary, &huge_list] {
        assert!(is_eof(buf, &ALL) && is_eof(buf, &SKIP), "{buf:?}");
    }

    // Values no extension of the input makes valid.
    let mut too_long = vec![0x15];
    too_long.extend([0xff; 10]);
    too_long.push(0x01);
    let mut too_deep = vec![0x15, 0x00, 0x15, 0x08, 0x15, 0x08, 0x9c];
    too_deep.extend([0x1c; 70]);
    too_deep.extend([0x00; 72]);
    for (buf, message) in [
        (too_long, "Thrift varint overflows"),
        (vec![0x15, 0x80, 0x80, 0x80, 0x80, 0x20], "out of range"),
        (vec![0x1e], "Invalid Thrift field type 14"),
        (too_deep, "nested deeper"),
    ] {
        let m = general(&buf);
        assert!(m.contains(message), "{m}");
        check_prefix_closed(&buf);
    }
}

/// Reads `buf` and each of its prefixes. A prefix reads as `EOF`, or as
/// `buf` does: more bytes never turn an error other than `EOF` into
/// anything else, nor change a header that read.
fn check_prefix_closed(buf: &[u8]) {
    for options in [ALL, SKIP] {
        let full = decode_page_header(buf, &options);
        for end in 0..buf.len() {
            let part = decode_page_header(&buf[..end], &options);
            use crate::errors::ParquetErrorKind as K;
            match (
                part.as_ref().map_err(ParquetError::kind),
                full.as_ref().map_err(ParquetError::kind),
            ) {
                (Err(K::EOF(_)), Ok((_, len))) => assert!(end < *len),
                (Err(K::EOF(_)), Err(K::EOF(_) | K::General(_))) => {}
                (Ok(a), Ok(b)) => assert_eq!(a, b),
                (Err(K::General(a)), Err(K::General(b))) => {
                    assert_eq!(a, b);
                }
                _ => panic!("prefix {end} of {buf:?}: {part:?}, whole: {full:?}"),
            }
        }
        if let Ok((h, len)) = &full {
            assert!(*len <= buf.len());
            if let Some(s) = h.statistics() {
                for v in [s.max, s.min, s.max_value, s.min_value]
                    .into_iter()
                    .flatten()
                {
                    let range = buf.as_ptr_range();
                    assert!(range.contains(&v.as_ptr()) || v.is_empty());
                }
            }
        }
    }
}

/// Valid headers of every kind, to corrupt.
fn corpus() -> Vec<Vec<u8>> {
    let long = vec![0x33; 40];
    let mut out = Vec::new();
    for mask in [0, 0x1ff, 0x0f0, 0x10f] {
        let mut buf = Vec::new();
        encode_data_page_v1_header(
            &mut buf,
            &DataPageV1Header {
                uncompressed_size: 1000,
                compressed_size: 70,
                crc: Some(0x1234_5678),
                num_values: 300,
                encoding: Encoding::RLE_DICTIONARY,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: (mask != 0).then(|| statistics_of_mask(mask, &long)),
            },
        )
        .unwrap();
        out.push(buf);
        let mut buf = Vec::new();
        encode_data_page_v2_header(
            &mut buf,
            &DataPageV2Header {
                uncompressed_size: 5000,
                compressed_size: 300,
                crc: None,
                num_values: 300,
                num_nulls: 20,
                num_rows: 100,
                encoding: Encoding::DELTA_BYTE_ARRAY,
                def_levels_byte_len: 40,
                rep_levels_byte_len: 30,
                is_compressed: mask % 2 == 0,
                statistics: (mask != 0).then(|| statistics_of_mask(mask, &long)),
            },
        )
        .unwrap();
        out.push(buf);
    }
    let mut buf = Vec::new();
    encode_dictionary_page_header(
        &mut buf,
        &DictionaryPageHeader {
            uncompressed_size: 1 << 20,
            compressed_size: 1 << 19,
            crc: Some(u32::MAX),
            num_values: 1 << 16,
            encoding: Encoding::PLAIN,
            is_sorted: true,
        },
    )
    .unwrap();
    out.push(buf);
    out.push(hand(|w| {
        fixed(w, 1, 8, 8);
        w.empty_struct(6);
    }));
    out.push(hand(|w| {
        fixed(w, 7, 8, 8);
        w.binary(12, b"future");
    }));
    out
}

#[test]
fn corrupted_headers_never_panic() {
    let mut corrupted = 0;
    for header in corpus() {
        check_prefix_closed(&header);
        let mut buf = header.clone();
        for i in 0..buf.len() {
            let original = buf[i];
            let changes = (0..8).map(|bit| original ^ (1 << bit)).chain([0x00, 0xff]);
            for v in changes {
                buf[i] = v;
                check_prefix_closed(&buf);
                corrupted += usize::from(decode_page_header(&buf, &ALL).is_err());
            }
            buf[i] = original;
        }
    }
    assert!(corrupted > 1000, "{corrupted}");
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[test]
fn random_bytes_never_panic() {
    let mut rng = Rng(7);
    let corpus = corpus();
    for i in 0..4000 {
        let len = (rng.next() % 48) as usize;
        let mut buf: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        // Half of them start like a header, to get past the first fields.
        if i % 2 == 0 {
            let header = &corpus[i % corpus.len()];
            let keep = (rng.next() as usize) % header.len();
            buf.splice(0..0, header[..keep].iter().copied());
        }
        check_prefix_closed(&buf);
    }
}

#[test]
fn options() {
    assert!(!PageHeaderOptions::new().statistics());
    assert_eq!(PageHeaderOptions::default(), PageHeaderOptions::new());
    assert!(ALL.statistics());
    assert!(!ALL.with_statistics(false).statistics());
}

#[test]
fn negative_num_nulls_is_unknown() {
    for v in [-1, -2, -1000, i32::MIN] {
        for fields in [[5, v, 5, 0, 0, 0], [0, v, 0, 0, 0, 0], [5, v, 1, 0, 4, 6]] {
            let buf = v2_page([10, 10], fields);
            let h = read_written(&buf);
            let PageKind::DataPageV2(d) = h.kind else {
                panic!("{h:?}")
            };
            assert_eq!(d.num_nulls, None);
            assert_eq!(
                (d.num_values, d.num_rows),
                (fields[0] as u32, fields[2] as u32)
            );
            check_prefix_closed(&buf);
        }
    }
    // Known counts are still checked against the values.
    for (nulls, ok) in [(0, true), (5, true), (6, false), (i32::MAX, false)] {
        let buf = v2_page([10, 10], [5, nulls, 5, 0, 0, 0]);
        if ok {
            let PageKind::DataPageV2(d) = read_owned(buf).kind else {
                panic!()
            };
            assert_eq!(d.num_nulls, Some(nulls as u32));
        } else {
            assert!(general(&buf).contains("more nulls than values"));
        }
    }
    // `parquet` writes a count above `i32::MAX` as a negative number, as
    // parquet-java writes an unknown one.
    let header = reference_header(
        Page::DataPageV2 {
            buf: body(4),
            num_values: 10,
            encoding: pq::Encoding::PLAIN,
            num_nulls: u32::MAX,
            num_rows: 10,
            def_levels_byte_len: 0,
            rep_levels_byte_len: 0,
            is_compressed: true,
            statistics: None,
        },
        4,
    )
    .unwrap();
    let PageKind::DataPageV2(d) = read_written(&header).kind else {
        panic!()
    };
    assert_eq!(d.num_nulls, None);
}

/// A Data Page v1 header whose statistics struct holds `statistics`, hand
/// written: `StructEncoder` cannot write a field id past `i16::MAX`.
fn v1_page_with_raw_statistics(statistics: &[u8]) -> Vec<u8> {
    // type 0, sizes 4 and 4, then field 5: num_values 1, encodings 0, 3, 3,
    // then field 5 of that, the statistics.
    let mut buf = vec![0x15, 0x00, 0x15, 0x08, 0x15, 0x08, 0x2c];
    buf.extend([0x15, 0x02, 0x15, 0x00, 0x15, 0x06, 0x15, 0x06, 0x1c]);
    buf.extend_from_slice(statistics);
    buf.extend([0x00, 0x00, 0x00]);
    buf
}

/// Skipped statistics are skipped as a Thrift value: what only decoding
/// them notices fails only when they are decoded.
#[test]
fn skipped_statistics_are_not_decoded() {
    let mut overflow = vec![0x06];
    encode_zigzag(&mut overflow, i64::from(i16::MAX));
    // null_count 1 with the long form of its id, then a field one past
    // `i16::MAX`.
    overflow.extend([0x02, 0x16, 0x02]);
    let mut twice = Vec::new();
    for _ in 0..2 {
        twice.push(0x06);
        encode_zigzag(&mut twice, 3);
        twice.push(0x02);
    }
    for (statistics, message) in [
        (overflow, "field id overflows i16"),
        (twice, "a field occurs twice"),
    ] {
        let buf = v1_page_with_raw_statistics(&statistics);
        let (h, len) = decode_page_header(&buf, &SKIP).unwrap();
        assert_eq!(len, buf.len());
        assert_eq!(h.kind.num_values(), Some(1));
        assert_eq!(h.statistics(), None);
        match decode_page_header(&buf, &ALL).map_err(ParquetError::into_kind) {
            Err(crate::errors::ParquetErrorKind::General(m)) => {
                assert!(m.contains(message), "{m}");
            }
            other => panic!("{other:?}"),
        }
        check_prefix_closed(&buf);
    }
    // The same statistics, well formed, read when decoded.
    let mut ok = vec![0x06];
    encode_zigzag(&mut ok, 3);
    ok.push(0x02);
    let buf = v1_page_with_raw_statistics(&ok);
    let (h, _) = read_both(&buf);
    assert_eq!(h.statistics().and_then(|s| s.null_count), Some(1));
}

#[test]
fn huge_maps_are_eof_or_skipped() {
    // An unknown map field of the page header, and one of its statistics,
    // whose count is far more than the input holds.
    for count in [1 << 40, u64::MAX >> 1, 1 << 20] {
        for types in [0x55, 0xcc, 0x77, 0x8d] {
            let mut map = Vec::new();
            encode_varint(&mut map, count);
            map.push(types);
            map.extend([0; 32]);
            let mut top = hand(|w| fixed(w, 2, 4, 4));
            top.pop();
            // Field 9: delta 6 from field 3.
            top.push(0x6b);
            top.extend_from_slice(&map);
            // Field 20 of the statistics, a map.
            let mut stats = vec![0x0b];
            encode_zigzag(&mut stats, 20);
            stats.extend_from_slice(&map);
            let nested = v1_page_with_raw_statistics(&stats);
            for buf in [&top, &nested] {
                assert!(is_eof(buf, &ALL) && is_eof(buf, &SKIP), "{buf:?}");
                check_prefix_closed(buf);
            }
        }
    }
    // A map of a thousand pairs of empty structs, as large as the input
    // allows, is skipped.
    let mut top = hand(|w| {
        fixed(w, 2, 4, 4);
        dictionary_struct(w, 7, 1, 0);
    });
    top.pop();
    // Field 9: delta 2 from field 7.
    top.push(0x2b);
    encode_varint(&mut top, 1000);
    top.push(0xcc);
    top.extend([0; 2000]);
    top.push(0x00);
    let (h, len) = read_both(&top);
    assert_eq!((h.kind.num_values(), len), (Some(1), top.len()));
    // One byte short, the input cannot hold the pairs: EOF.
    top.truncate(top.len() - 2);
    assert!(is_eof(&top, &ALL) && is_eof(&top, &SKIP));
}

/// A field header with the long form of its id.
fn long_field(out: &mut Vec<u8>, ty: FieldType, id: i16) {
    out.push(ty as u8);
    encode_zigzag(out, id.into());
}

fn long_i32(out: &mut Vec<u8>, id: i16, v: i32) {
    long_field(out, FieldType::I32, id);
    encode_zigzag(out, v.into());
}

/// Known fields whose ids are written in the long form, which writers may
/// use for any id, read as in the short form.
#[test]
fn known_fields_with_long_field_ids() {
    let stats = PageStatistics {
        null_count: Some(5),
        max_value: Some(b"zz"),
        is_max_value_exact: Some(true),
        ..Default::default()
    };
    let long_statistics = |out: &mut Vec<u8>, id| {
        long_field(out, FieldType::Struct, id);
        long_field(out, FieldType::I64, 3);
        encode_zigzag(out, 5);
        long_field(out, FieldType::Binary, 5);
        encode_varint(out, 2);
        out.extend(b"zz");
        long_field(out, FieldType::BooleanTrue, 7);
        out.push(0x00);
    };

    let mut v2 = Vec::new();
    for (id, v) in [(1, 3), (2, 100), (3, 90), (4, 0x1234)] {
        long_i32(&mut v2, id, v);
    }
    long_field(&mut v2, FieldType::Struct, 8);
    for (id, v) in (1..).zip([10, 2, 4, 8, 6, 3]) {
        long_i32(&mut v2, id, v);
    }
    long_field(&mut v2, FieldType::BooleanFalse, 7);
    long_statistics(&mut v2, 8);
    v2.extend([0x00, 0x00]);
    let h = read_written(&v2);
    assert_eq!(
        as_v2(&h),
        DataPageV2Header {
            uncompressed_size: 100,
            compressed_size: 90,
            crc: Some(0x1234),
            num_values: 10,
            num_nulls: 2,
            num_rows: 4,
            encoding: Encoding::RLE_DICTIONARY,
            def_levels_byte_len: 6,
            rep_levels_byte_len: 3,
            is_compressed: false,
            statistics: Some(stats),
        }
    );

    let mut v1 = Vec::new();
    for (id, v) in [(1, 0), (2, 20), (3, 20)] {
        long_i32(&mut v1, id, v);
    }
    long_field(&mut v1, FieldType::Struct, 5);
    for (id, v) in (1..).zip([7, 0, 3, 3]) {
        long_i32(&mut v1, id, v);
    }
    long_statistics(&mut v1, 5);
    v1.extend([0x00, 0x00]);
    let h = read_written(&v1);
    assert_eq!(h.kind.num_values(), Some(7));
    assert_eq!(h.statistics(), Some(&stats));

    let mut dictionary = Vec::new();
    for (id, v) in [(1, 2), (2, 40), (3, 30)] {
        long_i32(&mut dictionary, id, v);
    }
    long_field(&mut dictionary, FieldType::Struct, 7);
    long_i32(&mut dictionary, 1, 9);
    long_i32(&mut dictionary, 2, 0);
    long_field(&mut dictionary, FieldType::BooleanTrue, 3);
    dictionary.extend([0x00, 0x00]);
    assert_eq!(
        as_dictionary(&read_written(&dictionary)),
        DictionaryPageHeader {
            uncompressed_size: 40,
            compressed_size: 30,
            crc: None,
            num_values: 9,
            encoding: Encoding::PLAIN,
            is_sorted: true,
        }
    );
}

#[test]
fn num_values_of_each_kind() {
    let v1 = read_owned(v1_page(7, [0, 3, 3]));
    let v2 = read_owned(v2_page([4, 4], [9, 1, 2, 0, 0, 0]));
    let dictionary = read_owned(hand(|w| {
        fixed(w, 2, 4, 4);
        dictionary_struct(w, 7, 11, 0);
    }));
    let index = read_owned(hand(|w| fixed(w, 1, 4, 4)));
    let unknown = read_owned(hand(|w| fixed(w, 9, 4, 4)));
    assert_eq!(
        [v1, v2, dictionary, index, unknown].map(|h| h.kind.num_values()),
        [Some(7), Some(9), Some(11), None, None]
    );
}
