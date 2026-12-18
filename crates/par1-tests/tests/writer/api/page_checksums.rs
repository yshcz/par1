//! Page checksums: with `WriteOptions::with_page_checksums`, every page header
//! holds the CRC-32 of the page as stored after the header, which `parquet`'s
//! reader (with its `crc` feature) verifies; without it, no header holds one.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::*;
use invariants::raw::{self, RawPage};
use par1_arrow::writer::Encoding as NativeEncoding;
use par1_arrow::writer::{
    ColumnOptions, Compression, DataPageVersion, GzipLevel, ParquetWriter, WriteOptions, ZstdLevel,
};
use parquet::basic::{Encoding, PageType};
use parquet::file::reader::SerializedFileReader;
use rand::RngExt;

const ROWS: usize = 30_000;

const VERSIONS: [DataPageVersion; 2] = [DataPageVersion::V1, DataPageVersion::V2];

/// CRC-32 (IEEE, the polynomial of GZIP), bit by bit, so that the check does
/// not share code with the writer.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }

    !crc
}

#[test]
fn crc32_is_the_standard_one() {
    // The check value of CRC-32/ISO-HDLC; CRC-32C would be 0xE306_9283.
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

fn schema() -> SchemaRef {
    let item = Arc::new(Field::new_list_field(DataType::Int32, true));
    Arc::new(Schema::new(vec![
        // Dictionary encoded throughout.
        Field::new("dict", DataType::Int64, false),
        // Falls back to PLAIN past its small dictionary page limit, and is
        // compressed straight from the array where a page is one slice.
        Field::new("plain", DataType::Int64, false),
        Field::new("nullable", DataType::Float64, true),
        Field::new("list", DataType::List(item), true),
        Field::new("bytes", DataType::Utf8, true),
        Field::new("bool", DataType::Boolean, true),
        // Random bytes without a dictionary: no codec shrinks them, so its
        // Data Page v2 values stay uncompressed.
        Field::new("noise", DataType::FixedSizeBinary(32), false),
    ]))
}

/// The rows of [`schema`], in two batches, so that some pages span both.
fn batches() -> Vec<RecordBatch> {
    let mut rng = rng(11);
    let dict = Int64Array::from_iter_values((0..ROWS).map(|i| (i % 100) as i64));
    let plain = Int64Array::from_iter_values((0..ROWS).map(|_| rng.random::<i64>()));
    let nullable =
        Float64Array::from_iter((0..ROWS).map(|i| (i % 5 != 0).then_some(i as f64 * 0.5)));

    let mut list = ListBuilder::new(Int32Builder::new());
    for i in 0..ROWS {
        if i % 9 == 0 {
            list.append_null();
            continue;
        }

        for j in 0..i % 4 {
            let v = (i + j) as i32;
            list.values()
                .append_option((v % 6 != 0).then_some(v % 1000));
        }

        list.append(true);
    }

    // Few distinct values: whether a byte array dictionary is abandoned
    // for long probes depends on the random seed of its hash table.
    let bytes = StringArray::from_iter(
        (0..ROWS).map(|i| (i % 7 != 0).then(|| format!("value-{}", rng.random::<u32>() % 300))),
    );
    let bools = BooleanArray::from_iter((0..ROWS).map(|i| (i % 11 != 0).then_some(i % 3 == 0)));
    let noise =
        FixedSizeBinaryArray::try_from_iter((0..ROWS).map(|_| rng.random::<[u8; 32]>())).unwrap();

    let columns: Vec<ArrayRef> = vec![
        Arc::new(dict),
        Arc::new(plain),
        Arc::new(nullable),
        Arc::new(list.finish()),
        Arc::new(bytes),
        Arc::new(bools),
        Arc::new(noise),
    ];
    let batch = RecordBatch::try_new(schema(), columns).unwrap();
    vec![batch.slice(0, 10_000), batch.slice(10_000, ROWS - 10_000)]
}

fn props(codec: Compression, version: DataPageVersion, checksum: bool) -> WriteOptions {
    let mut opts = WriteOptions::new()
        .with_compression(codec)
        .with_data_page_version(version)
        .with_data_page_rows(4000)
        .with_column(
            "plain",
            ColumnOptions::new()
                .with_dictionary_page_bytes(4096)
                .with_encoding(NativeEncoding::PLAIN),
        )
        .with_column(
            "noise",
            ColumnOptions::new()
                .with_dictionary(false)
                .with_encoding(NativeEncoding::PLAIN),
        );

    if checksum {
        opts = opts.with_page_checksums(true);
    }

    opts
}

fn write(batches: &[RecordBatch], props: WriteOptions) -> Bytes {
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, schema(), props).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }

    writer.finish().unwrap();
    Bytes::from(out)
}

/// The stored pages of every column chunk of `file`, by column.
fn chunks(file: &Bytes) -> Vec<(String, Vec<RawPage>)> {
    let metadata = invariants::read_metadata(file);
    metadata
        .row_groups()
        .iter()
        .flat_map(|rg| rg.columns())
        .map(|col| {
            let pages = raw::chunk_pages(file, col).unwrap();
            (col.column_path().string(), pages)
        })
        .collect()
}

fn codecs() -> Vec<Compression> {
    #[cfg_attr(
        not(any(
            feature = "snap",
            feature = "zstd",
            feature = "flate2-zlib-rs",
            feature = "flate2-rust_backend"
        )),
        expect(unused_mut, reason = "optional codecs are feature-gated")
    )]
    let mut out = vec![Compression::UNCOMPRESSED];
    #[cfg(feature = "snap")]
    out.push(Compression::SNAPPY);
    #[cfg(feature = "zstd")]
    out.push(Compression::ZSTD(ZstdLevel::default()));
    #[cfg(any(feature = "flate2-zlib-rs", feature = "flate2-rust_backend"))]
    out.push(Compression::GZIP(GzipLevel::default()));
    out
}

#[test]
fn checksums_verify_and_cover_the_stored_body() {
    let batches = batches();
    let expected = concat(&schema(), &batches);

    for codec in codecs() {
        for version in VERSIONS {
            let ctx = format!("{codec} {version:?}");
            let file = write(&batches, props(codec, version, true));

            // `parquet`'s reader verifies every page checksum.
            let (data, _) = read(&file);
            assert_eq!(data, expected, "{ctx}");

            let reader = SerializedFileReader::new(file.clone()).unwrap();
            let v2 = version == DataPageVersion::V2;
            let compressed = codec != Compression::UNCOMPRESSED;
            let (mut kept_uncompressed, mut v2_compressed) = (0, 0);
            for (c, (path, pages)) in chunks(&file).into_iter().enumerate() {
                let ctx = format!("{ctx} {path}");
                let decoded = invariants::pages(&reader, 0, c);
                assert_eq!(decoded.len(), pages.len(), "{ctx}");

                for (i, p) in pages.iter().enumerate() {
                    // The body after the header, as stored: v1 levels and
                    // values, v2 levels and then values, compressed or not.
                    assert_eq!(p.body.len(), p.compressed, "{ctx} page {i}");
                    let crc = p.crc.map(|c| c as u32);
                    assert_eq!(crc, Some(crc32(&p.body)), "{ctx} page {i}");
                    let expected_type = match (i, v2) {
                        (0, _) if decoded[0].page_type == PageType::DICTIONARY_PAGE => {
                            raw::DICTIONARY_PAGE
                        }
                        (_, false) => raw::DATA_PAGE,
                        (_, true) => raw::DATA_PAGE_V2,
                    };
                    assert_eq!(p.page_type, expected_type, "{ctx} page {i}");

                    if let Some(h) = p.v2
                        && compressed
                    {
                        match h.is_compressed {
                            true => v2_compressed += 1,
                            false => kept_uncompressed += 1,
                        }
                    }
                }

                let has_dictionary = decoded[0].page_type == PageType::DICTIONARY_PAGE;
                let data_encodings: Vec<_> = decoded
                    .iter()
                    .filter(|p| p.page_type != PageType::DICTIONARY_PAGE)
                    .map(|p| p.encoding)
                    .collect();
                match path.as_str() {
                    "dict" => {
                        assert!(has_dictionary, "{ctx}");
                        assert!(
                            data_encodings
                                .iter()
                                .all(|e| *e == Encoding::RLE_DICTIONARY),
                            "{ctx}: {data_encodings:?}"
                        );
                    }
                    "plain" => {
                        assert!(has_dictionary, "{ctx}");
                        assert!(
                            data_encodings.contains(&Encoding::RLE_DICTIONARY)
                                && data_encodings.contains(&Encoding::PLAIN),
                            "{ctx}: {data_encodings:?}"
                        );
                    }
                    "noise" => assert!(!has_dictionary, "{ctx}"),
                    _ => {}
                }
            }

            if v2 && compressed {
                assert!(kept_uncompressed > 0, "{ctx}: no v2 page kept uncompressed");
                assert!(v2_compressed > 0, "{ctx}: no v2 page compressed");
            }
        }
    }
}

#[test]
fn without_checksums_headers_have_no_crc() {
    let batches = batches();
    for codec in codecs() {
        for version in VERSIONS {
            let explicit = props(codec, version, false).with_page_checksums(false);
            let default = props(codec, version, false);
            assert!(!default.page_checksums());
            let file = write(&batches, default);
            assert!(file == write(&batches, explicit), "{codec} {version:?}");

            for (path, pages) in chunks(&file) {
                assert!(
                    pages.iter().all(|p| p.crc.is_none()),
                    "{codec} {version:?} {path}"
                );
            }
        }
    }
}

/// Checksums change nothing but the headers: the bodies are stored alike,
/// and only the CRC field is added to each header.
#[test]
fn checksums_change_only_the_headers() {
    let batches = batches();
    for codec in codecs() {
        for version in VERSIONS {
            let with = chunks(&write(&batches, props(codec, version, true)));
            let without = chunks(&write(&batches, props(codec, version, false)));
            assert_eq!(with.len(), without.len());

            for ((path, a), (_, b)) in with.iter().zip(&without) {
                let ctx = format!("{codec} {version:?} {path}");
                assert_eq!(a.len(), b.len(), "{ctx}");
                for (x, y) in a.iter().zip(b) {
                    assert!(x.body == y.body, "{ctx}");
                    assert_eq!(
                        (x.page_type, x.uncompressed, x.v2),
                        (y.page_type, y.uncompressed, y.v2),
                        "{ctx}"
                    );
                    assert!(x.header_len > y.header_len, "{ctx}");
                }
            }
        }
    }
}

/// The first page of the column `name` of `file` whose type is `page_type`.
fn first_page(file: &Bytes, name: &str, page_type: i32) -> RawPage {
    chunks(file)
        .into_iter()
        .find(|(path, _)| path == name)
        .unwrap()
        .1
        .into_iter()
        .find(|p| p.page_type == page_type)
        .unwrap()
}

/// `file` with the byte in the middle of the body of `page` flipped.
fn corrupt(file: &Bytes, page: &RawPage) -> Bytes {
    let mut bytes = file.to_vec();
    let at = page.offset as usize + page.header_len + page.compressed / 2;
    bytes[at] ^= 0x01;
    Bytes::from(bytes)
}

#[test]
fn a_flipped_body_byte_fails_the_checksum() {
    let batches = batches();
    let expected = concat(&schema(), &batches);

    for codec in [Compression::UNCOMPRESSED, Compression::SNAPPY] {
        for version in VERSIONS {
            let ctx = format!("{codec} {version:?}");
            let data_page = match version {
                DataPageVersion::V1 => raw::DATA_PAGE,
                DataPageVersion::V2 => raw::DATA_PAGE_V2,
            };

            for (name, page_type) in [("noise", data_page), ("dict", raw::DICTIONARY_PAGE)] {
                let ctx = format!("{ctx} {name}");
                let with = write(&batches, props(codec, version, true));
                let broken = corrupt(&with, &first_page(&with, name, page_type));
                let err = try_read(&broken, None).unwrap_err();
                assert!(err.contains("Page CRC checksum mismatch"), "{ctx}: {err}");

                if codec == Compression::UNCOMPRESSED && name == "noise" {
                    // Without a checksum the same flip reads back as other
                    // data: the error above comes from the checksum alone.
                    let without = write(&batches, props(codec, version, false));
                    let broken = corrupt(&without, &first_page(&without, name, page_type));
                    let (data, _) = read(&broken);
                    assert_ne!(data, expected, "{ctx}");
                }
            }
        }
    }
}
