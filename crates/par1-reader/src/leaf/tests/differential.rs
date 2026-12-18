//! The reader against the arrow-rs reader, on single-column files of the
//! arrow-rs writer and of the par1 writer.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::page_header::{PageHeaderOptions, decode_page_header};
use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::file::properties::{WriterProperties, WriterVersion};
use rand::prelude::*;

use super::generate::{Settings, array, arrow_rs_types, other_encodings, par1_types, physical_of};
use super::{
    ChunkOptions, byte_limited_reader, chunks, compare_file, compare_reader, drain, reference,
};

pub(super) fn arrow_rs_codec(name: &str) -> Compression {
    match name {
        "uncompressed" => Compression::UNCOMPRESSED,
        "snappy" => Compression::SNAPPY,
        "gzip" => Compression::GZIP(GzipLevel::default()),
        "lz4" => Compression::LZ4,
        "lz4_raw" => Compression::LZ4_RAW,
        "zstd" => Compression::ZSTD(ZstdLevel::default()),
        "brotli" => Compression::BROTLI(BrotliLevel::default()),
        other => panic!("codec {other}"),
    }
}

fn par1_codec(name: &str) -> par1_arrow::writer::Compression {
    use par1_arrow::writer::Compression as C;
    match name {
        "uncompressed" => C::UNCOMPRESSED,
        "snappy" => C::SNAPPY,
        "gzip" => C::GZIP(Default::default()),
        "lz4" => C::LZ4,
        "lz4_raw" => C::LZ4_RAW,
        "zstd" => C::ZSTD(Default::default()),
        "brotli" => C::BROTLI(Default::default()),
        other => panic!("codec {other}"),
    }
}

/// `array` as the column of a batch, required if `required` and it has no
/// nulls.
fn batch(array: ArrayRef, required: bool) -> RecordBatch {
    let nullable = !required || array.logical_null_count() > 0;
    let field = Field::new("c", array.data_type().clone(), nullable);
    RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![array]).unwrap()
}

/// `array` written by the arrow-rs writer with `s`, in batches of random
/// sizes.
pub(super) fn write_arrow_rs(array: &ArrayRef, s: &Settings, rng: &mut StdRng) -> Bytes {
    let boolean = array.data_type() == &DataType::Boolean;
    let props = WriterProperties::builder()
        .set_writer_version(match s.v2 {
            true => WriterVersion::PARQUET_2_0,
            false => WriterVersion::PARQUET_1_0,
        })
        .set_dictionary_enabled(s.dictionary)
        .set_dictionary_page_size_limit(s.dictionary_page_size)
        .set_data_page_size_limit(s.data_page_size)
        .set_data_page_row_count_limit(s.page_rows)
        .set_write_batch_size(s.write_batch)
        .set_max_row_group_row_count(Some(s.row_group_rows))
        .set_compression(arrow_rs_codec(s.codec))
        // Not the DELTA encodings that v2 falls back to by default, unless
        // the settings say so
        .set_encoding(match (s.encoding, boolean && s.rle_booleans) {
            (Some(encoding), _) => encoding,
            (None, true) => Encoding::RLE,
            (None, false) => Encoding::PLAIN,
        })
        .build();
    let batch = batch(Arc::clone(array), s.required);
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    let mut at = 0;
    while at < batch.num_rows() {
        let n = rng.random_range(1..=batch.num_rows() - at);
        writer.write(&batch.slice(at, n)).unwrap();
        at += n;
    }
    writer.close().unwrap();
    Bytes::from(out)
}

/// `array` written by the par1 writer with `s`, with page checksums.
fn write_par1(array: &ArrayRef, s: &Settings) -> Bytes {
    use par1_arrow::writer::{DataPageVersion as V, Encoding as E, WriteOptions as O};
    let boolean = array.data_type() == &DataType::Boolean;
    let options = O::new()
        .with_data_page_version(match s.v2 {
            true => V::V2,
            false => V::V1,
        })
        .with_dictionary(s.dictionary)
        .with_dictionary_page_bytes(s.dictionary_page_size)
        .with_data_page_bytes(s.data_page_size)
        .with_data_page_rows(s.page_rows)
        .with_max_row_group_rows(Some(s.row_group_rows))
        .with_compression(par1_codec(s.codec))
        .with_encoding(match boolean && s.rle_booleans {
            true => E::RLE,
            false => E::PLAIN,
        })
        .with_page_checksums(true);
    let batch = batch(Arc::clone(array), s.required);
    let mut out = Vec::new();
    let mut writer =
        par1_arrow::writer::ParquetWriter::try_new_with(&mut out, batch.schema(), options)
            .unwrap_or_else(|e| panic!("{}: {e}", array.data_type()));
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    Bytes::from(out)
}

/// A random array of `data_type`: from all values distinct to one, from no
/// nulls to all nulls.
fn random_array(rng: &mut StdRng, data_type: &DataType) -> ArrayRef {
    let len = *[1, 20, 400, 1500].choose(rng).unwrap();
    let null_p = *[0.0, 0.0, 0.05, 0.5, 0.95, 1.0].choose(rng).unwrap();
    let distinct = *[1, 3, 40, len].choose(rng).unwrap();
    array(rng, data_type, len, null_p, distinct)
}

#[test]
fn arrow_rs_files_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(1);
    for data_type in arrow_rs_types() {
        let mut compared = 0;
        for _ in 0..12 {
            let array = random_array(&mut rng, &data_type);
            let settings = Settings::random(&mut rng);
            let file = write_arrow_rs(&array, &settings, &mut rng);
            assert_eq!(reference(&file).data_type(), &data_type, "{settings:?}");
            compared += compare_file(&file, &mut rng, 2, &ChunkOptions::default());
        }
        assert!(compared > 200, "{data_type}: {compared} rows compared");
    }
}

#[test]
fn every_codec_and_page_version() {
    let mut rng = StdRng::seed_from_u64(2);
    let types = [
        DataType::Int32,
        DataType::Utf8View,
        DataType::Boolean,
        DataType::Utf8,
    ];
    for data_type in types {
        for codec in super::generate::CODECS {
            for v2 in [false, true] {
                let array = array(&mut rng, &data_type, 700, 0.2, 50);
                let settings = Settings {
                    v2,
                    codec,
                    page_rows: 64,
                    write_batch: 32,
                    ..Settings::random(&mut rng)
                };
                let file = write_arrow_rs(&array, &settings, &mut rng);
                compare_file(&file, &mut rng, 2, &ChunkOptions::default());
            }
        }
    }
}

#[test]
fn dictionary_overflowing_into_plain() {
    let mut rng = StdRng::seed_from_u64(3);
    for data_type in [
        DataType::Int64,
        DataType::Utf8,
        DataType::BinaryView,
        DataType::FixedSizeBinary(5),
    ] {
        for v2 in [false, true] {
            let array = array(&mut rng, &data_type, 2000, 0.1, 2000);
            let settings = Settings {
                v2,
                dictionary: true,
                dictionary_page_size: 256,
                data_page_size: 512,
                page_rows: 100,
                write_batch: 16,
                row_group_rows: 1 << 20,
                ..Settings::random(&mut rng)
            };
            let file = write_arrow_rs(&array, &settings, &mut rng);
            let encodings: Vec<_> = super::footer(&file).row_groups()[0]
                .column(0)
                .encodings()
                .collect();
            assert!(
                encodings.contains(&par1_format::types::Encoding::PLAIN)
                    && encodings.contains(&par1_format::types::Encoding::RLE_DICTIONARY),
                "{encodings:?}"
            );
            compare_file(&file, &mut rng, 3, &ChunkOptions::default());
        }
    }
}

#[test]
fn par1_files_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(4);
    let verify = ChunkOptions {
        verify_checksums: true,
        ..ChunkOptions::default()
    };
    for data_type in par1_types() {
        for _ in 0..6 {
            let array = random_array(&mut rng, &data_type);
            let settings = Settings::random(&mut rng);
            let file = write_par1(&array, &settings);
            compare_file(&file, &mut rng, 2, &verify);
        }
    }
}

#[test]
fn int96_timestamps() {
    use parquet::data_type::{Int96, Int96Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let mut rng = StdRng::seed_from_u64(5);
    for v2 in [false, true] {
        for dictionary in [false, true] {
            let schema = Arc::new(parse_message_type("message s { optional int96 t; }").unwrap());
            let props = Arc::new(
                WriterProperties::builder()
                    .set_writer_version(match v2 {
                        true => WriterVersion::PARQUET_2_0,
                        false => WriterVersion::PARQUET_1_0,
                    })
                    .set_dictionary_enabled(dictionary)
                    .set_data_page_row_count_limit(30)
                    .set_write_batch_size(10)
                    .build(),
            );
            let mut out = Vec::new();
            let mut writer = SerializedFileWriter::new(&mut out, schema, props).unwrap();
            let mut rg = writer.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            let defs: Vec<i16> = (0..500).map(|_| i16::from(rng.random_bool(0.8))).collect();
            let values: Vec<Int96> = defs
                .iter()
                .filter(|&&d| d == 1)
                .map(|_| {
                    let nanos: u64 = rng.random_range(0..86_400_000_000_000);
                    let day: u32 = rng.random_range(2_400_000..2_500_000);
                    let mut v = Int96::new();
                    v.set_data(nanos as u32, (nanos >> 32) as u32, day);
                    v
                })
                .collect();
            col.typed::<Int96Type>()
                .write_batch(&values, Some(&defs), None)
                .unwrap();
            col.close().unwrap();
            rg.close().unwrap();
            writer.close().unwrap();
            let file = Bytes::from(out);
            compare_file(&file, &mut rng, 3, &ChunkOptions::default());

            // Other units, from the same chunk
            let expected = reference(&file);
            let chunk = &chunks(&file)[0];
            for unit in [
                arrow_schema::TimeUnit::Second,
                arrow_schema::TimeUnit::Millisecond,
                arrow_schema::TimeUnit::Microsecond,
            ] {
                let target = DataType::Timestamp(unit, Some("UTC".into()));
                let got = chunk.reader(&target).unwrap().read(1000).unwrap();
                // arrow-rs, asked for the unit, truncates the same way
                let schema = Arc::new(Schema::new(vec![Field::new("t", target.clone(), true)]));
                let options =
                    parquet::arrow::arrow_reader::ArrowReaderOptions::new().with_schema(schema);
                let theirs = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new_with_options(
                    file.clone(),
                    options,
                )
                .unwrap()
                .with_batch_size(1000)
                .build()
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
                assert_eq!(got.as_ref(), theirs.column(0).as_ref(), "{unit:?}");
                let want = arrow_cast_timestamp(&expected, unit);
                assert_eq!(got.data_type(), &target);
                assert_eq!(got.len(), want.len());
                for (i, w) in want.iter().enumerate() {
                    assert_eq!(got.is_null(i), w.is_none());
                    if let Some(w) = w {
                        assert_eq!(timestamp_value(&got, i), *w);
                    }
                }
            }
        }
    }
}

/// The nanosecond timestamps of `a` in `unit`, rounded toward negative
/// infinity.
fn arrow_cast_timestamp(a: &ArrayRef, unit: arrow_schema::TimeUnit) -> Vec<Option<i64>> {
    let a = a
        .as_any()
        .downcast_ref::<arrow_array::TimestampNanosecondArray>()
        .unwrap();
    let per = match unit {
        arrow_schema::TimeUnit::Second => 1_000_000_000,
        arrow_schema::TimeUnit::Millisecond => 1_000_000,
        arrow_schema::TimeUnit::Microsecond => 1_000,
        arrow_schema::TimeUnit::Nanosecond => 1,
    };
    // The nanoseconds of day are not negative here
    const DAY: i64 = 86_400_000_000_000;
    a.iter()
        .map(|v| v.map(|v| v.div_euclid(DAY) * (DAY / per) + v.rem_euclid(DAY) / per))
        .collect()
}

fn timestamp_value(a: &ArrayRef, i: usize) -> i64 {
    use arrow_array::cast::AsArray;
    use arrow_array::types::*;
    match a.data_type() {
        DataType::Timestamp(arrow_schema::TimeUnit::Second, _) => {
            a.as_primitive::<TimestampSecondType>().value(i)
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            a.as_primitive::<TimestampMillisecondType>().value(i)
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            a.as_primitive::<TimestampMicrosecondType>().value(i)
        }
        _ => a.as_primitive::<TimestampNanosecondType>().value(i),
    }
}

/// The page bodies of a chunk: header position, body start and length.
pub(super) fn page_bodies(data: &[u8]) -> Vec<(usize, usize, usize)> {
    let mut pages = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let (header, len) = decode_page_header(&data[pos..], &PageHeaderOptions::new()).unwrap();
        pages.push((pos, pos + len, header.compressed_size));
        pos += len + header.compressed_size;
    }
    pages
}

#[test]
fn checksums_are_verified() {
    let mut rng = StdRng::seed_from_u64(6);
    for data_type in [DataType::Int32, DataType::Utf8] {
        for codec in ["uncompressed", "zstd"] {
            let array = array(&mut rng, &data_type, 1000, 0.3, 30);
            let settings = Settings {
                codec,
                page_rows: 100,
                ..Settings::random(&mut rng)
            };
            let file = write_par1(&array, &settings);
            let chunk = &chunks(&file)[0];
            let verify = ChunkOptions {
                verify_checksums: true,
                ..ChunkOptions::default()
            };
            let mut reader = chunk
                .reader_with(chunk.data.clone(), &data_type, &verify)
                .unwrap();
            assert_eq!(drain(&mut reader, &mut rng).unwrap(), chunk.rows);

            for (header_at, body, len) in page_bodies(&chunk.data) {
                if len == 0 {
                    continue;
                }
                let mut bad = chunk.data.to_vec();
                bad[body + rng.random_range(0..len)] ^= 1 << rng.random_range(0..8);
                let bad = Bytes::from(bad);

                let mut reader = chunk.reader_with(bad.clone(), &data_type, &verify).unwrap();
                // A skip may pass the page without reading it.
                if let Err(e) = drain(&mut reader, &mut rng) {
                    match e.kind() {
                        par1_format::errors::ParquetErrorKind::ChecksumMismatch {
                            offset, ..
                        } => {
                            assert_eq!(*offset, chunk.meta.file_offset + header_at as u64);
                        }
                        _ => panic!("{e}"),
                    }
                }

                // Read in one go, every page is decoded and fails
                let mut reader = chunk.reader_with(bad.clone(), &data_type, &verify).unwrap();
                let err = reader.read(chunk.rows).unwrap_err();
                assert!(
                    matches!(
                        err.kind(),
                        par1_format::errors::ParquetErrorKind::ChecksumMismatch { .. }
                    ),
                    "{err}"
                );
                // Spent after an error
                assert!(reader.read(1).is_err());

                // Unverified, the corruption is Ok or an error
                let mut reader = chunk
                    .reader_with(bad, &data_type, &ChunkOptions::default())
                    .unwrap();
                let _ = drain(&mut reader, &mut rng);
            }
        }
    }
}

/// Settings for a column in `encoding`, without a dictionary.
fn encoded(encoding: Encoding, rng: &mut StdRng) -> Settings {
    Settings {
        dictionary: false,
        encoding: Some(encoding),
        ..Settings::random(rng)
    }
}

/// Asserts that the data pages of column 0 of `file` are in `encoding`.
fn assert_encoded(file: &Bytes, encoding: Encoding) {
    let footer = super::footer(file);
    let want: par1_format::types::Encoding = format!("{encoding:?}").parse().unwrap();
    for rg in footer.row_groups() {
        let used: Vec<_> = rg.column(0).encodings().collect();
        assert!(used.contains(&want), "{used:?}, not {encoding}");
    }
}

#[test]
fn delta_and_split_pages_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(7);
    for data_type in arrow_rs_types() {
        for &encoding in other_encodings(physical_of(&data_type)) {
            let mut compared = 0;
            for _ in 0..8 {
                let array = random_array(&mut rng, &data_type);
                let settings = encoded(encoding, &mut rng);
                let file = write_arrow_rs(&array, &settings, &mut rng);
                if array.len() > array.null_count() {
                    assert_encoded(&file, encoding);
                }
                assert_eq!(reference(&file).data_type(), &data_type, "{settings:?}");
                compared += compare_file(&file, &mut rng, 2, &ChunkOptions::default());
            }
            assert!(compared > 0, "{data_type} {encoding}: {compared} rows");
        }
    }
}

/// Values that the kernels of the DELTA encodings and BYTE_STREAM_SPLIT
/// treat apart, for a column of `data_type`, `len` of them: constant
/// deltas (bit width 0), arithmetic progressions, the full range of the
/// type (deltas that wrap), runs; for byte arrays long shared prefixes,
/// empty values, and non-ASCII strings whose shared prefix ends inside a
/// character.
fn kernel_cases(rng: &mut StdRng, data_type: &DataType, len: usize) -> Vec<ArrayRef> {
    use arrow_array::*;
    let ints = |rng: &mut StdRng| -> Vec<Vec<i64>> {
        let step: i64 = rng.random_range(-1000..1000);
        let start: i64 = rng.random();
        vec![
            vec![start; len],
            (0..len as i64)
                .map(|i| start.wrapping_add(i * step))
                .collect(),
            (0..len).map(|_| rng.random()).collect(),
            (0..len)
                .map(|i| [i64::MIN, i64::MAX, 0, -1][i % 4])
                .collect(),
            (0..len).map(|i| (i / 37) as i64 * step).collect(),
        ]
    };
    let strings = |rng: &mut StdRng| -> Vec<Vec<String>> {
        let long = "a long prefix shared by every value of the page ".repeat(3);
        vec![
            (0..len).map(|i| format!("{long}{}", i / 3)).collect(),
            (0..len)
                .map(|i| match i % 3 {
                    0 => String::new(),
                    _ => format!("v{}", i % 7),
                })
                .collect(),
            vec![String::new(); len],
            // Shared prefixes that end inside a character
            (0..len)
                .map(|i| {
                    ["xé", "xê", "x漢", "x漣", "x🦀", "x🦁", "x"][(i + rng.random_range(0..2)) % 7]
                        .to_string()
                })
                .collect(),
            (0..len)
                .map(|i| {
                    let mut s = long.clone();
                    s.truncate(rng.random_range(0..long.len()));
                    format!("{s}{}", ["", "é", "漢字"][i % 3])
                })
                .collect(),
        ]
    };
    use DataType as D;
    match data_type {
        D::Int32 => ints(rng)
            .into_iter()
            .map(|v| {
                let narrow = v.into_iter().map(|v| match v {
                    i64::MIN => i32::MIN,
                    i64::MAX => i32::MAX,
                    v => v as i32,
                });
                Arc::new(Int32Array::from_iter_values(narrow)) as ArrayRef
            })
            .collect(),
        D::Int64 => ints(rng)
            .into_iter()
            .map(|v| Arc::new(Int64Array::from(v)) as ArrayRef)
            .collect(),
        D::UInt64 => ints(rng)
            .into_iter()
            .map(|v| {
                Arc::new(UInt64Array::from_iter_values(
                    v.into_iter().map(|v| v as u64),
                )) as ArrayRef
            })
            .collect(),
        D::Float64 => ints(rng)
            .into_iter()
            .map(|v| {
                Arc::new(Float64Array::from_iter_values(
                    v.into_iter().map(|v| v as f64),
                )) as ArrayRef
            })
            .collect(),
        D::Utf8 | D::LargeUtf8 | D::Utf8View => strings(rng)
            .into_iter()
            .map(|v| match data_type {
                D::Utf8 => Arc::new(StringArray::from_iter_values(v)) as ArrayRef,
                D::LargeUtf8 => Arc::new(LargeStringArray::from_iter_values(v)),
                _ => Arc::new(StringViewArray::from_iter_values(v)),
            })
            .collect(),
        D::Binary | D::BinaryView => strings(rng)
            .into_iter()
            .map(|v| match data_type {
                D::Binary => Arc::new(BinaryArray::from_iter_values(v)) as ArrayRef,
                _ => Arc::new(BinaryViewArray::from_iter_values(v)),
            })
            .collect(),
        D::FixedSizeBinary(w) => strings(rng)
            .into_iter()
            .map(|v| {
                let fixed = v.iter().map(|s| {
                    let mut b = s.as_bytes().to_vec();
                    b.resize(*w as usize, b'.');
                    b
                });
                Arc::new(FixedSizeBinaryArray::try_from_iter(fixed).unwrap()) as ArrayRef
            })
            .collect(),
        other => panic!("{other}"),
    }
}

/// `array` with the slots of `nulls` (a density) null.
fn with_nulls(array: &ArrayRef, density: f64, rng: &mut StdRng) -> ArrayRef {
    let valid: Vec<bool> = (0..array.len())
        .map(|_| !rng.random_bool(density))
        .collect();
    let data = array
        .to_data()
        .into_builder()
        .nulls(Some(arrow_buffer::NullBuffer::from(valid)))
        .build()
        .unwrap();
    arrow_array::make_array(data)
}

#[test]
fn delta_and_split_kernel_cases() {
    let mut rng = StdRng::seed_from_u64(14);
    for data_type in [
        DataType::Int32,
        DataType::Int64,
        DataType::UInt64,
        DataType::Float64,
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Binary,
        DataType::BinaryView,
        DataType::FixedSizeBinary(70),
    ] {
        for &encoding in other_encodings(physical_of(&data_type)) {
            for array in kernel_cases(&mut rng, &data_type, 700) {
                for density in [0.0, 0.1, 0.9] {
                    let array = with_nulls(&array, density, &mut rng);
                    for v2 in [false, true] {
                        let settings = Settings {
                            v2,
                            page_rows: *[7, 100, 1000].choose(&mut rng).unwrap(),
                            data_page_size: 1 << 20,
                            required: density == 0.0,
                            ..encoded(encoding, &mut rng)
                        };
                        let file = write_arrow_rs(&array, &settings, &mut rng);
                        assert_encoded(&file, encoding);
                        compare_file(&file, &mut rng, 2, &ChunkOptions::default());
                    }
                }
            }
        }
    }
}

#[test]
fn dictionary_overflowing_into_delta_and_split() {
    let mut rng = StdRng::seed_from_u64(15);
    for data_type in [
        DataType::Int32,
        DataType::Int64,
        DataType::Float32,
        DataType::Utf8,
        DataType::Utf8View,
        DataType::LargeBinary,
        DataType::FixedSizeBinary(5),
        DataType::Decimal128(30, 2),
    ] {
        for &encoding in other_encodings(physical_of(&data_type)) {
            for v2 in [false, true] {
                let array = array(&mut rng, &data_type, 2000, 0.1, 2000);
                let settings = Settings {
                    v2,
                    dictionary: true,
                    dictionary_page_size: 256,
                    data_page_size: 512,
                    page_rows: 100,
                    write_batch: 16,
                    row_group_rows: 1 << 20,
                    encoding: Some(encoding),
                    ..Settings::random(&mut rng)
                };
                let file = write_arrow_rs(&array, &settings, &mut rng);
                assert_encoded(&file, encoding);
                assert_encoded(&file, Encoding::RLE_DICTIONARY);
                compare_file(&file, &mut rng, 3, &ChunkOptions::default());
            }
        }
    }
}

/// The arrays one after the other.
fn concat(arrays: &[ArrayRef]) -> ArrayRef {
    let data: Vec<arrow_data::ArrayData> = arrays.iter().map(|a| a.to_data()).collect();
    let len = arrays.iter().map(|a| a.len()).sum();
    let mut m = arrow_data::transform::MutableArrayData::new(data.iter().collect(), false, len);
    for (i, a) in arrays.iter().enumerate() {
        m.try_extend(i, 0, a.len()).unwrap();
    }
    arrow_array::make_array(m.freeze())
}

#[test]
fn every_encoding_in_one_chunk() {
    // The pages of chunks of one column in different encodings, back to
    // back in one chunk: dictionary pages (first, with their dictionary),
    // then PLAIN pages and pages of each other encoding, of either version
    let mut rng = StdRng::seed_from_u64(16);
    for data_type in [
        DataType::Int32,
        DataType::Int64,
        DataType::Float64,
        DataType::Utf8,
        DataType::BinaryView,
        DataType::LargeUtf8,
        DataType::FixedSizeBinary(3),
        DataType::Decimal128(30, 2),
        DataType::Decimal32(7, 2),
    ] {
        for codec in ["uncompressed", "zstd"] {
            let mut encodings = vec![None, Some(Encoding::PLAIN)];
            encodings.extend(
                other_encodings(physical_of(&data_type))
                    .iter()
                    .map(|&e| Some(e)),
            );
            encodings.extend(
                other_encodings(physical_of(&data_type))
                    .iter()
                    .map(|&e| Some(e)),
            );
            encodings[1..].shuffle(&mut rng);
            let mut parts = Vec::new();
            let mut arrays = Vec::new();
            for (i, encoding) in encodings.into_iter().enumerate() {
                let array = array(&mut rng, &data_type, 300, 0.2, 30);
                let settings = Settings {
                    dictionary: i == 0,
                    encoding: encoding.or(Some(Encoding::PLAIN)),
                    codec,
                    page_rows: 50,
                    row_group_rows: 1 << 20,
                    required: false,
                    ..Settings::random(&mut rng)
                };
                let file = write_arrow_rs(&array, &settings, &mut rng);
                arrays.push(reference(&file));
                parts.push(chunks(&file).remove(0));
            }
            let rows: usize = parts.iter().map(|c| c.rows).sum();
            let data: Vec<u8> = parts.iter().flat_map(|c| c.data.to_vec()).collect();
            let chunk = super::TestChunk {
                data: Bytes::from(data),
                column: Arc::clone(&parts[0].column),
                meta: super::ChunkDecodeInfo {
                    num_values: rows as u64,
                    num_rows: rows as u64,
                    ..parts[0].meta.clone()
                },
                rows,
            };
            let expected = concat(&arrays);
            for _ in 0..4 {
                super::compare_chunk(&chunk, &expected, 0, &mut rng, &ChunkOptions::default());
            }
        }
    }
}

#[test]
fn delta_batches_cut_by_their_bytes() {
    let mut rng = StdRng::seed_from_u64(17);
    for data_type in [
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Binary,
        DataType::LargeBinary,
        DataType::FixedSizeBinary(5),
        DataType::Utf8View,
        DataType::BinaryView,
    ] {
        for &encoding in other_encodings(physical_of(&data_type)) {
            for _ in 0..6 {
                let array = random_array(&mut rng, &data_type);
                let file = write_arrow_rs(&array, &encoded(encoding, &mut rng), &mut rng);
                let expected = reference(&file);
                let mut at = 0;
                for chunk in chunks(&file) {
                    let max_bytes = *[0, 1, 30, 200, 2000].choose(&mut rng).unwrap();
                    let reader = byte_limited_reader(&chunk, &data_type, max_bytes);
                    compare_reader(reader, chunk.rows, &expected, at, &mut rng, false);
                    at += chunk.rows;
                }
            }
        }
    }
}

#[test]
fn targets_the_column_cannot_be_read_as() {
    let mut rng = StdRng::seed_from_u64(8);
    let array = array(&mut rng, &DataType::Int32, 10, 0.0, 10);
    let file = write_arrow_rs(&array, &Settings::random(&mut rng), &mut rng);
    let chunk = &chunks(&file)[0];
    for target in [DataType::Utf8, DataType::Float64, DataType::Boolean] {
        let err = chunk.reader(&target).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::General(_)
            ),
            "{err}"
        );
    }
    // A dictionary of values the column cannot be read as either
    let dictionary = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let err = chunk.reader(&dictionary).unwrap_err();
    assert!(
        matches!(
            err.kind(),
            par1_format::errors::ParquetErrorKind::General(_)
        ),
        "{err}"
    );
}

#[test]
fn batches_cut_by_their_bytes() {
    let mut rng = StdRng::seed_from_u64(9);
    for data_type in [
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Binary,
        DataType::LargeBinary,
        DataType::FixedSizeBinary(5),
        DataType::Utf8View,
        DataType::BinaryView,
    ] {
        for _ in 0..12 {
            let array = random_array(&mut rng, &data_type);
            let settings = Settings::random(&mut rng);
            let file = write_arrow_rs(&array, &settings, &mut rng);
            let expected = reference(&file);
            let mut at = 0;
            for chunk in chunks(&file) {
                let max_bytes = *[0, 1, 30, 200, 2000].choose(&mut rng).unwrap();
                let reader = byte_limited_reader(&chunk, &data_type, max_bytes);
                compare_reader(reader, chunk.rows, &expected, at, &mut rng, false);
                at += chunk.rows;
            }
        }
    }
}

#[test]
fn views_point_into_the_pages() {
    let mut rng = StdRng::seed_from_u64(12);
    for codec in ["uncompressed", "snappy"] {
        for dictionary in [false, true] {
            let values: ArrayRef = Arc::new(arrow_array::StringViewArray::from_iter_values(
                (0..300).map(|i| format!("a value longer than twelve bytes {}", i % 7)),
            ));
            // v1: a v2 page may keep its values uncompressed
            let settings = Settings {
                v2: false,
                codec,
                dictionary,
                dictionary_page_size: 1 << 20,
                data_page_size: 1 << 20,
                page_rows: 20_000,
                row_group_rows: 1 << 20,
                ..Settings::random(&mut rng)
            };
            let file = write_arrow_rs(&values, &settings, &mut rng);
            let chunk = &chunks(&file)[0];
            let got = chunk
                .reader(&DataType::Utf8View)
                .unwrap()
                .read(300)
                .unwrap();
            let got = got
                .as_any()
                .downcast_ref::<arrow_array::StringViewArray>()
                .unwrap();
            assert_eq!(
                got,
                values
                    .as_any()
                    .downcast_ref::<arrow_array::StringViewArray>()
                    .unwrap()
            );
            let chunk_range = chunk.data.as_ptr_range();
            for buffer in got.data_buffers().iter() {
                let inside = chunk_range.contains(&buffer.as_ptr());
                // An uncompressed page is a slice of the chunk, not a copy
                assert_eq!(inside, codec == "uncompressed", "{codec} {dictionary}");
            }
            // A dictionary page, or a page of PLAIN values: one buffer
            assert_eq!(got.data_buffers().len(), 1);
        }
    }
}

#[test]
fn skipped_pages_are_not_decompressed() {
    let mut rng = StdRng::seed_from_u64(13);
    for v2 in [false, true] {
        let values = array(&mut rng, &DataType::Int64, 1000, 0.2, 1000);
        let settings = Settings {
            v2,
            codec: "zstd",
            dictionary: false,
            page_rows: 100,
            write_batch: 100,
            row_group_rows: 1 << 20,
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&values, &settings, &mut rng);
        let chunk = &chunks(&file)[0];
        let pages = page_bodies(&chunk.data);
        assert_eq!(pages.len(), 10);
        // Destroy the body of the second page
        let mut bad = chunk.data.to_vec();
        let (_, body, len) = pages[1];
        bad[body..body + len].fill(0xff);
        let bad = Bytes::from(bad);
        let expected = reference(&file);

        let mut r = chunk
            .reader_with(bad.clone(), &DataType::Int64, &ChunkOptions::default())
            .unwrap();
        assert_eq!(
            r.read(100).unwrap().as_ref(),
            expected.slice(0, 100).as_ref()
        );
        assert_eq!(r.skip(150).unwrap(), 150);
        assert_eq!(
            r.read(50).unwrap().as_ref(),
            expected.slice(250, 50).as_ref()
        );

        // A read of the page fails
        let mut r = chunk
            .reader_with(bad, &DataType::Int64, &ChunkOptions::default())
            .unwrap();
        assert_eq!(r.skip(100).unwrap(), 100);
        assert!(r.read(1).is_err());
    }
}
