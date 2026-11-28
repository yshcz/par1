//! Malformed, corrupted and hostile column chunks: every read is `Ok` or
//! `Err`, never a panic, and allocates no more than the batch needs.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Array, ArrayRef};
use arrow_schema::DataType;
use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, write_data_page_v1_header,
    write_data_page_v2_header, write_dictionary_page_header,
};
use par1_format::schema::{ColumnDescriptor, ColumnPath, PrimitiveType};
use par1_format::types::{CompressionCodec, Encoding, Repetition, Type as PhysicalType};
use parquet::file::properties::{WriterProperties, WriterVersion};
use rand::prelude::*;

use super::generate::{CODECS, array};
use super::{ChunkMeta, ChunkOptions, ColumnChunkReader, chunks, drain};

fn column(physical: PhysicalType, max_def: i16, max_rep: i16) -> ColumnDescriptor {
    let repetition = match max_def {
        0 => Repetition::REQUIRED,
        _ => Repetition::OPTIONAL,
    };
    let mut builder = PrimitiveType::builder("c", physical).with_repetition(repetition);
    if physical == PhysicalType::FIXED_LEN_BYTE_ARRAY {
        builder = builder.with_length(4);
    }
    ColumnDescriptor::new(
        Arc::new(builder.build().unwrap()),
        max_def,
        max_rep,
        ColumnPath::from("c"),
    )
}

fn meta(num_values: u64, codec: CompressionCodec) -> ChunkMeta {
    ChunkMeta {
        codec,
        num_values,
        max_page_size: 1 << 20,
        file_offset: 1000,
    }
}

fn reader(
    chunk: Vec<u8>,
    column: &ColumnDescriptor,
    meta: &ChunkMeta,
    target: &DataType,
) -> Result<ColumnChunkReader> {
    ColumnChunkReader::try_new(
        Bytes::from(chunk),
        column,
        meta,
        target,
        &ChunkOptions::default(),
    )
}

fn v1(num_values: u32, encoding: Encoding, body: &[u8], uncompressed: usize) -> Vec<u8> {
    let mut out = Vec::new();
    write_data_page_v1_header(
        &mut out,
        &DataPageV1Header {
            uncompressed_size: uncompressed,
            compressed_size: body.len(),
            crc: None,
            num_values,
            encoding,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    out.extend_from_slice(body);
    out
}

fn plain_v1(num_values: u32, encoding: Encoding, body: &[u8]) -> Vec<u8> {
    v1(num_values, encoding, body, body.len())
}

fn dictionary(num_values: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    write_dictionary_page_header(
        &mut out,
        &DictionaryPageHeader {
            uncompressed_size: body.len(),
            compressed_size: body.len(),
            crc: None,
            num_values,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        },
    )
    .unwrap();
    out.extend_from_slice(body);
    out
}

fn uleb(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

/// An RLE run of `count` copies of a value of at most 8 bits.
fn rle_run(count: u64, value: u8) -> Vec<u8> {
    let mut out = uleb(count << 1);
    out.push(value);
    out
}

/// Data Page v1 levels: their length, then the runs.
fn v1_levels(runs: &[u8]) -> Vec<u8> {
    let mut out = (runs.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(runs);
    out
}

fn int32s(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn plain_pages_by_hand() {
    // The baseline the hostile cases change: two pages, one of them with
    // nulls
    let required = column(PhysicalType::INT32, 0, 0);
    let mut chunk = plain_v1(3, Encoding::PLAIN, &int32s(&[1, 2, 3]));
    chunk.extend(plain_v1(2, Encoding::PLAIN, &int32s(&[4, 5])));
    let mut r = reader(
        chunk,
        &required,
        &meta(5, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    let a = r.read(4).unwrap();
    assert_eq!(a.as_primitive::<Int32Type>().values(), &[1, 2, 3, 4]);
    assert_eq!(r.read(4).unwrap().len(), 1);

    let optional = column(PhysicalType::INT32, 1, 0);
    let mut body = v1_levels(&[rle_run(2, 1), rle_run(3, 0), rle_run(1, 1)].concat());
    body.extend(int32s(&[7, 8, 9]));
    let mut r = reader(
        plain_v1(6, Encoding::PLAIN, &body),
        &optional,
        &meta(6, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    let a = r.read(10).unwrap();
    let a = a.as_primitive::<Int32Type>();
    let got: Vec<Option<i32>> = a.iter().collect();
    assert_eq!(got, [Some(7), Some(8), None, None, None, Some(9)]);
}

#[test]
fn values_beyond_the_footer() {
    let required = column(PhysicalType::INT32, 0, 0);
    let mut chunk = plain_v1(10, Encoding::PLAIN, &int32s(&[0; 10]));
    chunk.extend(plain_v1(10, Encoding::PLAIN, &int32s(&[0; 10])));

    // More values in the pages than the footer says
    let mut r = reader(
        chunk.clone(),
        &required,
        &meta(15, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    assert_eq!(r.read(10).unwrap().len(), 10);
    let err = r.read(10).unwrap_err();
    assert!(err.to_string().contains("more than"), "{err}");

    // Fewer
    let mut r = reader(
        chunk.clone(),
        &required,
        &meta(30, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    assert_eq!(r.read(20).unwrap().len(), 20);
    assert!(matches!(r.read(10), Err(ParquetError::EOF(_))));
    let mut r = reader(
        chunk,
        &required,
        &meta(30, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    assert!(r.skip(30).is_err());
}

#[test]
fn huge_claims_allocate_nothing() {
    let required = column(PhysicalType::INT32, 0, 0);
    let optional = column(PhysicalType::INT32, 1, 0);
    let int32 = DataType::Int32;

    // A page of 2^31 - 1 values in 8 bytes
    let chunk = plain_v1(i32::MAX as u32, Encoding::PLAIN, &int32s(&[1, 2]));
    let mut r = reader(
        chunk.clone(),
        &required,
        &meta(1 << 40, CompressionCodec::UNCOMPRESSED),
        &int32,
    )
    .unwrap();
    assert!(r.read(1000).is_err());
    let mut r = reader(
        chunk,
        &required,
        &meta(1 << 40, CompressionCodec::UNCOMPRESSED),
        &int32,
    )
    .unwrap();
    assert!(r.skip(1000).is_err());

    // 2^31 - 1 nulls in a run of a few bytes: reads are bounded by the
    // batch, skips cost one run
    let body = v1_levels(&rle_run(i32::MAX as u64, 0));
    let chunk = plain_v1(i32::MAX as u32, Encoding::PLAIN, &body);
    let mut r = reader(
        chunk,
        &optional,
        &meta(i32::MAX as u64, CompressionCodec::UNCOMPRESSED),
        &int32,
    )
    .unwrap();
    let a = r.read(1000).unwrap();
    assert_eq!((a.len(), a.null_count()), (1000, 1000));
    assert_eq!(r.skip(usize::MAX).unwrap(), i32::MAX as usize - 1000);
    assert_eq!(r.read(1).unwrap().len(), 0);

    // An uncompressed size beyond the bound of the chunk, and beyond what
    // the input can hold
    let snappy = CompressionCodec::SNAPPY;
    for size in [i32::MAX as usize, (1 << 20) + 1, 1 << 19] {
        let chunk = v1(
            10,
            Encoding::PLAIN,
            &[0x80, 0x80, 0x80, 0x04, 0, 0, 0, 0],
            size,
        );
        let mut r = reader(chunk, &required, &meta(10, snappy), &int32).unwrap();
        assert!(r.read(10).is_err());
    }

    // A page that claims more bytes than the chunk has
    let mut chunk = plain_v1(2, Encoding::PLAIN, &int32s(&[1, 2]));
    chunk.truncate(chunk.len() - 1);
    let mut r = reader(
        chunk,
        &required,
        &meta(2, CompressionCodec::UNCOMPRESSED),
        &int32,
    )
    .unwrap();
    assert!(matches!(r.read(2), Err(ParquetError::EOF(_))));
}

#[test]
fn pages_without_values_end() {
    // Many empty pages, then the end of the chunk before the footer's count
    let required = column(PhysicalType::INT32, 0, 0);
    let chunk: Vec<u8> = (0..1000)
        .flat_map(|_| plain_v1(0, Encoding::PLAIN, &[]))
        .collect();
    let mut r = reader(
        chunk.clone(),
        &required,
        &meta(5, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    assert!(matches!(r.read(5), Err(ParquetError::EOF(_))));
    let mut r = reader(
        chunk,
        &required,
        &meta(5, CompressionCodec::UNCOMPRESSED),
        &DataType::Null,
    )
    .unwrap();
    assert!(matches!(r.read(5), Err(ParquetError::EOF(_))));
}

#[test]
fn dictionary_indices_out_of_range() {
    let optional = column(PhysicalType::INT32, 1, 0);
    let mut chunk = dictionary(2, &int32s(&[10, 20]));
    let mut body = v1_levels(&rle_run(4, 1));
    body.push(4);
    body.extend(rle_run(2, 1));
    body.extend(rle_run(2, 9));
    chunk.extend(plain_v1(4, Encoding::RLE_DICTIONARY, &body));

    for target in [DataType::Int32, DataType::Int64, DataType::Decimal128(9, 0)] {
        let mut r = reader(
            chunk.clone(),
            &optional,
            &meta(4, CompressionCodec::UNCOMPRESSED),
            &target,
        )
        .unwrap();
        assert!(r.read(4).is_err());
        let mut r = reader(
            chunk.clone(),
            &optional,
            &meta(4, CompressionCodec::UNCOMPRESSED),
            &target,
        )
        .unwrap();
        assert_eq!(r.read(2).unwrap().len(), 2);
        assert!(r.read(2).is_err());
    }

    // The same for byte arrays and fixed-size binaries
    let strings = column(PhysicalType::BYTE_ARRAY, 1, 0);
    let mut values = Vec::new();
    for s in ["a", "bcdefghijklmnopq"] {
        values.extend((s.len() as u32).to_le_bytes());
        values.extend(s.as_bytes());
    }
    let mut chunk = dictionary(2, &values);
    chunk.extend(plain_v1(4, Encoding::PLAIN_DICTIONARY, &body));
    for target in [DataType::Utf8, DataType::LargeBinary, DataType::Utf8View] {
        let mut r = reader(
            chunk.clone(),
            &strings,
            &meta(4, CompressionCodec::UNCOMPRESSED),
            &target,
        )
        .unwrap();
        assert_eq!(r.read(2).unwrap().len(), 2);
        assert!(r.read(2).is_err());
    }
    let fixed = column(PhysicalType::FIXED_LEN_BYTE_ARRAY, 1, 0);
    let mut chunk = dictionary(2, b"abcdefgh");
    chunk.extend(plain_v1(4, Encoding::RLE_DICTIONARY, &body));
    let mut r = reader(
        chunk,
        &fixed,
        &meta(4, CompressionCodec::UNCOMPRESSED),
        &DataType::FixedSizeBinary(4),
    )
    .unwrap();
    assert!(r.read(4).is_err());
}

#[test]
fn invalid_page_sequences() {
    let required = column(PhysicalType::INT32, 0, 0);
    let int32 = DataType::Int32;
    let page = plain_v1(1, Encoding::PLAIN, &int32s(&[1]));
    let dict = dictionary(1, &int32s(&[5]));
    let none = CompressionCodec::UNCOMPRESSED;

    // A dictionary page after a data page, two dictionary pages, indices
    // without a dictionary
    for chunk in [
        [page.clone(), dict.clone(), page.clone()].concat(),
        [dict.clone(), dict.clone(), page.clone()].concat(),
        plain_v1(1, Encoding::RLE_DICTIONARY, &[1, 2, 0]),
    ] {
        let mut r = reader(chunk, &required, &meta(2, none), &int32).unwrap();
        assert!(drain(&mut r, &mut StdRng::seed_from_u64(0)).is_err());
    }

    // Encodings
    for (encoding, nyi) in [
        (Encoding::DELTA_BINARY_PACKED, true),
        (Encoding::BYTE_STREAM_SPLIT, true),
        (Encoding::DELTA_LENGTH_BYTE_ARRAY, true),
        (Encoding::RLE, false),
    ] {
        let mut r = reader(
            plain_v1(1, encoding, &[0; 8]),
            &required,
            &meta(1, none),
            &int32,
        )
        .unwrap();
        let err = r.read(1).unwrap_err();
        assert_eq!(matches!(err, ParquetError::NYI(_)), nyi, "{err}");
    }

    // A boolean dictionary
    let boolean = column(PhysicalType::BOOLEAN, 0, 0);
    let chunk = [
        dictionary(1, &[1]),
        plain_v1(1, Encoding::RLE_DICTIONARY, &[1, 2, 0]),
    ]
    .concat();
    let mut r = reader(chunk, &boolean, &meta(1, none), &DataType::Boolean).unwrap();
    assert!(r.read(1).is_err());

    // Nested columns
    for (def, rep) in [(2, 0), (1, 1), (3, 1)] {
        let err = reader(
            page.clone(),
            &column(PhysicalType::INT32, def, rep),
            &meta(1, none),
            &int32,
        )
        .unwrap_err();
        assert!(matches!(err, ParquetError::NYI(_)), "{err}");
    }

    // A v2 page whose rows are not its values
    let mut chunk = Vec::new();
    write_data_page_v2_header(
        &mut chunk,
        &DataPageV2Header {
            uncompressed_size: 4,
            compressed_size: 4,
            crc: None,
            num_values: 1,
            num_nulls: 0,
            num_rows: 2,
            encoding: Encoding::PLAIN,
            def_levels_byte_len: 0,
            rep_levels_byte_len: 0,
            is_compressed: false,
            statistics: None,
        },
    )
    .unwrap();
    chunk.extend(int32s(&[1]));
    let mut r = reader(chunk, &required, &meta(1, none), &int32).unwrap();
    assert!(r.read(1).is_err());
}

#[test]
fn uncompressed_values_of_a_compressed_v2_chunk() {
    let optional = column(PhysicalType::INT32, 1, 0);
    let levels = rle_run(3, 1);
    let values = int32s(&[1, 2, 3]);
    let mut chunk = Vec::new();
    write_data_page_v2_header(
        &mut chunk,
        &DataPageV2Header {
            uncompressed_size: levels.len() + values.len(),
            compressed_size: levels.len() + values.len(),
            crc: None,
            num_values: 3,
            num_nulls: 0,
            num_rows: 3,
            encoding: Encoding::PLAIN,
            def_levels_byte_len: levels.len() as u32,
            rep_levels_byte_len: 0,
            is_compressed: false,
            statistics: None,
        },
    )
    .unwrap();
    chunk.extend(&levels);
    chunk.extend(&values);
    let mut r = reader(
        chunk,
        &optional,
        &meta(3, CompressionCodec::ZSTD),
        &DataType::Int32,
    )
    .unwrap();
    let a = r.read(3).unwrap();
    assert_eq!(a.as_primitive::<Int32Type>().values(), &[1, 2, 3]);
    assert!(a.nulls().is_none());
}

#[test]
fn intervals_as_month_day_nano() {
    let fixed = {
        let primitive = PrimitiveType::builder("c", PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_length(12)
            .build()
            .unwrap();
        ColumnDescriptor::new(Arc::new(primitive), 0, 0, ColumnPath::from("c"))
    };
    let body = [int32s(&[14, 3, 1500]), int32s(&[-1, 0, -2])].concat();
    let chunk = plain_v1(2, Encoding::PLAIN, &body);
    let target = DataType::Interval(arrow_schema::IntervalUnit::MonthDayNano);
    let mut r = reader(
        chunk,
        &fixed,
        &meta(2, CompressionCodec::UNCOMPRESSED),
        &target,
    )
    .unwrap();
    let a = r.read(2).unwrap();
    let a = a.as_primitive::<arrow_array::types::IntervalMonthDayNanoType>();
    use arrow_buffer::IntervalMonthDayNano as I;
    assert_eq!(
        a.values(),
        &[I::new(14, 3, 1_500_000_000), I::new(-1, 0, -2_000_000)]
    );
}

/// Small chunks of the arrow-rs writer, of several types and codecs.
fn sample_chunks(rng: &mut StdRng) -> Vec<(super::TestChunk, DataType)> {
    let types = [
        DataType::Int32,
        DataType::Float64,
        DataType::Boolean,
        DataType::Utf8,
        DataType::Utf8View,
        DataType::LargeBinary,
        DataType::FixedSizeBinary(4),
        DataType::Decimal128(30, 2),
    ];
    let mut out = Vec::new();
    for (i, data_type) in types.iter().enumerate() {
        let array: ArrayRef = array(rng, data_type, 120, 0.3, 10 + 40 * (i % 2));
        let batch = arrow_array::RecordBatch::try_from_iter([("c", array)]).unwrap();
        let codec = super::generate::Settings {
            codec: CODECS[i % CODECS.len()],
            ..super::generate::Settings::random(rng)
        };
        let props = WriterProperties::builder()
            .set_writer_version(match i % 2 {
                0 => WriterVersion::PARQUET_1_0,
                _ => WriterVersion::PARQUET_2_0,
            })
            .set_encoding(parquet::basic::Encoding::PLAIN)
            .set_dictionary_enabled(i % 3 != 0)
            .set_data_page_row_count_limit(25)
            .set_write_batch_size(5)
            .set_compression(super::differential::arrow_rs_codec(codec.codec))
            .build();
        let mut file = Vec::new();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut file, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        for chunk in chunks(&Bytes::from(file)) {
            out.push((chunk, data_type.clone()));
        }
    }
    out
}

#[test]
fn truncated_chunks() {
    let mut rng = StdRng::seed_from_u64(10);
    for (chunk, data_type) in sample_chunks(&mut rng) {
        for len in 0..chunk.data.len() {
            let data = chunk.data.slice(..len);
            if let Ok(mut r) = chunk.reader_with(data, &data_type, &ChunkOptions::default()) {
                assert!(drain(&mut r, &mut rng).is_err(), "{data_type} cut at {len}");
            }
        }
    }
}

#[test]
fn corrupted_chunks() {
    let mut rng = StdRng::seed_from_u64(11);
    for (chunk, data_type) in sample_chunks(&mut rng) {
        for _ in 0..400 {
            let mut data = chunk.data.to_vec();
            for _ in 0..rng.random_range(1..4) {
                let at = rng.random_range(0..data.len());
                data[at] ^= 1 << rng.random_range(0..8);
            }
            if let Ok(mut r) =
                chunk.reader_with(Bytes::from(data), &data_type, &ChunkOptions::default())
            {
                let _ = drain(&mut r, &mut rng);
            }
        }
    }
}
