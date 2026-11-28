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

pub(super) fn column(physical: PhysicalType, max_def: i16, max_rep: i16) -> ColumnDescriptor {
    column_of_length(physical, max_def, max_rep, 4)
}

/// A column `c`, of `length` bytes if it is a `FIXED_LEN_BYTE_ARRAY`.
pub(super) fn column_of_length(
    physical: PhysicalType,
    max_def: i16,
    max_rep: i16,
    length: i32,
) -> ColumnDescriptor {
    let repetition = match max_def {
        0 => Repetition::REQUIRED,
        _ => Repetition::OPTIONAL,
    };
    let mut builder = PrimitiveType::builder("c", physical).with_repetition(repetition);
    if physical == PhysicalType::FIXED_LEN_BYTE_ARRAY {
        builder = builder.with_length(length);
    }
    ColumnDescriptor::new(
        Arc::new(builder.build().unwrap()),
        max_def,
        max_rep,
        ColumnPath::from("c"),
    )
}

pub(super) fn meta(num_values: u64, codec: CompressionCodec) -> ChunkMeta {
    ChunkMeta {
        codec,
        num_values,
        num_rows: num_values,
        file_offset: 1000,
    }
}

pub(super) fn reader(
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

pub(super) fn v1(num_values: u32, encoding: Encoding, body: &[u8], uncompressed: usize) -> Vec<u8> {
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

pub(super) fn plain_v1(num_values: u32, encoding: Encoding, body: &[u8]) -> Vec<u8> {
    v1(num_values, encoding, body, body.len())
}

pub(super) fn dictionary(num_values: u32, body: &[u8]) -> Vec<u8> {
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

pub(super) fn uleb(mut v: u64) -> Vec<u8> {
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
pub(super) fn rle_run(count: u64, value: u8) -> Vec<u8> {
    let mut out = uleb(count << 1);
    out.push(value);
    out
}

/// Data Page v1 levels: their length, then the runs.
pub(super) fn v1_levels(runs: &[u8]) -> Vec<u8> {
    let mut out = (runs.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(runs);
    out
}

pub(super) fn int32s(values: &[i32]) -> Vec<u8> {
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
    let values: Vec<i32> = (0..20).collect();
    let mut chunk = plain_v1(10, Encoding::PLAIN, &int32s(&values[..10]));
    chunk.extend(plain_v1(10, Encoding::PLAIN, &int32s(&values[10..])));
    // A page after the footer's count, which is not read at all
    let mut surplus = chunk.clone();
    surplus.extend(plain_v1(3, Encoding::PLAIN, &[0xff; 5]));

    // More values in the pages than the footer says: the reader stops at
    // the footer's count, within a page or at its end
    for (num_values, data) in [(15, &chunk), (10, &chunk), (20, &surplus), (1, &surplus)] {
        for target in [DataType::Int32, DataType::Null] {
            let mut r = reader(
                data.clone(),
                &required,
                &meta(num_values, CompressionCodec::UNCOMPRESSED),
                &target,
            )
            .unwrap();
            let a = r.read(100).unwrap();
            assert_eq!(a.len(), num_values as usize, "{num_values} {target}");
            if target == DataType::Int32 {
                let want = &values[..num_values as usize];
                assert_eq!(a.as_primitive::<Int32Type>().values(), want);
            }
            assert_eq!(r.read(10).unwrap().len(), 0);
            assert_eq!(r.rows_left(), 0);

            let mut r = reader(
                data.clone(),
                &required,
                &meta(num_values, CompressionCodec::UNCOMPRESSED),
                &target,
            )
            .unwrap();
            assert_eq!(r.skip(usize::MAX).unwrap(), num_values as usize);
            assert_eq!(r.read(10).unwrap().len(), 0);
        }
    }

    // The same with nulls: the levels past the count are not read
    let optional = column(PhysicalType::INT32, 1, 0);
    let mut body = v1_levels(&[rle_run(3, 1), rle_run(3, 0), rle_run(4, 1)].concat());
    body.extend(int32s(&[1, 2, 3, 4, 5, 6, 7]));
    let mut r = reader(
        plain_v1(10, Encoding::PLAIN, &body),
        &optional,
        &meta(5, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    let a = r.read(10).unwrap();
    let got: Vec<Option<i32>> = a.as_primitive::<Int32Type>().iter().collect();
    assert_eq!(got, [Some(1), Some(2), Some(3), None, None]);
    assert_eq!(r.read(10).unwrap().len(), 0);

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

    // An uncompressed size beyond the limit of the options, and beyond
    // what the input can hold
    let snappy = CompressionCodec::SNAPPY;
    let limited = ChunkOptions {
        max_page_size: 1 << 20,
        ..ChunkOptions::default()
    };
    for (size, options) in [
        (i32::MAX as usize, ChunkOptions::default()),
        ((1 << 20) + 1, limited),
        (1 << 19, limited),
        (1 << 19, ChunkOptions::default()),
    ] {
        let chunk = v1(
            10,
            Encoding::PLAIN,
            &[0x80, 0x80, 0x80, 0x04, 0, 0, 0, 0],
            size,
        );
        let mut r = ColumnChunkReader::try_new(
            Bytes::from(chunk),
            &required,
            &meta(10, snappy),
            &int32,
            &options,
        )
        .unwrap();
        let err = r.read(10).unwrap_err();
        let over_limit = size > options.max_page_size;
        assert_eq!(err.to_string().contains("limit"), over_limit, "{err}");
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

    // Encodings: the format's, not implemented, are NYI naming them; those
    // the format does not allow for values are invalid
    #[expect(deprecated, reason = "BIT_PACKED is a code of the format")]
    let bit_packed = Encoding::BIT_PACKED;
    for (encoding, nyi) in [
        (Encoding::DELTA_BINARY_PACKED, true),
        (Encoding::BYTE_STREAM_SPLIT, true),
        (Encoding::DELTA_LENGTH_BYTE_ARRAY, true),
        (Encoding::DELTA_BYTE_ARRAY, true),
        (Encoding::ALP, true),
        (Encoding::RLE, false),
        (bit_packed, false),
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
        assert!(err.to_string().contains(&encoding.to_string()), "{err}");
    }

    // An encoding the format does not define (42, where ALP's 10 was)
    let mut unknown = plain_v1(1, Encoding::ALP, &[0; 8]);
    let alp = 2 * 10;
    let at = unknown.iter().position(|&b| b == alp).unwrap();
    assert!(!unknown[at + 1..].contains(&alp));
    unknown[at] = 2 * 42;
    let mut r = reader(unknown, &required, &meta(1, none), &int32).unwrap();
    let err = r.read(1).unwrap_err();
    assert!(matches!(err, ParquetError::General(_)), "{err}");
    assert!(err.to_string().contains("42"), "{err}");

    // A boolean dictionary, which the format allows
    let boolean = column(PhysicalType::BOOLEAN, 0, 0);
    let chunk = [
        dictionary(1, &[1]),
        plain_v1(1, Encoding::RLE_DICTIONARY, &[1, 2, 0]),
    ]
    .concat();
    let mut r = reader(chunk, &boolean, &meta(1, none), &DataType::Boolean).unwrap();
    let err = r.read(1).unwrap_err();
    assert!(matches!(err, ParquetError::NYI(_)), "{err}");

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

    // A v2 page that claims fewer rows than values: the rows of a flat
    // column are its values, and `num_rows` is not used (more rows than
    // values is an error of the page header)
    let mut chunk = Vec::new();
    write_data_page_v2_header(
        &mut chunk,
        &DataPageV2Header {
            uncompressed_size: 8,
            compressed_size: 8,
            crc: None,
            num_values: 2,
            num_nulls: 0,
            num_rows: 1,
            encoding: Encoding::PLAIN,
            def_levels_byte_len: 0,
            rep_levels_byte_len: 0,
            is_compressed: false,
            statistics: None,
        },
    )
    .unwrap();
    chunk.extend(int32s(&[1, 2]));
    let mut r = reader(chunk, &required, &meta(2, none), &int32).unwrap();
    let a = r.read(2).unwrap();
    assert_eq!(a.as_primitive::<Int32Type>().values(), &[1, 2]);
}

/// A Data Page v2 of `num_values` with `rep` bytes of repetition levels and
/// `def` of definition levels in front of `values`.
fn v2(num_values: u32, rep: &[u8], def: &[u8], values: &[u8]) -> Vec<u8> {
    let len = rep.len() + def.len() + values.len();
    let mut chunk = Vec::new();
    write_data_page_v2_header(
        &mut chunk,
        &DataPageV2Header {
            uncompressed_size: len,
            compressed_size: len,
            crc: None,
            num_values,
            num_nulls: 0,
            num_rows: num_values,
            encoding: Encoding::PLAIN,
            def_levels_byte_len: def.len() as u32,
            rep_levels_byte_len: rep.len() as u32,
            is_compressed: false,
            statistics: None,
        },
    )
    .unwrap();
    chunk.extend(rep);
    chunk.extend(def);
    chunk.extend(values);
    chunk
}

#[test]
fn repetition_levels_of_a_flat_v2_page_are_skipped() {
    // A writer may write the (all zero) repetition levels of a flat column
    let rep = rle_run(4, 0);
    let def = [rle_run(1, 1), rle_run(1, 0), rle_run(2, 1)].concat();
    let chunk = v2(4, &rep, &def, &int32s(&[5, 6, 7]));
    let optional = column(PhysicalType::INT32, 1, 0);
    let mut r = reader(
        chunk,
        &optional,
        &meta(4, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    )
    .unwrap();
    let a = r.read(4).unwrap();
    let got: Vec<Option<i32>> = a.as_primitive::<Int32Type>().iter().collect();
    assert_eq!(got, [Some(5), None, Some(6), Some(7)]);

    // Levels that overrun the page
    let mut chunk = v2(4, &rep, &def, &[]);
    let at = chunk.len() - rep.len() - def.len();
    chunk.truncate(at + 1);
    let mut r = reader(
        chunk,
        &optional,
        &meta(4, CompressionCodec::UNCOMPRESSED),
        &DataType::Int32,
    );
    assert!(r.as_mut().map_or(true, |r| r.read(4).is_err()));
}

#[test]
fn a_reader_is_spent_after_an_error() {
    // A data page, a dictionary page after it, a data page: the second
    // read must not go on after the error of the first
    let required = column(PhysicalType::INT32, 0, 0);
    let chunk = [
        plain_v1(5, Encoding::PLAIN, &int32s(&[1; 5])),
        dictionary(1, &int32s(&[5])),
        plain_v1(5, Encoding::PLAIN, &int32s(&[2; 5])),
    ]
    .concat();
    for target in [DataType::Null, DataType::Int32, DataType::Int64] {
        let mut r = reader(
            chunk.clone(),
            &required,
            &meta(10, CompressionCodec::UNCOMPRESSED),
            &target,
        )
        .unwrap();
        assert!(r.read(10).is_err(), "{target}");
        assert!(r.read(10).is_err(), "{target}");
        assert!(r.skip(10).is_err(), "{target}");
    }
}

/// A chunk reader that panics.
struct Panics;

impl super::super::chunk::ChunkDecode for Panics {
    fn read(&mut self, _: usize) -> Result<ArrayRef> {
        panic!("read")
    }
    fn skip(&mut self, _: usize) -> Result<usize> {
        Ok(0)
    }
    fn rows_left(&self) -> u64 {
        1
    }
    fn page_address(&self) -> Option<usize> {
        None
    }
}

#[test]
fn a_reader_is_spent_after_a_panic() {
    let mut r = ColumnChunkReader::from_inner(Box::new(Panics), &DataType::Int32);
    assert_eq!(r.skip(1).unwrap(), 0);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.read(1)));
    assert!(caught.is_err());
    assert!(r.skip(1).is_err());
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
