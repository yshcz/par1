//! Malformed, corrupted and hostile column chunks: every read is `Ok` or
//! `Err`, never a panic, and allocates no more than the batch needs.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Array, ArrayRef};
use arrow_schema::DataType;
use bytes::Bytes;
use par1_format::errors::Result;
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, encode_data_page_v1_header,
    encode_data_page_v2_header, encode_dictionary_page_header,
};
use par1_format::schema::{ColumnDescriptor, ColumnPath, PrimitiveType};
use par1_format::types::{CompressionCodec, Encoding, PhysicalType, Repetition};
use parquet::file::properties::{WriterProperties, WriterVersion};
use rand::prelude::*;

use super::generate::{CODECS, array};
use super::{ChunkDecodeInfo, ChunkOptions, FlatLeafDecoder, chunks, drain};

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

pub(super) fn meta(num_values: u64, codec: CompressionCodec) -> ChunkDecodeInfo {
    ChunkDecodeInfo {
        codec,
        num_values,
        num_rows: num_values,
        file_offset: 1000,
    }
}

pub(super) fn reader(
    chunk: Vec<u8>,
    column: &ColumnDescriptor,
    meta: &ChunkDecodeInfo,
    target: &DataType,
) -> Result<FlatLeafDecoder> {
    FlatLeafDecoder::try_new(
        Bytes::from(chunk),
        column,
        meta,
        &par1_arrow::type_from_arrow_checked(target)?,
        &ChunkOptions::default(),
    )
}

pub(super) fn v1(num_values: u32, encoding: Encoding, body: &[u8], uncompressed: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_data_page_v1_header(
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
    encode_dictionary_page_header(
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
    assert!(matches!(
        (r.read(10)).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));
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
        ((1 << 20) + 1, limited.clone()),
        (1 << 19, limited),
        (1 << 19, ChunkOptions::default()),
    ] {
        let chunk = v1(
            10,
            Encoding::PLAIN,
            &[0x80, 0x80, 0x80, 0x04, 0, 0, 0, 0],
            size,
        );
        let mut r = FlatLeafDecoder::try_new(
            Bytes::from(chunk),
            &required,
            &meta(10, snappy),
            &par1_ir::schema::IrType::Int32,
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
    assert!(matches!(
        (r.read(2)).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));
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
    assert!(matches!(
        (r.read(5)).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));
    let mut r = reader(
        chunk,
        &required,
        &meta(5, CompressionCodec::UNCOMPRESSED),
        &DataType::Null,
    )
    .unwrap();
    assert!(matches!(
        (r.read(5)).as_ref().map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));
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

    // Encodings: those the format does not allow for the values of the
    // physical type are invalid, ALP is NYI; both name the encoding
    #[expect(deprecated, reason = "BIT_PACKED is a code of the format")]
    let bit_packed = Encoding::BIT_PACKED;
    let (dbp, bss) = (Encoding::DELTA_BINARY_PACKED, Encoding::BYTE_STREAM_SPLIT);
    let (dlba, dba) = (
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
    );
    let cases = [
        (PhysicalType::INT32, DataType::Int32, dlba, false),
        (PhysicalType::INT32, DataType::Int64, dba, false),
        (PhysicalType::INT32, DataType::Int32, Encoding::ALP, true),
        (PhysicalType::INT32, DataType::Int32, Encoding::RLE, false),
        (PhysicalType::INT32, DataType::Int32, bit_packed, false),
        (PhysicalType::INT64, DataType::Decimal32(9, 0), dba, false),
        (PhysicalType::BOOLEAN, DataType::Boolean, dbp, false),
        (PhysicalType::BOOLEAN, DataType::Boolean, bss, false),
        (PhysicalType::BOOLEAN, DataType::Boolean, dba, false),
        (PhysicalType::FLOAT, DataType::Float32, dbp, false),
        (PhysicalType::DOUBLE, DataType::Float64, dlba, false),
        (PhysicalType::BYTE_ARRAY, DataType::Utf8, dbp, false),
        (PhysicalType::BYTE_ARRAY, DataType::Utf8View, bss, false),
        (
            PhysicalType::BYTE_ARRAY,
            DataType::Decimal128(9, 0),
            bss,
            false,
        ),
        (
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            DataType::FixedSizeBinary(4),
            dlba,
            false,
        ),
        (
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            DataType::Decimal64(9, 0),
            dbp,
            false,
        ),
        (
            PhysicalType::INT96,
            DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, None),
            bss,
            false,
        ),
        (
            PhysicalType::INT96,
            DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, None),
            dbp,
            false,
        ),
    ];
    for (physical, target, encoding, nyi) in cases {
        let mut r = reader(
            plain_v1(1, encoding, &[0; 12]),
            &column(physical, 0, 0),
            &meta(1, none),
            &target,
        )
        .unwrap();
        let err = r.read(1).unwrap_err();
        let kind = match nyi {
            true => matches!(err.kind(), par1_format::errors::ParquetErrorKind::NYI(_)),
            false => matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::General(_)
            ),
        };
        assert!(kind, "{physical} {encoding}: {err}");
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
    assert!(
        matches!(
            err.kind(),
            par1_format::errors::ParquetErrorKind::General(_)
        ),
        "{err}"
    );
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
    assert!(
        matches!(err.kind(), par1_format::errors::ParquetErrorKind::NYI(_)),
        "{err}"
    );

    // Repeated columns and definition levels above u8::MAX
    for (def, rep) in [(256, 0), (1, 1), (3, 1)] {
        let err = reader(
            page.clone(),
            &column(PhysicalType::INT32, def, rep),
            &meta(1, none),
            &int32,
        )
        .unwrap_err();
        assert!(
            matches!(err.kind(), par1_format::errors::ParquetErrorKind::NYI(_)),
            "{err}"
        );
    }

    // A v2 page that claims fewer rows than values: the rows of a flat
    // column are its values, and `num_rows` is not used (more rows than
    // values is an error of the page header)
    let mut chunk = Vec::new();
    encode_data_page_v2_header(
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
    encode_data_page_v2_header(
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

#[test]
fn a_reader_is_spent_after_a_panic() {
    let pages = crate::page::Pages::new(Bytes::new(), 0, 1, None, 1 << 20, false);
    let mut r = FlatLeafDecoder::from_leaf(
        crate::leaf::FlatLeaf::new_null(pages, 1),
        &par1_ir::schema::IrType::Int32,
        PhysicalType::INT32,
        crate::value::Utf8Mode::Strict,
    );
    assert_eq!(r.skip(0).unwrap(), 0);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        r.run_guarded::<()>(|_| panic!("read"))
    }));
    assert!(caught.is_err());
    assert!(r.skip(1).is_err());
}

#[test]
fn uncompressed_values_of_a_compressed_v2_chunk() {
    let optional = column(PhysicalType::INT32, 1, 0);
    let levels = rle_run(3, 1);
    let values = int32s(&[1, 2, 3]);
    let mut chunk = Vec::new();
    encode_data_page_v2_header(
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
    let body: Vec<u8> = [
        (14i32, 3i32, 1_500u32),
        (-1i32, 0i32, 2_520_000_000u32),
        (0i32, 0i32, u32::MAX - 1),
        (0i32, 0i32, u32::MAX),
    ]
    .into_iter()
    .flat_map(|(m, d, ms)| [m.to_le_bytes(), d.to_le_bytes(), ms.to_le_bytes()].concat())
    .collect();
    let chunk = plain_v1(4, Encoding::PLAIN, &body);
    let target = DataType::Interval(arrow_schema::IntervalUnit::MonthDayNano);
    let mut r = reader(
        chunk,
        &fixed,
        &meta(4, CompressionCodec::UNCOMPRESSED),
        &target,
    )
    .unwrap();
    let a = r.read(4).unwrap();
    let a = a.as_primitive::<arrow_array::types::IntervalMonthDayNanoType>();
    use arrow_buffer::IntervalMonthDayNano as I;
    assert_eq!(
        a.values(),
        &[
            I::new(14, 3, 1_500_000_000),
            I::new(-1, 0, 2_520_000_000_000_000),
            I::new(0, 0, i64::from(u32::MAX - 1) * 1_000_000),
            I::new(0, 0, i64::from(u32::MAX) * 1_000_000),
        ]
    );
}

/// Small chunks of the arrow-rs writer, of several types and codecs.
fn sample_chunks(rng: &mut StdRng) -> Vec<(super::TestChunk, DataType)> {
    use parquet::basic::Encoding as E;
    let types = [
        (DataType::Int32, E::PLAIN),
        (DataType::Float64, E::PLAIN),
        (DataType::Boolean, E::PLAIN),
        (DataType::Utf8, E::PLAIN),
        (DataType::Utf8View, E::PLAIN),
        (DataType::LargeBinary, E::PLAIN),
        (DataType::FixedSizeBinary(4), E::PLAIN),
        (DataType::Decimal128(30, 2), E::PLAIN),
        // The DELTA encodings and BYTE_STREAM_SPLIT, as the fallback of a
        // dictionary for two of every three
        (DataType::Int32, E::DELTA_BINARY_PACKED),
        (DataType::Int64, E::DELTA_BINARY_PACKED),
        (DataType::Decimal32(7, 2), E::BYTE_STREAM_SPLIT),
        (DataType::Float64, E::BYTE_STREAM_SPLIT),
        (DataType::Utf8, E::DELTA_LENGTH_BYTE_ARRAY),
        (DataType::Utf8View, E::DELTA_BYTE_ARRAY),
        (DataType::Utf8View, E::DELTA_LENGTH_BYTE_ARRAY),
        (DataType::LargeBinary, E::DELTA_BYTE_ARRAY),
        (DataType::FixedSizeBinary(4), E::BYTE_STREAM_SPLIT),
        (DataType::FixedSizeBinary(4), E::DELTA_BYTE_ARRAY),
        (DataType::Decimal128(30, 2), E::DELTA_BYTE_ARRAY),
        (DataType::Decimal128(30, 2), E::BYTE_STREAM_SPLIT),
    ];
    let mut out = Vec::new();
    for (i, (data_type, encoding)) in types.iter().enumerate() {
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
            .set_encoding(*encoding)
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

/// The `INT32` values section of `values` in `encoding`,
/// `DELTA_BINARY_PACKED` or `BYTE_STREAM_SPLIT`.
fn int32_section(values: &[i32], encoding: Encoding) -> Vec<u8> {
    use par1_kernel::delta::{DeltaBitPackEncoder, DeltaLayout};
    match encoding {
        Encoding::DELTA_BINARY_PACKED => {
            let mut enc = DeltaBitPackEncoder::<i32>::new(DeltaLayout::default_for::<i32>());
            let mut out = Vec::new();
            enc.begin(values.len());
            enc.put(&mut out, values);
            enc.finish(&mut out).unwrap();
            out
        }
        _ => split(&int32s(values), 4),
    }
}

/// The BYTE_STREAM_SPLIT section of the PLAIN values `plain`, of `width`
/// bytes each.
fn split(plain: &[u8], width: usize) -> Vec<u8> {
    let n = plain.len() / width;
    (0..width)
        .flat_map(|k| (0..n).map(move |i| plain[i * width + k]))
        .collect()
}

/// The values section of `values` in `encoding`: a DELTA encoding of byte
/// arrays, or BYTE_STREAM_SPLIT of values of the length of the first.
pub(super) fn bytes_section(values: &[&[u8]], encoding: Encoding) -> Vec<u8> {
    use par1_kernel::delta::{DeltaByteArrayEncoder, DeltaLayout, DeltaLengthEncoder};
    let mut offsets = vec![0i32];
    let mut data = Vec::new();
    for v in values {
        data.extend_from_slice(v);
        offsets.push(data.len() as i32);
    }
    let layout = DeltaLayout::default_for::<i32>();
    let mut out = Vec::new();
    match encoding {
        Encoding::DELTA_LENGTH_BYTE_ARRAY => DeltaLengthEncoder::new(layout)
            .encode(&mut out, &offsets, &data)
            .unwrap(),
        Encoding::DELTA_BYTE_ARRAY => DeltaByteArrayEncoder::new(layout)
            .encode(&mut out, &offsets, &data)
            .unwrap(),
        _ => out = split(&data, values.first().map_or(1, |v| v.len())),
    }
    out
}

/// A v1 page of an optional column, of the definition levels `valid` and
/// the values section `section` in `encoding`.
fn optional_page(valid: &[bool], encoding: Encoding, section: &[u8]) -> Vec<u8> {
    let runs: Vec<u8> = valid
        .iter()
        .flat_map(|&v| rle_run(1, u8::from(v)))
        .collect();
    let mut body = v1_levels(&runs);
    body.extend_from_slice(section);
    plain_v1(valid.len() as u32, encoding, &body)
}

/// The levels of `slots`: whether each is valid.
fn validity(slots: &[Option<usize>]) -> Vec<bool> {
    slots.iter().map(Option::is_some).collect()
}

/// A chunk of the pages of `page` for `slots` cut in pages of 4 slots, the
/// values of the valid slots taken from `values`.
fn paged(
    slots: &[Option<usize>],
    page: impl Fn(&[bool], &[usize]) -> Vec<u8>,
) -> (Vec<u8>, ChunkDecodeInfo) {
    let mut chunk = Vec::new();
    for part in slots.chunks(4) {
        let valid = validity(part);
        let values: Vec<usize> = part.iter().flatten().copied().collect();
        chunk.extend(page(&valid, &values));
    }
    (
        chunk,
        meta(slots.len() as u64, CompressionCodec::UNCOMPRESSED),
    )
}

/// Reads `chunk` whole, then with random reads and skips, and asserts that
/// it gives `want` both times.
fn read_as(chunk: &[u8], column: &ColumnDescriptor, meta: &ChunkDecodeInfo, want: &ArrayRef) {
    let mut r = reader(chunk.to_vec(), column, meta, want.data_type()).unwrap();
    let got = r.read(1000).unwrap();
    assert_eq!(got.as_ref(), want.as_ref(), "{}", want.data_type());
    let test = super::TestChunk {
        data: Bytes::from(chunk.to_vec()),
        column: Arc::new(column.clone()),
        meta: meta.clone(),
        rows: want.len(),
    };
    let mut rng = StdRng::seed_from_u64(want.len() as u64);
    for _ in 0..10 {
        super::compare_chunk(&test, want, 0, &mut rng, &ChunkOptions::default());
    }
}

#[test]
fn delta_and_split_pages_by_hand() {
    use arrow_array::*;
    // Slots of 3 pages of 4, then one of nulls only (whose section is empty)
    let slots = [
        Some(0),
        None,
        Some(1),
        Some(2),
        None,
        None,
        Some(3),
        None,
        Some(4),
        Some(5),
        Some(6),
        Some(7),
        None,
        None,
    ];
    let optional = |physical| column(physical, 1, 0);

    let ints = [7, -8, i32::MAX, i32::MIN, 0, 5, 5, 5];
    for encoding in [Encoding::DELTA_BINARY_PACKED, Encoding::BYTE_STREAM_SPLIT] {
        let (chunk, meta) = paged(&slots, |valid, values| {
            let v: Vec<i32> = values.iter().map(|&i| ints[i]).collect();
            optional_page(valid, encoding, &int32_section(&v, encoding))
        });
        let of = |f: &dyn Fn(i32) -> Option<i64>| -> Vec<Option<i64>> {
            slots.iter().map(|s| s.and_then(|i| f(ints[i]))).collect()
        };
        let want: ArrayRef = Arc::new(Int32Array::from_iter(
            slots.iter().map(|s| s.map(|i| ints[i])),
        ));
        read_as(&chunk, &optional(PhysicalType::INT32), &meta, &want);
        let want: ArrayRef = Arc::new(Int64Array::from(of(&|v| Some(i64::from(v)))));
        read_as(&chunk, &optional(PhysicalType::INT32), &meta, &want);
        let want: ArrayRef = Arc::new(UInt32Array::from_iter(
            slots.iter().map(|s| s.map(|i| ints[i] as u32)),
        ));
        read_as(&chunk, &optional(PhysicalType::INT32), &meta, &want);
        let want: ArrayRef = Arc::new(Int8Array::from_iter(
            slots.iter().map(|s| s.map(|i| ints[i] as i8)),
        ));
        read_as(&chunk, &optional(PhysicalType::INT32), &meta, &want);
        let want: ArrayRef = Arc::new(
            Decimal128Array::from_iter(slots.iter().map(|s| s.map(|i| i128::from(ints[i]))))
                .with_precision_and_scale(20, 0)
                .unwrap(),
        );
        read_as(&chunk, &optional(PhysicalType::INT32), &meta, &want);

        // INT64 as Decimal32: values in range, then one out of it
        let wide: Vec<i64> = ints.iter().map(|&v| i64::from(v)).collect();
        let int64_page = |wide: &[i64]| {
            let (chunk, meta) = paged(&slots, |valid, values| {
                let v: Vec<i64> = values.iter().map(|&i| wide[i]).collect();
                let section = match encoding {
                    Encoding::DELTA_BINARY_PACKED => {
                        use par1_kernel::delta::{DeltaBitPackEncoder, DeltaLayout};
                        let layout = DeltaLayout::default_for::<i64>();
                        let mut enc = DeltaBitPackEncoder::<i64>::new(layout);
                        let mut out = Vec::new();
                        enc.begin(v.len());
                        enc.put(&mut out, &v);
                        enc.finish(&mut out).unwrap();
                        out
                    }
                    _ => split(
                        &v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                        8,
                    ),
                };
                optional_page(valid, encoding, &section)
            });
            (chunk, meta)
        };
        let (chunk, meta) = int64_page(&wide);
        let want: ArrayRef = Arc::new(
            Decimal32Array::from_iter(slots.iter().map(|s| s.map(|i| ints[i])))
                .with_precision_and_scale(9, 0)
                .unwrap(),
        );
        read_as(&chunk, &optional(PhysicalType::INT64), &meta, &want);
        for bad in [
            1 << 40,
            i64::from(i32::MAX) + 1,
            i64::from(i32::MIN) - 1,
            i64::MIN,
        ] {
            let mut out_of_range = wide.clone();
            out_of_range[6] = bad;
            let (chunk, meta) = int64_page(&out_of_range);
            let mut r = reader(
                chunk,
                &optional(PhysicalType::INT64),
                &meta,
                &DataType::Decimal32(9, 0),
            )
            .unwrap();
            assert_eq!(r.read(8).unwrap().len(), 8);
            let err = r.read(8).unwrap_err().to_string();
            assert!(err.contains(&bad.to_string()), "{err}");
        }
    }

    // Floats
    let floats = [1.5f64, -0.0, f64::MAX, 3.25, 7.0, 1e-300, 2.0, 0.5];
    let (chunk, meta) = paged(&slots, |valid, values| {
        let plain: Vec<u8> = values
            .iter()
            .flat_map(|&i| floats[i].to_le_bytes())
            .collect();
        optional_page(valid, Encoding::BYTE_STREAM_SPLIT, &split(&plain, 8))
    });
    let want: ArrayRef = Arc::new(Float64Array::from_iter(
        slots.iter().map(|s| s.map(|i| floats[i])),
    ));
    read_as(&chunk, &optional(PhysicalType::DOUBLE), &meta, &want);

    // Byte arrays: short and long values, a shared prefix that ends inside
    // a character
    let strings = [
        "a",
        "a value longer than twelve bytes",
        "",
        "a value longer than twelve bytes, and more",
        "xé",
        "xê",
        "x",
        "漢字 and a long tail to point into a buffer",
    ];
    for encoding in [
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
    ] {
        let (chunk, meta) = paged(&slots, |valid, values| {
            let v: Vec<&[u8]> = values.iter().map(|&i| strings[i].as_bytes()).collect();
            optional_page(valid, encoding, &bytes_section(&v, encoding))
        });
        let column = optional(PhysicalType::BYTE_ARRAY);
        let values = || slots.iter().map(|s| s.map(|i| strings[i]));
        let want: ArrayRef = Arc::new(StringArray::from_iter(values()));
        read_as(&chunk, &column, &meta, &want);
        let want: ArrayRef = Arc::new(LargeStringArray::from_iter(values()));
        read_as(&chunk, &column, &meta, &want);
        let want: ArrayRef = Arc::new(StringViewArray::from_iter(values()));
        read_as(&chunk, &column, &meta, &want);
        let want: ArrayRef = Arc::new(BinaryViewArray::from_iter(
            values().map(|v| v.map(str::as_bytes)),
        ));
        read_as(&chunk, &column, &meta, &want);
        let want: ArrayRef = Arc::new(LargeBinaryArray::from_iter(
            values().map(|v| v.map(str::as_bytes)),
        ));
        read_as(&chunk, &column, &meta, &want);

        // Invalid UTF-8 as a string, valid as binary
        let bad: [&[u8]; 2] = [b"ok", b"\xc3"];
        let chunk = optional_page(&[true, true], encoding, &bytes_section(&bad, encoding));
        let meta2 = super::hostile::meta(2, CompressionCodec::UNCOMPRESSED);
        for (target, ok) in [
            (DataType::Utf8, false),
            (DataType::Utf8View, false),
            (DataType::Binary, true),
        ] {
            let mut r = reader(chunk.clone(), &column, &meta2, &target).unwrap();
            assert_eq!(r.read(2).is_ok(), ok, "{target}");
        }

        // Decimals of any length
        let decimals: [&[u8]; 3] = [
            &[0x01, 0x00],
            &[0xff],
            &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7f],
        ];
        let chunk = optional_page(
            &[true, false, true, true],
            encoding,
            &bytes_section(&decimals, encoding),
        );
        let meta4 = super::hostile::meta(4, CompressionCodec::UNCOMPRESSED);
        let want: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(256), None, Some(-1), Some(127)])
                .with_precision_and_scale(30, 0)
                .unwrap(),
        );
        read_as(&chunk, &column, &meta4, &want);
        let mut r = reader(chunk, &column, &meta4, &DataType::Decimal32(9, 0)).unwrap();
        assert_eq!(r.read(4).unwrap().len(), 4);
    }

    // Fixed-size binaries and FIXED_LEN_BYTE_ARRAY decimals
    let fixed = [
        b"abcd",
        b"abce",
        b"zzzz",
        b"\0\0\0\x01",
        b"\xff\xff\xff\xfe",
        b"abcd",
        b"abcd",
        b"0000",
    ];
    for encoding in [Encoding::DELTA_BYTE_ARRAY, Encoding::BYTE_STREAM_SPLIT] {
        let (chunk, meta) = paged(&slots, |valid, values| {
            let v: Vec<&[u8]> = values.iter().map(|&i| &fixed[i][..]).collect();
            optional_page(valid, encoding, &bytes_section(&v, encoding))
        });
        let column = optional(PhysicalType::FIXED_LEN_BYTE_ARRAY);
        let want: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                slots.iter().map(|s| s.map(|i| fixed[i])),
                4,
            )
            .unwrap(),
        );
        read_as(&chunk, &column, &meta, &want);
        let want: ArrayRef = Arc::new(
            Decimal64Array::from_iter(
                slots
                    .iter()
                    .map(|s| s.map(|i| i64::from(i32::from_be_bytes(*fixed[i])))),
            )
            .with_precision_and_scale(10, 0)
            .unwrap(),
        );
        read_as(&chunk, &column, &meta, &want);
        let interval: ArrayRef = Arc::new(arrow_array::IntervalYearMonthArray::from_iter(
            slots
                .iter()
                .map(|s| s.map(|i| i32::from_le_bytes(*fixed[i]))),
        ));
        // Intervals are 12 bytes; as `YearMonth`, their days and
        // milliseconds must be zero
        let twelve = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 1, 0, 12);
        let intervals = |rest: [u8; 8]| {
            paged(&slots, |valid, values| {
                let v: Vec<Vec<u8>> = values
                    .iter()
                    .map(|&i| [&fixed[i][..], &rest].concat())
                    .collect();
                let v: Vec<&[u8]> = v.iter().map(Vec::as_slice).collect();
                optional_page(valid, encoding, &bytes_section(&v, encoding))
            })
        };
        let (chunk12, meta12) = intervals([0; 8]);
        read_as(&chunk12, &twelve, &meta12, &interval);
        if slots.iter().any(Option::is_some) {
            let (chunk12, meta12) = intervals([0, 0, 0, 0, 1, 0, 0, 0]);
            let mut r = reader(chunk12, &twelve, &meta12, interval.data_type()).unwrap();
            let e = r.read(slots.len()).unwrap_err().to_string();
            assert!(e.contains("would lose its days and milliseconds"), "{e}");
        }
        // Float16, 2 bytes
        let two = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 1, 0, 2);
        let (chunk2, meta2) = paged(&slots, |valid, values| {
            let v: Vec<&[u8]> = values.iter().map(|&i| &fixed[i][..2]).collect();
            optional_page(valid, encoding, &bytes_section(&v, encoding))
        });
        let bits: Vec<u16> = slots
            .iter()
            .map(|s| s.map_or(0, |i| u16::from_le_bytes([fixed[i][0], fixed[i][1]])))
            .collect();
        let nulls = arrow_buffer::NullBuffer::from(validity(&slots));
        let values =
            arrow_buffer::ScalarBuffer::new(arrow_buffer::Buffer::from_vec(bits), 0, slots.len());
        let want: ArrayRef = Arc::new(Float16Array::new(values, Some(nulls)));
        read_as(&chunk2, &two, &meta2, &want);
    }
}

/// What is known of a values section cut short.
#[derive(Clone, Copy)]
enum Cut {
    /// Nothing: its values may change (BYTE_STREAM_SPLIT, whose streams
    /// are a quarter of the bytes each).
    Unknown,
    /// It is decoded front to back: the rows read before an error are
    /// those of the whole section, and a cut at or after this byte (into
    /// the values of a byte array section) fails.
    Forward(usize),
}

/// Reads all the rows of `r` with random reads and skips, comparing each
/// read with the rows of `want`; returns the error that stopped it, if any.
fn drain_against(r: &mut FlatLeafDecoder, want: &ArrayRef, rng: &mut StdRng) -> Result<()> {
    let mut row = 0;
    while row < want.len() {
        let n = rng.random_range(1..80);
        if rng.random_bool(0.3) {
            row += r.skip(n)?;
            continue;
        }
        let got = r.read(n)?;
        assert!(!got.is_empty());
        let expect = want.slice(row, got.len());
        assert_eq!(
            got.as_ref(),
            expect.as_ref(),
            "rows {row}.. before an error"
        );
        row += got.len();
    }
    Ok(())
}

/// Reads pages of `valid` levels whose values section in `encoding` is
/// `section` cut at every length, and with bits flipped: `Ok` or `Err`, no
/// panic; whole, the values are those of `want`, and cut, as `cut` says.
fn mangle(
    valid: &[bool],
    encoding: Encoding,
    section: &[u8],
    cut: Cut,
    column: &ColumnDescriptor,
    want: &ArrayRef,
    rng: &mut StdRng,
) {
    let meta = meta(valid.len() as u64, CompressionCodec::UNCOMPRESSED);
    let target = want.data_type();
    let page = optional_page(valid, encoding, section);
    let got = reader(page, column, &meta, target).unwrap().read(1000);
    assert_eq!(got.unwrap().as_ref(), want.as_ref(), "{target} {encoding}");
    for at in 0..section.len() {
        let page = optional_page(valid, encoding, &section[..at]);
        let mut r = reader(page, column, &meta, target).unwrap();
        match cut {
            Cut::Unknown => {
                let _ = drain(&mut r, rng);
            }
            Cut::Forward(values) => {
                let r = drain_against(&mut r, want, rng);
                assert!(at < values || r.is_err(), "{target} {encoding} cut at {at}");
            }
        }
    }
    for _ in 0..300 {
        let mut bad = section.to_vec();
        for _ in 0..rng.random_range(1..4) {
            let at = rng.random_range(0..bad.len());
            bad[at] ^= 1 << rng.random_range(0..8);
        }
        let page = optional_page(valid, encoding, &bad);
        let mut r = reader(page, column, &meta, target).unwrap();
        let _ = drain(&mut r, rng);
    }
}

/// Where the value bytes of the `DELTA_LENGTH_BYTE_ARRAY` or
/// `DELTA_BYTE_ARRAY` section `section` of `values` start: the bytes of the
/// values, or of their suffixes past the prefix they share with the value
/// before, are its last.
fn value_bytes_start(section: &[u8], values: &[&[u8]], encoding: Encoding) -> usize {
    let mut prev: &[u8] = &[];
    let bytes: usize = values
        .iter()
        .map(|v| {
            let shared = match encoding {
                Encoding::DELTA_BYTE_ARRAY => prev
                    .iter()
                    .zip(v.iter())
                    .take_while(|(a, b)| a == b)
                    .count(),
                _ => 0,
            };
            prev = v;
            v.len() - shared
        })
        .sum();
    section.len() - bytes
}

#[test]
fn truncated_and_corrupted_delta_and_split_sections() {
    use arrow_array::*;
    let mut rng = StdRng::seed_from_u64(12);
    let valid: Vec<bool> = (0..300).map(|_| rng.random_bool(0.7)).collect();
    let n = valid.iter().filter(|&&v| v).count();
    let slots = |values: Vec<Option<usize>>| values;
    let index: Vec<Option<usize>> = {
        let mut k = 0;
        slots(
            valid
                .iter()
                .map(|&v| {
                    k += usize::from(v);
                    v.then_some(k - 1)
                })
                .collect(),
        )
    };

    let ints: Vec<i32> = (0..n)
        .map(|i| match i % 50 {
            0..20 => i as i32 * 3,
            20..40 => rng.random(),
            _ => 77,
        })
        .collect();
    let optional = |physical| column(physical, 1, 0);
    for encoding in [Encoding::DELTA_BINARY_PACKED, Encoding::BYTE_STREAM_SPLIT] {
        let section = int32_section(&ints, encoding);
        // The last miniblock of a DELTA_BINARY_PACKED section may lack its
        // padding: a cut there reads
        let cut = match encoding {
            Encoding::DELTA_BINARY_PACKED => Cut::Forward(section.len()),
            _ => Cut::Unknown,
        };
        let want: ArrayRef = Arc::new(Int32Array::from_iter(
            index.iter().map(|s| s.map(|i| ints[i])),
        ));
        mangle(
            &valid,
            encoding,
            &section,
            cut,
            &optional(PhysicalType::INT32),
            &want,
            &mut rng,
        );
        let want: ArrayRef = Arc::new(Int64Array::from_iter(
            index.iter().map(|s| s.map(|i| i64::from(ints[i]))),
        ));
        mangle(
            &valid,
            encoding,
            &section,
            cut,
            &optional(PhysicalType::INT32),
            &want,
            &mut rng,
        );
    }

    let floats: Vec<u8> = (0..n)
        .flat_map(|i| (i as f32 / 3.0).to_le_bytes())
        .collect();
    let want: ArrayRef = Arc::new(Float32Array::from_iter(
        index.iter().map(|s| s.map(|i| i as f32 / 3.0)),
    ));
    let section = split(&floats, 4);
    mangle(
        &valid,
        Encoding::BYTE_STREAM_SPLIT,
        &section,
        Cut::Unknown,
        &optional(PhysicalType::FLOAT),
        &want,
        &mut rng,
    );

    let strings: Vec<String> = (0..n)
        .map(|i| match i % 4 {
            0 => String::new(),
            1 => format!("shared prefix é{}", i / 4),
            2 => format!("shared prefix ê{i} and a tail longer than twelve bytes"),
            _ => "漢".repeat(i % 5),
        })
        .collect();
    let refs: Vec<&[u8]> = strings.iter().map(|s| s.as_bytes()).collect();
    for encoding in [
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
    ] {
        let section = bytes_section(&refs, encoding);
        let cut = Cut::Forward(value_bytes_start(&section, &refs, encoding));
        let values = || index.iter().map(|s| s.map(|i| strings[i].as_str()));
        let column = optional(PhysicalType::BYTE_ARRAY);
        let want: ArrayRef = Arc::new(StringArray::from_iter(values()));
        mangle(&valid, encoding, &section, cut, &column, &want, &mut rng);
        let want: ArrayRef = Arc::new(StringViewArray::from_iter(values()));
        mangle(&valid, encoding, &section, cut, &column, &want, &mut rng);
        let want: ArrayRef = Arc::new(LargeBinaryArray::from_iter(
            values().map(|v| v.map(str::as_bytes)),
        ));
        mangle(&valid, encoding, &section, cut, &column, &want, &mut rng);
    }

    let fixed: Vec<[u8; 4]> = (0..n).map(|i| [0, (i / 7) as u8, 1, i as u8]).collect();
    let refs: Vec<&[u8]> = fixed.iter().map(|v| &v[..]).collect();
    for encoding in [Encoding::DELTA_BYTE_ARRAY, Encoding::BYTE_STREAM_SPLIT] {
        let section = bytes_section(&refs, encoding);
        let cut = match encoding {
            Encoding::DELTA_BYTE_ARRAY => {
                Cut::Forward(value_bytes_start(&section, &refs, encoding))
            }
            _ => Cut::Unknown,
        };
        let column = optional(PhysicalType::FIXED_LEN_BYTE_ARRAY);
        let want: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                index.iter().map(|s| s.map(|i| fixed[i])),
                4,
            )
            .unwrap(),
        );
        mangle(&valid, encoding, &section, cut, &column, &want, &mut rng);
        let want: ArrayRef = Arc::new(
            Decimal128Array::from_iter(
                index
                    .iter()
                    .map(|s| s.map(|i| i128::from(i32::from_be_bytes(fixed[i])))),
            )
            .with_precision_and_scale(20, 0)
            .unwrap(),
        );
        mangle(&valid, encoding, &section, cut, &column, &want, &mut rng);
    }
}

#[test]
fn delta_counts_are_checked_against_the_page() {
    // The values a section holds must be at least those the levels of the
    // page need: more are not read, fewer are an error (as arrow-rs, Arrow
    // C++ and DuckDB read them)
    let required = column(PhysicalType::INT32, 0, 0);
    let optional = column(PhysicalType::INT32, 1, 0);
    let strings = column(PhysicalType::BYTE_ARRAY, 0, 0);
    let none = CompressionCodec::UNCOMPRESSED;
    let ints: Vec<i32> = (0..8).map(|i| i * i).collect();
    let words: Vec<&[u8]> = vec![b"a", b"ab", b"abc", b"b", b"bc", b"bcd", b"c", b"cd"];
    for held in [3, 5, 8] {
        for encoding in [Encoding::DELTA_BINARY_PACKED, Encoding::BYTE_STREAM_SPLIT] {
            let section = int32_section(&ints[..held], encoding);
            let chunk = plain_v1(5, encoding, &section);
            let mut r = reader(chunk.clone(), &required, &meta(5, none), &DataType::Int32).unwrap();
            match held >= 5 {
                true => {
                    let a = r.read(10).unwrap();
                    assert_eq!(a.as_primitive::<Int32Type>().values(), &ints[..5]);
                }
                false => assert!(matches!(
                    (r.read(10)).as_ref().map_err(|e| e.kind()),
                    Err(par1_format::errors::ParquetErrorKind::EOF(_))
                )),
            }
            // A skip of the whole page does not decode it; one within it does
            let mut r = reader(chunk, &required, &meta(5, none), &DataType::Int32).unwrap();
            assert_eq!(r.skip(4).is_ok(), held >= 4);

            // 4 valid levels of 6
            let valid = [true, false, true, true, false, true];
            let chunk = optional_page(&valid, encoding, &section);
            let mut r = reader(chunk, &optional, &meta(6, none), &DataType::Int32).unwrap();
            assert_eq!(r.read(10).is_ok(), held >= 4, "{encoding} {held}");
        }
        for encoding in [
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
        ] {
            let chunk = plain_v1(5, encoding, &bytes_section(&words[..held], encoding));
            for target in [
                DataType::Utf8,
                DataType::Utf8View,
                DataType::Decimal128(9, 0),
            ] {
                let mut r = reader(chunk.clone(), &strings, &meta(5, none), &target).unwrap();
                assert_eq!(r.read(10).is_ok(), held >= 5, "{encoding} {target} {held}");
            }
        }
    }

    // A section of a few bytes that claims 2^60 values (one block of bit
    // width 0): the page reads the values its levels need
    let mut section = uleb(1 << 60);
    section.extend(uleb(1));
    section.extend(uleb(1 << 60));
    section.extend(uleb(10)); // zigzag 5
    section.extend(uleb(6)); // min delta zigzag 3
    section.push(0);
    for target in [DataType::Int32, DataType::Int64] {
        let chunk = plain_v1(10, Encoding::DELTA_BINARY_PACKED, &section);
        let mut r = reader(chunk, &required, &meta(10, none), &target).unwrap();
        let a = r.read(100).unwrap();
        let a = arrow_cast_i64(&a);
        assert_eq!(a, (0..10).map(|i| 5 + 3 * i).collect::<Vec<i64>>());
    }
}

/// The values of an `Int32` or `Int64` array without nulls, as `i64`.
fn arrow_cast_i64(a: &ArrayRef) -> Vec<i64> {
    match a.data_type() {
        DataType::Int32 => a
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .map(|&v| i64::from(v))
            .collect(),
        _ => a
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .to_vec(),
    }
}

#[test]
fn delta_byte_arrays_that_repeat_a_long_value() {
    // 3001 values of 5000 bytes in a page of a few kilobytes: each value
    // after the first is the whole of the one before it
    let long = vec![b'x'; 5000];
    let values: Vec<&[u8]> = vec![&long[..]; 3001];
    let section = bytes_section(&values, Encoding::DELTA_BYTE_ARRAY);
    assert!(section.len() < 6000, "{}", section.len());
    let chunk = plain_v1(3001, Encoding::DELTA_BYTE_ARRAY, &section);
    let column = column(PhysicalType::BYTE_ARRAY, 0, 0);
    let test = super::TestChunk {
        data: Bytes::from(chunk.clone()),
        column: Arc::new(column.clone()),
        meta: meta(3001, CompressionCodec::UNCOMPRESSED),
        rows: 3001,
    };
    // Batches cut by their bytes
    for target in [DataType::Utf8, DataType::LargeBinary] {
        let mut r = super::byte_limited_reader(&test, &target, 1 << 20);
        let mut rows = 0;
        loop {
            let a = r.read(10_000).unwrap();
            if a.is_empty() {
                break;
            }
            assert!(a.len() <= (1 << 20) / 5000, "{}", a.len());
            rows += a.len();
        }
        assert_eq!(rows, 3001);
    }
    // Views of a repeated value point at its one copy in the batch
    let mut r = reader(chunk, &column, &test.meta, &DataType::Utf8View).unwrap();
    let a = r.read(1000).unwrap();
    let a = a.as_string_view();
    assert_eq!(a.len(), 1000);
    assert!(a.iter().all(|v| v.unwrap().as_bytes() == long.as_slice()));
    assert_eq!(a.data_buffers().len(), 1);
    assert_eq!(a.data_buffers()[0].len(), 5000);
    let a = r.read(5000).unwrap();
    assert_eq!(a.len(), 2001);
    assert_eq!(a.as_string_view().data_buffers()[0].len(), 5000);
}

/// `DELTA_BYTE_ARRAY` values that each repeat the one before and add a
/// byte, so that each is a copy: batches of views end at their byte budget,
/// with and without nulls.
#[test]
fn delta_byte_array_views_end_at_their_budget() {
    let values: Vec<Vec<u8>> = (0..600)
        .map(|i| [vec![b'x'; 5000], vec![b'a'; i]].concat())
        .collect();
    let refs: Vec<&[u8]> = values.iter().map(Vec::as_slice).collect();
    let section = bytes_section(&refs, Encoding::DELTA_BYTE_ARRAY);
    assert!(section.len() < 7000, "{}", section.len());
    let budget = 1 << 20;
    for nullable in [false, true] {
        // Every third slot null, in the optional column
        let (chunk, slots) = match nullable {
            false => (plain_v1(600, Encoding::DELTA_BYTE_ARRAY, &section), 600),
            true => {
                let valid: Vec<bool> = (0..900).map(|i| i % 3 != 1).collect();
                (
                    optional_page(&valid, Encoding::DELTA_BYTE_ARRAY, &section),
                    900,
                )
            }
        };
        let test = super::TestChunk {
            data: Bytes::from(chunk),
            column: Arc::new(column(PhysicalType::BYTE_ARRAY, i16::from(nullable), 0)),
            meta: meta(slots, CompressionCodec::UNCOMPRESSED),
            rows: slots as usize,
        };
        let mut r = super::byte_limited_reader(&test, &DataType::Utf8View, budget);
        let mut got: Vec<Option<Vec<u8>>> = Vec::new();
        let mut batches = 0;
        loop {
            let a = r.read(10_000).unwrap();
            if a.is_empty() {
                break;
            }
            let a = a.as_string_view();
            let built: usize = a.data_buffers().iter().map(|b| b.len()).sum();
            assert!(built <= budget, "{built}");
            got.extend(a.iter().map(|v| v.map(|v| v.as_bytes().to_vec())));
            batches += 1;
        }
        assert!(batches > 2, "{batches}");
        let mut want = values.iter().cloned().map(Some);
        let want: Vec<Option<Vec<u8>>> = (0..slots)
            .map(|i| match nullable && i % 3 == 1 {
                true => None,
                false => want.next().unwrap(),
            })
            .collect();
        assert!(got == want, "nullable {nullable}");
    }
}

/// Invalid UTF-8 in an earlier complete PLAIN value must take precedence over
/// a later `EOF` even when the page header claims far more values than fit in
/// `input.len() / 4`.
#[test]
fn truncated_plain_utf8_precedes_eof() {
    let mut body = Vec::new();
    let bad = b"invalid-\xff-utf8-before-truncation";
    body.extend_from_slice(&(bad.len() as u32).to_le_bytes());
    body.extend_from_slice(bad);
    body.extend_from_slice(&100u32.to_le_bytes());
    body.extend_from_slice(b"short");

    let chunk = plain_v1(1000, Encoding::PLAIN, &body);
    let col = column(PhysicalType::BYTE_ARRAY, 0, 0);
    let m = meta(1000, CompressionCodec::UNCOMPRESSED);

    for target in [DataType::Utf8View, DataType::Utf8, DataType::LargeUtf8] {
        let mut r = reader(chunk.clone(), &col, &m, &target).unwrap();
        let err = r.read(1000).unwrap_err();
        match err.kind() {
            par1_format::errors::ParquetErrorKind::General(msg) => assert!(
                msg.contains("invalid UTF-8"),
                "target {target:?} must report invalid UTF-8 before EOF, got {msg:?}"
            ),
            other => panic!("target {target:?}: expected invalid UTF-8 error, got {other:?}"),
        }
    }
}

/// Parquet requires the 4-byte little-endian length prefix on every
/// `Encoding::RLE` boolean data page (v1 and v2), including all-null pages
/// (`[0, 0, 0, 0]`).
#[test]
fn rle_boolean_pages_require_length_prefix() {
    use arrow_schema::DataType as D;
    use par1_format::errors::ParquetErrorKind;

    let optional = column(PhysicalType::BOOLEAN, 1, 0);
    let required = column(PhysicalType::BOOLEAN, 0, 0);
    let none = CompressionCodec::UNCOMPRESSED;
    let targets = [
        D::Boolean,
        D::Dictionary(Box::new(D::Int8), Box::new(D::Boolean)),
    ];

    let v1_optional = |values_section: &[u8]| {
        let mut body = v1_levels(&rle_run(4, 0));
        body.extend_from_slice(values_section);
        plain_v1(4, Encoding::RLE, &body)
    };
    let v2_optional = |values_section: &[u8]| {
        let levels = rle_run(4, 0);
        let mut chunk = Vec::new();
        encode_data_page_v2_header(
            &mut chunk,
            &DataPageV2Header {
                uncompressed_size: levels.len() + values_section.len(),
                compressed_size: levels.len() + values_section.len(),
                crc: None,
                num_values: 4,
                num_nulls: 4,
                num_rows: 4,
                encoding: Encoding::RLE,
                def_levels_byte_len: levels.len() as u32,
                rep_levels_byte_len: 0,
                is_compressed: false,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&levels);
        chunk.extend_from_slice(values_section);
        chunk
    };
    let v2_required = |values_section: &[u8]| {
        let mut chunk = Vec::new();
        encode_data_page_v2_header(
            &mut chunk,
            &DataPageV2Header {
                uncompressed_size: values_section.len(),
                compressed_size: values_section.len(),
                crc: None,
                num_values: 4,
                num_nulls: 0,
                num_rows: 4,
                encoding: Encoding::RLE,
                def_levels_byte_len: 0,
                rep_levels_byte_len: 0,
                is_compressed: false,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(values_section);
        chunk
    };

    // Truncated length prefix (0..=3 bytes) and overrun declared length must
    // fail with EOF across both v1 and v2, optional all-null and required.
    let invalid_sections: &[&[u8]] = &[&[], &[0], &[0, 0], &[0, 0, 0], &[5, 0, 0, 0, 0x02, 0x01]];
    for &section in invalid_sections {
        for target in &targets {
            for (label, chunk, col) in [
                ("v1 optional all-null", v1_optional(section), &optional),
                ("v2 optional all-null", v2_optional(section), &optional),
                (
                    "v1 required",
                    plain_v1(4, Encoding::RLE, section),
                    &required,
                ),
                ("v2 required", v2_required(section), &required),
            ] {
                let mut r = reader(chunk, col, &meta(4, none), target).unwrap();
                let err = r.read(4).unwrap_err();
                assert!(
                    matches!(err.kind(), ParquetErrorKind::EOF(_)),
                    "{label} target={target:?} section={section:?}: expected EOF, got {err:?}"
                );
            }
        }
    }

    // Valid 4-byte zero length prefix `[0, 0, 0, 0]` on all-null v1 and v2
    // pages decodes 4 nulls cleanly.
    for target in &targets {
        for (label, chunk) in [
            ("v1 optional all-null", v1_optional(&[0, 0, 0, 0])),
            ("v2 optional all-null", v2_optional(&[0, 0, 0, 0])),
        ] {
            let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
            let array = r.read(4).unwrap();
            assert_eq!(array.len(), 4, "{label} target={target:?}");
            assert_eq!(array.null_count(), 4, "{label} target={target:?}");
        }
    }

    // Valid non-null RLE boolean payload: 4-byte length = 2, bit-packed run
    // of 1 group (header 0x03) with LSB-first bits 0b1101 = [T, F, T, T].
    let valid_rle = &[2, 0, 0, 0, 0x03, 0b0000_1101];
    for (label, chunk) in [
        ("v1 required", plain_v1(4, Encoding::RLE, valid_rle)),
        ("v2 required", v2_required(valid_rle)),
    ] {
        let mut r = reader(chunk, &required, &meta(4, none), &D::Boolean).unwrap();
        let array = r.read(4).unwrap();
        let bools: Vec<Option<bool>> = array.as_boolean().iter().collect();
        assert_eq!(
            bools,
            vec![Some(true), Some(false), Some(true), Some(true)],
            "{label}"
        );
    }
}
