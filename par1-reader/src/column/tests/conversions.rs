//! The conversions of stored values to narrower or other Arrow values, at
//! the boundaries of their ranges: exact, checked, or wrapping as arrow-rs
//! does.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef};
use arrow_buffer::IntervalMonthDayNano;
use arrow_schema::{DataType, IntervalUnit};
use par1_format::errors::ParquetError;
use par1_format::types::{CompressionCodec, Encoding, Type as PhysicalType};

use super::hostile::{
    column, column_of_length, dictionary, int32s, meta, plain_v1, reader, rle_run, v1_levels,
};

fn int64s(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Reads the single PLAIN page `body` of `num_values` of a required column
/// `physical` as `target`.
fn read_page(
    physical: PhysicalType,
    length: i32,
    num_values: u32,
    body: &[u8],
    target: &DataType,
) -> Result<ArrayRef, ParquetError> {
    let column = column_of_length(physical, 0, 0, length);
    let mut r = reader(
        plain_v1(num_values, Encoding::PLAIN, body),
        &column,
        &meta(u64::from(num_values), CompressionCodec::UNCOMPRESSED),
        target,
    )?;
    r.read(num_values as usize)
}

#[test]
fn int64_decimals_as_decimal32_are_checked() {
    let target = DataType::Decimal32(9, 0);
    let fits = [i64::from(i32::MAX), i64::from(i32::MIN), 0, -1, 7];
    let a = read_page(PhysicalType::INT64, 0, 5, &int64s(&fits), &target).unwrap();
    let want: Vec<i32> = fits.iter().map(|&v| v as i32).collect();
    assert_eq!(a.as_primitive::<Decimal32Type>().values(), &want[..]);
    assert_eq!(a.data_type(), &target);

    let wide = [
        i64::from(i32::MAX) + 1,
        i64::from(i32::MIN) - 1,
        (1 << 40) + 7,
        i64::MAX,
        i64::MIN,
    ];
    for bad in wide {
        // PLAIN
        let err = read_page(PhysicalType::INT64, 0, 3, &int64s(&[1, bad, 2]), &target)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("column c") && err.contains(&bad.to_string()),
            "{err}"
        );

        // PLAIN with nulls
        let optional = column(PhysicalType::INT64, 1, 0);
        let mut body = v1_levels(&[rle_run(1, 1), rle_run(1, 0), rle_run(1, 1)].concat());
        body.extend(int64s(&[1, bad]));
        let mut r = reader(
            plain_v1(3, Encoding::PLAIN, &body),
            &optional,
            &meta(3, CompressionCodec::UNCOMPRESSED),
            &target,
        )
        .unwrap();
        let err = r.read(3).unwrap_err().to_string();
        assert!(err.contains(&bad.to_string()), "{err}");

        // A dictionary entry
        let required = column(PhysicalType::INT64, 0, 0);
        let mut chunk = dictionary(2, &int64s(&[5, bad]));
        chunk.extend(plain_v1(2, Encoding::RLE_DICTIONARY, &[1, 2, 0]));
        let mut r = reader(
            chunk,
            &required,
            &meta(2, CompressionCodec::UNCOMPRESSED),
            &target,
        )
        .unwrap();
        let err = r.read(2).unwrap_err().to_string();
        assert!(err.contains(&bad.to_string()), "{err}");
    }
}

#[test]
fn byte_decimals_wider_than_the_target_are_checked() {
    let target = DataType::Decimal32(9, 2);
    // FIXED_LEN_BYTE_ARRAY(8)
    let fits: Vec<u8> = [i64::from(i32::MAX), i64::from(i32::MIN), -1]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let a = read_page(PhysicalType::FIXED_LEN_BYTE_ARRAY, 8, 3, &fits, &target).unwrap();
    assert_eq!(
        a.as_primitive::<Decimal32Type>().values(),
        &[i32::MAX, i32::MIN, -1]
    );
    for bad in [i64::from(i32::MAX) + 1, i64::from(i32::MIN) - 1] {
        let body = [0i64.to_be_bytes(), bad.to_be_bytes()].concat();
        let err = read_page(PhysicalType::FIXED_LEN_BYTE_ARRAY, 8, 2, &body, &target)
            .unwrap_err()
            .to_string();
        let hex = format!("{:016x}", bad as u64);
        assert!(err.contains("column c") && err.contains(&hex), "{err}");
    }

    // BYTE_ARRAY of 5 bytes
    let values = |bytes: &[&[u8]]| -> Vec<u8> {
        bytes
            .iter()
            .flat_map(|b| [(b.len() as u32).to_le_bytes().as_slice(), b].concat())
            .collect()
    };
    let body = values(&[&[0, 0x7f, 0xff, 0xff, 0xff], &[0xff, 0x80, 0, 0, 0], &[]]);
    let a = read_page(PhysicalType::BYTE_ARRAY, 0, 3, &body, &target).unwrap();
    assert_eq!(
        a.as_primitive::<Decimal32Type>().values(),
        &[i32::MAX, i32::MIN, 0]
    );
    let body = values(&[&[1], &[1, 0, 0, 0, 0]]);
    let err = read_page(PhysicalType::BYTE_ARRAY, 0, 2, &body, &target)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("column c") && err.contains("0x0100000000"),
        "{err}"
    );
}

#[test]
fn int32_as_narrower_integers_wraps_as_arrow_rs() {
    // The targets of INT(8) and INT(16), whose values a conforming file
    // holds in range: one out of range keeps its low bits
    let body = int32s(&[127, -128, 128, -129, 255, 256, 65535, 65536]);
    let read = |target: DataType| read_page(PhysicalType::INT32, 0, 8, &body, &target).unwrap();
    assert_eq!(
        read(DataType::Int8).as_primitive::<Int8Type>().values(),
        &[127, -128, -128, 127, -1, 0, -1, 0]
    );
    assert_eq!(
        read(DataType::UInt8).as_primitive::<UInt8Type>().values(),
        &[127, 128, 128, 127, 255, 0, 255, 0]
    );
    assert_eq!(
        read(DataType::Int16).as_primitive::<Int16Type>().values(),
        &[127, -128, 128, -129, 255, 256, -1, 0]
    );
    assert_eq!(
        read(DataType::UInt16).as_primitive::<UInt16Type>().values(),
        &[127, 65408, 128, 65407, 255, 256, 65535, 0]
    );
}

#[test]
fn widening_conversions_are_exact_at_their_bounds() {
    let body = int32s(&[i32::MAX, i32::MIN, -1]);
    let a = read_page(PhysicalType::INT32, 0, 3, &body, &DataType::Date64).unwrap();
    assert_eq!(
        a.as_primitive::<Date64Type>().values(),
        &[
            i64::from(i32::MAX) * 86_400_000,
            i64::from(i32::MIN) * 86_400_000,
            -86_400_000
        ]
    );
    let a = read_page(PhysicalType::INT32, 0, 3, &body, &DataType::UInt32).unwrap();
    assert_eq!(
        a.as_primitive::<UInt32Type>().values(),
        &[i32::MAX as u32, 1 << 31, u32::MAX]
    );
    let a = read_page(
        PhysicalType::INT32,
        0,
        3,
        &body,
        &DataType::Decimal64(18, 0),
    )
    .unwrap();
    assert_eq!(
        a.as_primitive::<Decimal64Type>().values(),
        &[i64::from(i32::MAX), i64::from(i32::MIN), -1]
    );

    let body = int64s(&[i64::MAX, i64::MIN, -1]);
    let a = read_page(PhysicalType::INT64, 0, 3, &body, &DataType::UInt64).unwrap();
    assert_eq!(
        a.as_primitive::<UInt64Type>().values(),
        &[i64::MAX as u64, 1 << 63, u64::MAX]
    );
    let a = read_page(
        PhysicalType::INT64,
        0,
        3,
        &body,
        &DataType::Decimal128(38, 0),
    )
    .unwrap();
    assert_eq!(
        a.as_primitive::<Decimal128Type>().values(),
        &[i128::from(i64::MAX), i128::from(i64::MIN), -1]
    );

    // INTERVAL milliseconds as nanoseconds
    let body = [int32s(&[1, 2, i32::MAX]), int32s(&[-1, -2, i32::MIN])].concat();
    let target = DataType::Interval(IntervalUnit::MonthDayNano);
    let a = read_page(PhysicalType::FIXED_LEN_BYTE_ARRAY, 12, 2, &body, &target).unwrap();
    assert_eq!(
        a.as_primitive::<IntervalMonthDayNanoType>().values(),
        &[
            IntervalMonthDayNano::new(1, 2, i64::from(i32::MAX) * 1_000_000),
            IntervalMonthDayNano::new(-1, -2, i64::from(i32::MIN) * 1_000_000),
        ]
    );
}
