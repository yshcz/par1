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

/// The PLAIN `INTERVAL`s of `(months, days, millis)`.
fn intervals(values: &[(i32, i32, i32)]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| int32s(&<[i32; 3]>::from(v)))
        .collect()
}

#[test]
fn intervals_that_would_lose_a_part_are_errors() {
    use arrow_buffer::IntervalDayTime;
    let year_month = DataType::Interval(IntervalUnit::YearMonth);
    let day_time = DataType::Interval(IntervalUnit::DayTime);

    // Values whose dropped parts are zero read
    let body = intervals(&[(14, 0, 0), (-3, 0, 0), (i32::MAX, 0, 0)]);
    let a = read_page(
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
        12,
        3,
        &body,
        &year_month,
    )
    .unwrap();
    assert_eq!(
        a.as_primitive::<IntervalYearMonthType>().values(),
        &[14, -3, i32::MAX]
    );
    let body = intervals(&[(0, 3, 1500), (0, -1, -2), (0, i32::MIN, i32::MAX)]);
    let a = read_page(PhysicalType::FIXED_LEN_BYTE_ARRAY, 12, 3, &body, &day_time).unwrap();
    assert_eq!(
        a.as_primitive::<IntervalDayTimeType>().values(),
        &[
            IntervalDayTime::new(3, 1500),
            IntervalDayTime::new(-1, -2),
            IntervalDayTime::new(i32::MIN, i32::MAX)
        ]
    );

    // A value that would lose a part fails, naming the column, the value
    // and the part
    let cases = [
        (&year_month, (5, 1, 0), "days and milliseconds"),
        (&year_month, (5, 0, -1), "days and milliseconds"),
        (&day_time, (1, 0, 0), "months"),
        (&day_time, (-1, 7, 8), "months"),
    ];
    for (target, bad, part) in cases {
        let body = intervals(&[(0, 0, 0), bad, (0, 0, 0)]);
        let e = read_page(PhysicalType::FIXED_LEN_BYTE_ARRAY, 12, 3, &body, target)
            .unwrap_err()
            .to_string();
        let value = format!(
            "{} months, {} days and {} milliseconds",
            bad.0, bad.1, bad.2
        );
        assert!(
            e.contains("column c") && e.contains(&value) && e.contains(part),
            "{e}"
        );

        // In a dictionary, whose values are checked when its page is
        // decoded
        let column = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 1, 0, 12);
        let mut chunk = dictionary(2, &intervals(&[(0, 0, 0), bad]));
        let mut page = v1_levels(&rle_run(2, 1));
        page.push(1);
        page.extend(rle_run(2, 0));
        chunk.extend(plain_v1(2, Encoding::RLE_DICTIONARY, &page));
        let mut r = reader(
            chunk,
            &column,
            &meta(2, CompressionCodec::UNCOMPRESSED),
            target,
        )
        .unwrap();
        let e = r.read(2).unwrap_err().to_string();
        assert!(e.contains(&value) && e.contains(part), "{e}");
    }
}

/// The PLAIN INT96 of a Julian day and the nanoseconds of the day.
fn int96(day: i32, nanos: i64) -> Vec<u8> {
    [nanos.to_le_bytes().as_slice(), &day.to_le_bytes()].concat()
}

#[test]
fn int96_below_the_unit_rounds_toward_negative_infinity() {
    use arrow_schema::TimeUnit;
    const EPOCH: i32 = 2_440_588;
    const DAY: i64 = 86_400_000_000_000;
    // Before and after the epoch, at the edges of a day; the last with
    // nanoseconds of day out of a day, as some writers store them
    let values = [
        (EPOCH, 0),
        (EPOCH, 1),
        (EPOCH, 999_999_999),
        (EPOCH - 1, DAY - 1),
        (EPOCH - 1, 1),
        (EPOCH - 1, 0),
        (EPOCH - 100_000, 123_456_789_012),
        (EPOCH + 100_000, 987_654_321_987),
        (EPOCH, -1),
        (EPOCH, -1_500_000_001),
        (EPOCH, DAY + 1),
    ];
    let body: Vec<u8> = values.iter().flat_map(|&(d, n)| int96(d, n)).collect();
    for (unit, per) in [
        (TimeUnit::Second, 1_000_000_000i64),
        (TimeUnit::Millisecond, 1_000_000),
        (TimeUnit::Microsecond, 1_000),
        (TimeUnit::Nanosecond, 1),
    ] {
        let target = DataType::Timestamp(unit, None);
        let a = read_page(PhysicalType::INT96, 0, values.len() as u32, &body, &target).unwrap();
        let got: Vec<i64> = match unit {
            TimeUnit::Second => a.as_primitive::<TimestampSecondType>().values().to_vec(),
            TimeUnit::Millisecond => a
                .as_primitive::<TimestampMillisecondType>()
                .values()
                .to_vec(),
            TimeUnit::Microsecond => a
                .as_primitive::<TimestampMicrosecondType>()
                .values()
                .to_vec(),
            TimeUnit::Nanosecond => a
                .as_primitive::<TimestampNanosecondType>()
                .values()
                .to_vec(),
        };
        for (&(day, nanos), got) in values.iter().zip(got) {
            let exact = i128::from(day - EPOCH) * i128::from(DAY) + i128::from(nanos);
            let want = exact.div_euclid(i128::from(per));
            assert_eq!(i128::from(got), want, "{unit:?} {day} {nanos}");
            // Never later than the stored instant
            assert!(i128::from(got) * i128::from(per) <= exact);
        }
    }

    // Out of the range of the unit: an error, not a wrapped value
    for (unit, day) in [
        (TimeUnit::Nanosecond, EPOCH + 110_000),
        (TimeUnit::Nanosecond, EPOCH - 110_000),
        (TimeUnit::Microsecond, i32::MAX),
        (TimeUnit::Second, i32::MAX),
    ] {
        let target = DataType::Timestamp(unit, None);
        let ok = read_page(PhysicalType::INT96, 0, 1, &int96(day, 0), &target).is_ok();
        assert_eq!(ok, unit == TimeUnit::Second, "{unit:?} {day}");
    }
}
