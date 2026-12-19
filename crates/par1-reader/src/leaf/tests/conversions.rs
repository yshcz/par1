//! The conversions of stored values to narrower or other Arrow values, at
//! the boundaries of their ranges: exact, checked, or wrapping as arrow-rs
//! does.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef};
use arrow_buffer::IntervalMonthDayNano;
use arrow_schema::{DataType, IntervalUnit};
use par1_format::errors::ParquetError;
use par1_format::types::{CompressionCodec, Encoding, PhysicalType};

use super::hostile::{
    bytes_section, column, column_of_length, dictionary, int32s, meta, plain_v1, reader, rle_run,
    v1_levels,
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

        // A dictionary entry that a row selects
        let required = column(PhysicalType::INT64, 0, 0);
        let mut chunk = dictionary(2, &int64s(&[5, bad]));
        chunk.extend(indices_page(&[(1, 0), (1, 1)]));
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

    // INTERVAL unsigned u32 milliseconds widened losslessly to i64 nanoseconds
    let u32_intervals = |rows: &[(i32, i32, u32)]| -> Vec<u8> {
        rows.iter()
            .flat_map(|&(m, d, ms)| [m.to_le_bytes(), d.to_le_bytes(), ms.to_le_bytes()].concat())
            .collect()
    };
    let body = u32_intervals(&[
        (0, 0, 0),
        (1, 2, i32::MAX as u32),
        (-1, -2, i32::MAX as u32 + 1),
        (0, 0, u32::MAX),
    ]);
    let target = DataType::Interval(IntervalUnit::MonthDayNano);
    let a = read_page(PhysicalType::FIXED_LEN_BYTE_ARRAY, 12, 4, &body, &target).unwrap();
    assert_eq!(
        a.as_primitive::<IntervalMonthDayNanoType>().values(),
        &[
            IntervalMonthDayNano::new(0, 0, 0),
            IntervalMonthDayNano::new(1, 2, i64::from(i32::MAX) * 1_000_000),
            IntervalMonthDayNano::new(-1, -2, (i64::from(i32::MAX) + 1) * 1_000_000),
            IntervalMonthDayNano::new(0, 0, i64::from(u32::MAX) * 1_000_000),
        ]
    );
}

/// The PLAIN `INTERVAL`s of `(months, days, millis)`.
/// PLAIN byte arrays.
fn byte_arrays(values: &[&[u8]]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|b| [(b.len() as u32).to_le_bytes().as_slice(), b].concat())
        .collect()
}

/// A decimal of more than 64 bytes is an error, in every encoding: a
/// `FIXED_LEN_BYTE_ARRAY` decimal column of such a length when the reader is
/// made, a `BYTE_ARRAY` value when it is read (or its dictionary page is);
/// one of 64 bytes reads.
#[test]
fn decimals_of_more_than_64_bytes_are_errors() {
    let target = DataType::Decimal128(38, 0);
    for length in [64usize, 65, 16384] {
        let flba = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 0, 0, length as i32);
        let r = reader(
            plain_v1(1, Encoding::PLAIN, &vec![0xff; length]),
            &flba,
            &meta(1, CompressionCodec::UNCOMPRESSED),
            &target,
        );
        match length {
            64 => {
                let a = r.unwrap().read(1).unwrap();
                assert_eq!(a.as_primitive::<Decimal128Type>().values(), &[-1]);
            }
            _ => {
                let e = r.unwrap_err().to_string();
                assert!(
                    e.contains("column c") && e.contains(&length.to_string()),
                    "{e}"
                );
            }
        }
    }
    // A FixedSizeBinary of any length reads
    let flba = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 0, 0, 65);
    let target_binary = DataType::FixedSizeBinary(65);
    let r = reader(
        plain_v1(1, Encoding::PLAIN, &[1; 65]),
        &flba,
        &meta(1, CompressionCodec::UNCOMPRESSED),
        &target_binary,
    );
    assert_eq!(r.unwrap().read(1).unwrap().len(), 1);

    let (fits, long) = (vec![0xffu8; 64], vec![0u8; 65]);
    let required = column(PhysicalType::BYTE_ARRAY, 0, 0);
    let read = |chunk: Vec<u8>| -> Result<ArrayRef, ParquetError> {
        reader(
            chunk,
            &required,
            &meta(2, CompressionCodec::UNCOMPRESSED),
            &target,
        )?
        .read(2)
    };
    for encoding in [
        Encoding::PLAIN,
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
    ] {
        let section = |values: &[&[u8]]| match encoding {
            Encoding::PLAIN => byte_arrays(values),
            e => bytes_section(values, e),
        };
        let a = read(plain_v1(2, encoding, &section(&[&fits, &[1]]))).unwrap();
        assert_eq!(a.as_primitive::<Decimal128Type>().values(), &[-1, 1]);
        let e = read(plain_v1(2, encoding, &section(&[&[1], &long])))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("column c") && e.contains("65 bytes"),
            "{encoding} {e}"
        );
    }
    // In a dictionary page
    let mut chunk = dictionary(2, &byte_arrays(&[&[1], &long]));
    chunk.extend(plain_v1(2, Encoding::RLE_DICTIONARY, &[1, 4, 0]));
    let e = read(chunk).unwrap_err().to_string();
    assert!(e.contains("column c") && e.contains("65 bytes"), "{e}");
}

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

        // In a dictionary, when a row selects it
        let column = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 1, 0, 12);
        let mut chunk = dictionary(2, &intervals(&[(0, 0, 0), bad]));
        let mut page = v1_levels(&rle_run(2, 1));
        page.push(1);
        page.extend(rle_run(1, 0));
        page.extend(rle_run(1, 1));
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

/// A dictionary-encoded page of a required column: indices of bit width 1,
/// in runs of `(count, index)`.
fn indices_page(runs: &[(u64, u8)]) -> Vec<u8> {
    let mut body = vec![1u8];
    for &(count, index) in runs {
        body.extend(rle_run(count, index));
    }
    let n: u64 = runs.iter().map(|r| r.0).sum();
    plain_v1(n as u32, Encoding::RLE_DICTIONARY, &body)
}

/// A value of a lossy conversion fails the read that returns it, never one
/// that only skips it, nor a dictionary entry that no row read selects:
/// whatever the page layout and the pattern of reads and skips, and read as
/// an Arrow dictionary too.
#[test]
fn lossy_values_fail_only_the_reads_that_return_them() {
    let year_month = DataType::Interval(IntervalUnit::YearMonth);
    let flba = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 0, 0, 12);
    let chunk = |entries: &[(i32, i32, i32)], pages: &[Vec<u8>]| {
        let mut chunk = dictionary(entries.len() as u32, &intervals(entries));
        pages.iter().for_each(|p| chunk.extend_from_slice(p));
        chunk
    };
    let months = |a: &ArrayRef| a.as_primitive::<IntervalYearMonthType>().values().to_vec();
    let open = |chunk: &[u8], target: &DataType| {
        reader(
            chunk.to_vec(),
            &flba,
            &meta(4, CompressionCodec::UNCOMPRESSED),
            target,
        )
        .unwrap()
    };
    let entries = [(5, 0, 0), (1, 7, 0)];
    let lost = "1 months, 7 days and 0 milliseconds";

    // Entry 1 would lose its days; no row selects it
    let unused = chunk(&entries, &[indices_page(&[(4, 0)])]);
    assert_eq!(months(&open(&unused, &year_month).read(4).unwrap()), [5; 4]);
    let mut r = open(&unused, &year_month);
    assert_eq!(r.skip(1).unwrap(), 1);
    assert_eq!(months(&r.read(4).unwrap()), [5; 3]);
    assert_eq!(open(&unused, &year_month).skip(4).unwrap(), 4);
    let as_dict = DataType::Dictionary(Box::new(DataType::Int8), Box::new(year_month.clone()));
    let a = open(&unused, &as_dict).read(4).unwrap();
    let d = a.as_dictionary::<Int8Type>();
    assert_eq!(d.keys().values(), &[0; 4]);
    assert_eq!(months(d.values()), [5]);

    // Row 2 selects it: the reads that return row 2 fail, the others not
    let pages = [indices_page(&[(2, 0)]), indices_page(&[(1, 1), (1, 0)])];
    let used = chunk(&entries, &pages);
    for target in [&year_month, &as_dict] {
        let e = open(&used, target).read(4).unwrap_err().to_string();
        assert!(e.contains("column c") && e.contains(lost), "{e}");
        let mut r = open(&used, target);
        assert_eq!(r.read(2).unwrap().len(), 2);
        assert_eq!(r.skip(1).unwrap(), 1);
        assert_eq!(r.read(1).unwrap().len(), 1);
        let mut r = open(&used, target);
        assert_eq!(r.skip(2).unwrap(), 2);
        assert!(r.read(1).is_err());
    }
    let one_page = chunk(&entries, &[indices_page(&[(2, 0), (1, 1), (1, 0)])]);
    let mut r = open(&one_page, &year_month);
    assert_eq!(months(&r.read(2).unwrap()), [5, 5]);
    assert_eq!(r.skip(1).unwrap(), 1);
    assert_eq!(months(&r.read(1).unwrap()), [5]);
    assert!(open(&one_page, &as_dict).read(3).is_err());

    // PLAIN: a value skipped does not fail
    let plain = plain_v1(
        4,
        Encoding::PLAIN,
        &intervals(&[(5, 0, 0), (1, 7, 0), (6, 0, 0), (7, 0, 0)]),
    );
    let mut r = open(&plain, &year_month);
    assert_eq!(months(&r.read(1).unwrap()), [5]);
    assert_eq!(r.skip(1).unwrap(), 1);
    assert_eq!(months(&r.read(2).unwrap()), [6, 7]);
    let e = open(&plain, &year_month).read(2).unwrap_err().to_string();
    assert!(e.contains(lost), "{e}");

    // An INT64 decimal read as `Decimal32`: an entry out of range that no
    // row selects
    let int64 = column(PhysicalType::INT64, 0, 0);
    let target = DataType::Decimal32(9, 0);
    let mut chunk = dictionary(2, &int64s(&[5, 1 << 40]));
    chunk.extend(indices_page(&[(4, 0)]));
    let mut r = reader(
        chunk,
        &int64,
        &meta(4, CompressionCodec::UNCOMPRESSED),
        &target,
    )
    .unwrap();
    let a = r.read(4).unwrap();
    assert_eq!(a.as_primitive::<Decimal32Type>().values(), &[5; 4]);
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

#[test]
fn interval_month_day_nano_decodes_unsigned_millis_across_encodings() {
    use arrow_buffer::IntervalDayTime;

    let encode_raw = |rows: &[(i32, i32, u32)]| -> Vec<[u8; 12]> {
        rows.iter()
            .map(|&(m, d, ms)| {
                let mut out = [0u8; 12];
                out[0..4].copy_from_slice(&m.to_le_bytes());
                out[4..8].copy_from_slice(&d.to_le_bytes());
                out[8..12].copy_from_slice(&ms.to_le_bytes());
                out
            })
            .collect()
    };

    let mdn_samples: &[(i32, i32, u32)] = &[
        (0, 0, 0),
        (1, 2, 3_000),
        (1, 2, i32::MAX as u32),
        (0, 0, i32::MAX as u32 + 1),
        (0, 0, 2_520_000_000),
        (0, 0, 3_000_000_000),
        (0, 0, u32::MAX),
    ];
    let mdn_expected: Vec<IntervalMonthDayNano> = mdn_samples
        .iter()
        .map(|&(m, d, ms)| IntervalMonthDayNano::new(m, d, i64::from(ms) * 1_000_000))
        .collect();
    let raw = encode_raw(mdn_samples);
    let plain_bytes: Vec<u8> = raw.iter().flat_map(|b| *b).collect();
    let refs: Vec<&[u8]> = raw.iter().map(|b| b.as_slice()).collect();
    let mdn_target = DataType::Interval(IntervalUnit::MonthDayNano);
    let flba_req = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 0, 0, 12);

    // PLAIN, BYTE_STREAM_SPLIT, DELTA_BYTE_ARRAY
    for (encoding, section) in [
        (Encoding::PLAIN, plain_bytes.clone()),
        (
            Encoding::BYTE_STREAM_SPLIT,
            bytes_section(&refs, Encoding::BYTE_STREAM_SPLIT),
        ),
        (
            Encoding::DELTA_BYTE_ARRAY,
            bytes_section(&refs, Encoding::DELTA_BYTE_ARRAY),
        ),
    ] {
        let mut r = reader(
            plain_v1(mdn_samples.len() as u32, encoding, &section),
            &flba_req,
            &meta(mdn_samples.len() as u64, CompressionCodec::UNCOMPRESSED),
            &mdn_target,
        )
        .unwrap();
        let a = r.read(mdn_samples.len()).unwrap();
        assert_eq!(
            a.as_primitive::<IntervalMonthDayNanoType>().values(),
            &mdn_expected[..],
            "{encoding:?}"
        );
    }

    // Nullable PLAIN with interleaved NULLs
    let flba_opt = column_of_length(PhysicalType::FIXED_LEN_BYTE_ARRAY, 1, 0, 12);
    let mut opt_levels = Vec::new();
    for i in 0..mdn_samples.len() {
        opt_levels.extend(rle_run(1, 1));
        if i % 2 == 0 {
            opt_levels.extend(rle_run(1, 0));
        }
    }
    let total_opt = mdn_samples.len() + mdn_samples.len().div_ceil(2);
    let mut opt_body = v1_levels(&opt_levels);
    opt_body.extend_from_slice(&plain_bytes);
    let mut r = reader(
        plain_v1(total_opt as u32, Encoding::PLAIN, &opt_body),
        &flba_opt,
        &meta(total_opt as u64, CompressionCodec::UNCOMPRESSED),
        &mdn_target,
    )
    .unwrap();
    let a = r.read(total_opt).unwrap();
    let arr = a.as_primitive::<IntervalMonthDayNanoType>();
    let mut idx = 0usize;
    for (i, &want) in mdn_expected.iter().enumerate() {
        assert!(!arr.is_null(idx));
        assert_eq!(arr.value(idx), want);
        idx += 1;
        if i % 2 == 0 {
            assert!(arr.is_null(idx));
            idx += 1;
        }
    }

    // RLE_DICTIONARY (both flat MonthDayNano and Arrow Dictionary<Int8, MonthDayNano>)
    let mut dict_chunk = dictionary(mdn_samples.len() as u32, &plain_bytes);
    let mut idx_body = vec![3u8]; // bit width 3 covers 0..7
    for i in 0..mdn_samples.len() {
        idx_body.extend(rle_run(1, i as u8));
    }
    dict_chunk.extend(plain_v1(
        mdn_samples.len() as u32,
        Encoding::RLE_DICTIONARY,
        &idx_body,
    ));
    let mut r = reader(
        dict_chunk.clone(),
        &flba_req,
        &meta(mdn_samples.len() as u64, CompressionCodec::UNCOMPRESSED),
        &mdn_target,
    )
    .unwrap();
    let a = r.read(mdn_samples.len()).unwrap();
    assert_eq!(
        a.as_primitive::<IntervalMonthDayNanoType>().values(),
        &mdn_expected[..],
        "RLE_DICTIONARY flat"
    );

    let dict_target = DataType::Dictionary(Box::new(DataType::Int8), Box::new(mdn_target));
    let mut r = reader(
        dict_chunk,
        &flba_req,
        &meta(mdn_samples.len() as u64, CompressionCodec::UNCOMPRESSED),
        &dict_target,
    )
    .unwrap();
    let a = r.read(mdn_samples.len()).unwrap();
    let d = a.as_dictionary::<Int8Type>();
    assert_eq!(
        d.values()
            .as_primitive::<IntervalMonthDayNanoType>()
            .values(),
        &mdn_expected[..],
        "RLE_DICTIONARY Arrow dictionary"
    );

    // Control: explicit Interval(DayTime) keeps signed i32 milliseconds across
    // all encodings so DayTime retargeting remains compatible with arrow-rs.
    let dt_samples: &[(i32, i32, u32)] = &[
        (0, 0, 0),
        (0, 2, i32::MAX as u32),
        (0, -1, i32::MAX as u32 + 1),
        (0, 0, 3_000_000_000),
        (0, 0, u32::MAX),
    ];
    let dt_expected: Vec<IntervalDayTime> = dt_samples
        .iter()
        .map(|&(_, d, ms)| IntervalDayTime::new(d, ms.cast_signed()))
        .collect();
    let dt_raw = encode_raw(dt_samples);
    let dt_plain: Vec<u8> = dt_raw.iter().flat_map(|b| *b).collect();
    let dt_refs: Vec<&[u8]> = dt_raw.iter().map(|b| b.as_slice()).collect();
    let dt_target = DataType::Interval(IntervalUnit::DayTime);

    for (encoding, section) in [
        (Encoding::PLAIN, dt_plain.clone()),
        (
            Encoding::BYTE_STREAM_SPLIT,
            bytes_section(&dt_refs, Encoding::BYTE_STREAM_SPLIT),
        ),
        (
            Encoding::DELTA_BYTE_ARRAY,
            bytes_section(&dt_refs, Encoding::DELTA_BYTE_ARRAY),
        ),
    ] {
        let mut r = reader(
            plain_v1(dt_samples.len() as u32, encoding, &section),
            &flba_req,
            &meta(dt_samples.len() as u64, CompressionCodec::UNCOMPRESSED),
            &dt_target,
        )
        .unwrap();
        let a = r.read(dt_samples.len()).unwrap();
        assert_eq!(
            a.as_primitive::<IntervalDayTimeType>().values(),
            &dt_expected[..],
            "DayTime {encoding:?}"
        );
    }
    let mut dt_dict = dictionary(dt_samples.len() as u32, &dt_plain);
    let mut dt_idx = vec![3u8];
    for i in 0..dt_samples.len() {
        dt_idx.extend(rle_run(1, i as u8));
    }
    dt_dict.extend(plain_v1(
        dt_samples.len() as u32,
        Encoding::RLE_DICTIONARY,
        &dt_idx,
    ));
    let mut r = reader(
        dt_dict,
        &flba_req,
        &meta(dt_samples.len() as u64, CompressionCodec::UNCOMPRESSED),
        &dt_target,
    )
    .unwrap();
    let a = r.read(dt_samples.len()).unwrap();
    assert_eq!(
        a.as_primitive::<IntervalDayTimeType>().values(),
        &dt_expected[..],
        "DayTime RLE_DICTIONARY"
    );
}
