//! Random Arrow arrays of every type the tests write, and the writer
//! settings they are written with.

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::*;
use arrow_buffer::{Buffer, IntervalDayTime, NullBuffer, ScalarBuffer, i256};
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use parquet::basic::{Encoding, Type as PhysicalType};
use rand::prelude::*;

/// The types read from files of the arrow-rs writer, with their values.
pub(super) fn arrow_rs_types() -> Vec<DataType> {
    use DataType::*;
    let utc = || Some("UTC".into());
    vec![
        Boolean,
        Int8,
        Int16,
        Int32,
        Int64,
        UInt8,
        UInt16,
        UInt32,
        UInt64,
        Float16,
        Float32,
        Float64,
        Date32,
        Date64,
        Time32(TimeUnit::Second),
        Time32(TimeUnit::Millisecond),
        Time64(TimeUnit::Microsecond),
        Time64(TimeUnit::Nanosecond),
        Timestamp(TimeUnit::Second, None),
        Timestamp(TimeUnit::Millisecond, utc()),
        Timestamp(TimeUnit::Microsecond, None),
        Timestamp(TimeUnit::Nanosecond, utc()),
        Duration(TimeUnit::Second),
        Duration(TimeUnit::Millisecond),
        Duration(TimeUnit::Microsecond),
        Duration(TimeUnit::Nanosecond),
        Decimal32(7, 2),
        Decimal64(15, 3),
        Decimal128(5, 1),
        Decimal128(15, 2),
        Decimal128(30, 5),
        Decimal256(40, 4),
        Decimal256(70, 0),
        Utf8,
        LargeUtf8,
        Utf8View,
        Binary,
        LargeBinary,
        BinaryView,
        FixedSizeBinary(5),
        FixedSizeBinary(16),
        Interval(IntervalUnit::YearMonth),
        Interval(IntervalUnit::DayTime),
        Null,
    ]
}

/// The types read from files of the par1 writer.
pub(super) fn par1_types() -> Vec<DataType> {
    use DataType::*;
    vec![
        Boolean,
        Int16,
        Int32,
        Int64,
        UInt32,
        UInt64,
        Float32,
        Float64,
        Date32,
        Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        Decimal128(9, 2),
        Decimal128(25, 3),
        Utf8,
        LargeUtf8,
        Utf8View,
        Binary,
        BinaryView,
        FixedSizeBinary(3),
    ]
}

/// A random string of a random length, mostly ASCII, some of it longer than
/// the 12 bytes that a view inlines.
fn string(rng: &mut StdRng) -> String {
    let len = *[0, 1, 3, 11, 12, 13, 30].choose(rng).unwrap();
    (0..len)
        .map(|_| match rng.random_range(0..20) {
            0 => 'é',
            1 => '漢',
            2 => '🦀',
            _ => rng.random_range(b'a'..=b'z') as char,
        })
        .collect()
}

fn bytes(rng: &mut StdRng, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.random()).collect()
}

/// `len` random slots of the indices of a pool of `distinct` values, null
/// with probability `null_p`.
fn slots(rng: &mut StdRng, len: usize, distinct: usize, null_p: f64) -> Vec<Option<usize>> {
    (0..len)
        .map(|_| (!rng.random_bool(null_p)).then(|| rng.random_range(0..distinct)))
        .collect()
}

/// A random array of `data_type` of `len` slots: nulls with probability
/// `null_p`, values from a pool of `distinct`, so that dictionaries fit or
/// overflow.
pub(super) fn array(
    rng: &mut StdRng,
    data_type: &DataType,
    len: usize,
    null_p: f64,
    distinct: usize,
) -> ArrayRef {
    let distinct = distinct.max(1);
    let pool: Vec<u64> = (0..distinct).map(|_| rng.random()).collect();
    let slots = slots(rng, len, distinct, null_p);

    macro_rules! prim {
        ($t:ty, $f:expr) => {{
            let f = $f;
            let a: PrimitiveArray<$t> = slots.iter().map(|s| s.map(|i| f(pool[i]))).collect();
            Arc::new(a.with_data_type(data_type.clone())) as ArrayRef
        }};
    }

    use DataType as D;
    match data_type {
        D::Boolean => {
            let a: BooleanArray = slots.iter().map(|s| s.map(|i| pool[i] & 1 == 1)).collect();
            Arc::new(a)
        }
        D::Int8 => prim!(Int8Type, |v: u64| v as i8),
        D::Int16 => prim!(Int16Type, |v: u64| v as i16),
        D::Int32 => prim!(Int32Type, |v: u64| v as i32),
        D::Int64 => prim!(Int64Type, |v: u64| v as i64),
        D::UInt8 => prim!(UInt8Type, |v: u64| v as u8),
        D::UInt16 => prim!(UInt16Type, |v: u64| v as u16),
        D::UInt32 => prim!(UInt32Type, |v: u64| v as u32),
        D::UInt64 => prim!(UInt64Type, |v: u64| v),
        D::Float16 => {
            // Finite values only: a NaN is not equal to itself
            let bits: Vec<u16> = slots
                .iter()
                .map(|s| s.map_or(0, |i| pool[i] as u16 & 0x7bff))
                .collect();
            let nulls = NullBuffer::from(slots.iter().map(Option::is_some).collect::<Vec<_>>());
            let values = ScalarBuffer::new(Buffer::from_vec(bits), 0, len);
            Arc::new(Float16Array::new(values, Some(nulls)))
        }
        D::Float32 => prim!(Float32Type, |v: u64| (v % 1_000_000) as f32 / 7.0),
        D::Float64 => prim!(Float64Type, |v: u64| (v % 1_000_000_000) as f64 / 7.0),
        D::Date32 => prim!(Date32Type, |v: u64| (v % 100_000) as i32),
        D::Date64 => prim!(Date64Type, |v: u64| (v % 100_000) as i64 * 86_400_000),
        D::Time32(TimeUnit::Second) => prim!(Time32SecondType, |v: u64| (v % 86_400) as i32),
        D::Time32(_) => prim!(Time32MillisecondType, |v: u64| (v % 86_400_000) as i32),
        D::Time64(TimeUnit::Microsecond) => {
            prim!(Time64MicrosecondType, |v: u64| (v % 86_400_000_000) as i64)
        }
        D::Time64(_) => prim!(Time64NanosecondType, |v: u64| (v % 86_400_000_000_000)
            as i64),
        D::Timestamp(TimeUnit::Second, _) => prim!(TimestampSecondType, |v: u64| v as i64 >> 20),
        D::Timestamp(TimeUnit::Millisecond, _) => {
            prim!(TimestampMillisecondType, |v: u64| v as i64 >> 10)
        }
        D::Timestamp(TimeUnit::Microsecond, _) => {
            prim!(TimestampMicrosecondType, |v: u64| v as i64)
        }
        D::Timestamp(TimeUnit::Nanosecond, _) => prim!(TimestampNanosecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Second) => prim!(DurationSecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Millisecond) => prim!(DurationMillisecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Microsecond) => prim!(DurationMicrosecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Nanosecond) => prim!(DurationNanosecondType, |v: u64| v as i64),
        D::Decimal32(p, _) => {
            let m = 10i64.pow(u32::from(*p));
            prim!(Decimal32Type, move |v: u64| (v as i64 % m) as i32)
        }
        D::Decimal64(p, _) => {
            let m = 10i64.pow(u32::from(*p));
            prim!(Decimal64Type, move |v: u64| v as i64 % m)
        }
        D::Decimal128(p, _) => {
            let m = 10i128.pow(u32::from(*p).min(36));
            prim!(Decimal128Type, move |v: u64| (i128::from(v as i64)
                * 0x1_0000_0001)
                % m)
        }
        D::Decimal256(_, _) => prim!(Decimal256Type, |v: u64| {
            i256::from_i128(i128::from(v as i64)).wrapping_mul(i256::from_i128(1 << 100))
        }),
        D::Utf8 | D::LargeUtf8 | D::Utf8View => {
            let strings: Vec<String> = (0..distinct).map(|_| string(rng)).collect();
            let values = slots.iter().map(|s| s.map(|i| strings[i].as_str()));
            match data_type {
                D::Utf8 => Arc::new(values.collect::<StringArray>()),
                D::LargeUtf8 => Arc::new(values.collect::<LargeStringArray>()),
                _ => Arc::new(values.collect::<StringViewArray>()),
            }
        }
        D::Binary | D::LargeBinary | D::BinaryView => {
            let blobs: Vec<Vec<u8>> = (0..distinct)
                .map(|_| {
                    let len = rng.random_range(0..40);
                    bytes(rng, len)
                })
                .collect();
            let values = slots.iter().map(|s| s.map(|i| blobs[i].as_slice()));
            match data_type {
                D::Binary => Arc::new(values.collect::<BinaryArray>()),
                D::LargeBinary => Arc::new(values.collect::<LargeBinaryArray>()),
                _ => Arc::new(values.collect::<BinaryViewArray>()),
            }
        }
        D::FixedSizeBinary(w) => {
            let blobs: Vec<Vec<u8>> = (0..distinct).map(|_| bytes(rng, *w as usize)).collect();
            let values = slots.iter().map(|s| s.map(|i| blobs[i].as_slice()));
            Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(values, *w).unwrap())
        }
        D::Interval(IntervalUnit::YearMonth) => prim!(IntervalYearMonthType, |v: u64| v as i32),
        D::Interval(_) => prim!(IntervalDayTimeType, |v: u64| IntervalDayTime::new(
            v as i32,
            (v >> 32) as i32
        )),
        D::Null => Arc::new(NullArray::new(len)),
        other => panic!("no generator for {other}"),
    }
}

/// The codecs of the tests, for both writers.
pub(super) const CODECS: [&str; 7] = [
    "uncompressed",
    "snappy",
    "gzip",
    "lz4",
    "lz4_raw",
    "zstd",
    "brotli",
];

/// Writer settings, chosen at random.
#[derive(Debug, Clone)]
pub(super) struct Settings {
    pub(super) v2: bool,
    pub(super) dictionary: bool,
    pub(super) dictionary_page_size: usize,
    pub(super) data_page_size: usize,
    pub(super) page_rows: usize,
    pub(super) write_batch: usize,
    pub(super) codec: &'static str,
    pub(super) row_group_rows: usize,
    /// `RLE` booleans (else PLAIN).
    pub(super) rle_booleans: bool,
    /// A required column, where the array has no nulls.
    pub(super) required: bool,
    /// The encoding of the values (the fallback of a dictionary), instead
    /// of PLAIN (or `RLE` booleans).
    pub(super) encoding: Option<Encoding>,
}

impl Settings {
    pub(super) fn random(rng: &mut StdRng) -> Self {
        Self {
            v2: rng.random_bool(0.5),
            dictionary: rng.random_bool(0.7),
            dictionary_page_size: *[64, 512, 1 << 20].choose(rng).unwrap(),
            data_page_size: *[64, 300, 4096, 1 << 20].choose(rng).unwrap(),
            page_rows: *[7, 50, 1000, 20_000].choose(rng).unwrap(),
            write_batch: *[3, 17, 64, 1024].choose(rng).unwrap(),
            codec: CODECS.choose(rng).unwrap(),
            row_group_rows: *[300, 1000, 1 << 20].choose(rng).unwrap(),
            rle_booleans: rng.random_bool(0.5),
            required: rng.random_bool(0.5),
            encoding: None,
        }
    }
}

/// The physical type that the arrow-rs writer stores a column of
/// `data_type` as.
pub(super) fn physical_of(data_type: &DataType) -> PhysicalType {
    let schema =
        arrow_schema::Schema::new(vec![arrow_schema::Field::new("c", data_type.clone(), true)]);
    let descriptor = parquet::arrow::ArrowSchemaConverter::new()
        .convert(&schema)
        .unwrap();
    descriptor.column(0).physical_type()
}

/// The encodings besides PLAIN and the dictionary that the format allows
/// for the values of `physical`.
pub(super) fn other_encodings(physical: PhysicalType) -> &'static [Encoding] {
    use Encoding as E;
    use PhysicalType as T;
    match physical {
        T::INT32 | T::INT64 => &[E::DELTA_BINARY_PACKED, E::BYTE_STREAM_SPLIT],
        T::FLOAT | T::DOUBLE => &[E::BYTE_STREAM_SPLIT],
        T::BYTE_ARRAY => &[E::DELTA_LENGTH_BYTE_ARRAY, E::DELTA_BYTE_ARRAY],
        T::FIXED_LEN_BYTE_ARRAY => &[E::DELTA_BYTE_ARRAY, E::BYTE_STREAM_SPLIT],
        T::BOOLEAN | T::INT96 => &[],
    }
}
