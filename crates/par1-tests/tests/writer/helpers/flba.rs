//! Values of the fixed-length byte array types, by id.

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use parquet::basic::{ConvertedType, LogicalType, SortOrder};
use parquet::schema::types::ColumnDescriptor;
use rand::RngExt;
use rand::rngs::StdRng;

pub type F16 = <Float16Type as ArrowPrimitiveType>::Native;
pub type DayTime = <IntervalDayTimeType as ArrowPrimitiveType>::Native;

pub fn flba_types() -> Vec<DataType> {
    use DataType::*;

    vec![
        FixedSizeBinary(1),
        FixedSizeBinary(3),
        FixedSizeBinary(8),
        FixedSizeBinary(12),
        FixedSizeBinary(16),
        FixedSizeBinary(17),
        FixedSizeBinary(40),
        Decimal128(19, 2),
        Decimal128(30, 0),
        Decimal128(38, 5),
        Decimal256(19, 0),
        Decimal256(39, 3),
        Decimal256(76, 10),
        Float16,
        Interval(IntervalUnit::YearMonth),
        Interval(IntervalUnit::DayTime),
    ]
}

/// Ids from this one up stand for the special values of each type.
pub const SPECIAL: u64 = u64::MAX - 16;

pub fn mix(id: u64) -> u64 {
    let mut z = id.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn decimal_bound(precision: u8) -> i128 {
    10i128.pow(precision.min(38) as u32) - 1
}

/// The decimal of `precision` digits for `id`, distinct for ids up to
/// 10^12 or so.
pub fn decimal_of(id: u64, precision: u8) -> i256 {
    let bound = decimal_bound(precision);
    let special = [bound, -bound, 0, -1, 1];
    let low = if id >= SPECIAL {
        special[((id - SPECIAL) as usize) % special.len()]
    } else {
        let m = (id as i128 * 1_000_003 + (mix(id) % 1000) as i128 * 7) % (bound + 1);
        if id % 2 == 1 { -m } else { m }
    };

    if precision <= 38 {
        return i256::from_i128(low);
    }

    let scale = 10i128.pow(precision as u32 - 38);
    let tail = if id >= SPECIAL {
        if low < 0 { -(scale - 1) } else { scale - 1 }
    } else {
        let t = (mix(id) % scale as u64) as i128;
        if low < 0 { -t } else { t }
    };

    i256::from_i128(low)
        .wrapping_mul(i256::from_i128(scale))
        .wrapping_add(i256::from_i128(tail))
}

/// An array of `data_type` holding the value for each id: distinct ids give
/// distinct values where the type has enough of them.
pub fn flba_array(data_type: &DataType, ids: &[Option<u64>]) -> ArrayRef {
    match data_type {
        DataType::FixedSizeBinary(n) => {
            let n = *n as usize;
            let value = |id: u64| -> Vec<u8> {
                if id >= SPECIAL {
                    let k = id - SPECIAL;
                    return (0..n)
                        .map(|i| match (k % 4, i) {
                            (0, _) => 0,
                            (1, _) => 0xFF,
                            (2, 0) => 0x80,
                            (2, _) => 0,
                            (_, 0) => 0x7F,
                            _ => 0xFF,
                        })
                        .collect();
                }

                let x = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);

                (0..n)
                    .map(|i| (x.rotate_left(8 * (i as u32 % 8) + i as u32 / 8) >> 56) as u8)
                    .collect()
            };

            let values: Vec<Option<Vec<u8>>> = ids.iter().map(|id| id.map(value)).collect();

            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    values.iter().map(|v| v.as_deref()),
                    n as i32,
                )
                .unwrap(),
            )
        }
        DataType::Decimal128(p, s) => Arc::new(
            ids.iter()
                .map(|id| id.map(|id| decimal_of(id, *p).as_i128()))
                .collect::<Decimal128Array>()
                .with_precision_and_scale(*p, *s)
                .unwrap(),
        ),
        DataType::Decimal256(p, s) => Arc::new(
            ids.iter()
                .map(|id| id.map(|id| decimal_of(id, *p)))
                .collect::<Decimal256Array>()
                .with_precision_and_scale(*p, *s)
                .unwrap(),
        ),
        DataType::Float16 => {
            let special = [
                0x7E00u16, 0xFE00, 0x0000, 0x8000, 0x7C00, 0xFC00, 0x7C01, 0x3C00,
            ];

            Arc::new(Float16Array::from_iter(ids.iter().map(|id| {
                id.map(|id| {
                    let bits = if id >= SPECIAL {
                        special[((id - SPECIAL) as usize) % special.len()]
                    } else {
                        id as u16
                    };

                    F16::from_bits(bits)
                })
            })))
        }
        DataType::Interval(IntervalUnit::YearMonth) => {
            let special = [i32::MIN, i32::MAX, 0, -1];

            Arc::new(IntervalYearMonthArray::from_iter(ids.iter().map(|id| {
                id.map(|id| {
                    if id >= SPECIAL {
                        special[((id - SPECIAL) as usize) % 4]
                    } else {
                        (id as i32).wrapping_mul(-7)
                    }
                })
            })))
        }
        DataType::Interval(IntervalUnit::DayTime) => {
            Arc::new(IntervalDayTimeArray::from_iter(ids.iter().map(|id| {
                id.map(|id| {
                    if id >= SPECIAL {
                        let v = [i32::MIN, i32::MAX, 0, -1][((id - SPECIAL) as usize) % 4];
                        DayTime::new(v, v.wrapping_neg())
                    } else {
                        DayTime::new(id as i32, (mix(id) >> 40) as i32)
                    }
                })
            })))
        }
        d => panic!("not a fixed-length type: {d}"),
    }
}

/// `len` ids drawn from `cardinality` random ones including the specials,
/// with roughly `null_density` nulls.
pub fn drawn_ids(
    len: usize,
    null_density: f64,
    cardinality: usize,
    rng: &mut StdRng,
) -> Vec<Option<u64>> {
    let pool: Vec<u64> = (0..cardinality.max(1))
        .map(|i| {
            if i < 8 && cardinality > 8 {
                SPECIAL + i as u64
            } else {
                rng.random::<u64>() >> 24
            }
        })
        .collect();

    (0..len)
        .map(|_| (!rng.random_bool(null_density)).then(|| pool[rng.random_range(0..pool.len())]))
        .collect()
}

/// How the values of a `FIXED_LEN_BYTE_ARRAY` column are ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlbaOrder {
    /// Byte-wise, as `FixedSizeBinary`.
    Unsigned,
    /// Big-endian two's complement, as decimals.
    Signed,
    Float16,
    /// No order and so no min and max, as intervals.
    Undefined,
}

pub fn flba_order(descr: &ColumnDescriptor) -> FlbaOrder {
    if matches!(descr.logical_type_ref(), Some(LogicalType::Float16)) {
        FlbaOrder::Float16
    } else if descr.converted_type() == ConvertedType::DECIMAL
        || matches!(descr.logical_type_ref(), Some(LogicalType::Decimal { .. }))
    {
        FlbaOrder::Signed
    } else if descr.converted_type() == ConvertedType::INTERVAL
        || descr.sort_order() == SortOrder::UNDEFINED
    {
        FlbaOrder::Undefined
    } else {
        FlbaOrder::Unsigned
    }
}
