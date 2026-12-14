//! Column chunk statistics of `par1_format::statistics` and
//! `parquet::file::statistics`.
//!
//! Every field and flag is carried over: min and max, null, distinct and NaN
//! counts, the exactness of min and max, and whether min and max are (also)
//! the deprecated fields. `parquet` keeps typed values; converting to it
//! reads the PLAIN bytes as `parquet`'s footer decoder does, converting from
//! it takes their PLAIN bytes back. Numeric values stay inline on the native
//! side; a `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY` min or max allocates on
//! `parquet`'s side.

use par1_format::errors::{ParquetError, Result};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::PhysicalType;
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::statistics::{self as pq, ValueStatistics};

/// Converts statistics of a column of `physical_type` to `parquet`'s.
///
/// As `parquet`'s footer decoder, a fixed-width value keeps its first bytes
/// (a `BOOLEAN` is true unless its first byte is 0); a value shorter than its
/// type, or an `INT96` of other than 12 bytes, is an error.
pub fn statistics_to_parquet(
    stats: &Statistics,
    physical_type: PhysicalType,
) -> Result<pq::Statistics> {
    let (min, max) = (stats.min_bytes(), stats.max_bytes());
    Ok(match physical_type {
        PhysicalType::BOOLEAN => {
            pq::Statistics::Boolean(typed(stats, min_max(min, max, |b| b[0] != 0, 1)?))
        }
        PhysicalType::INT32 => pq::Statistics::Int32(typed(
            stats,
            min_max(min, max, |b| i32::from_le_bytes(fixed(b)), 4)?,
        )),
        PhysicalType::INT64 => pq::Statistics::Int64(typed(
            stats,
            min_max(min, max, |b| i64::from_le_bytes(fixed(b)), 8)?,
        )),
        PhysicalType::INT96 => {
            for v in [min, max].into_iter().flatten() {
                if v.len() != 12 {
                    return Err(ParquetError::general_fmt(format_args!(
                        "Incorrect Int96 statistics: {} bytes",
                        v.len()
                    )));
                }
            }
            pq::Statistics::Int96(typed(stats, min_max(min, max, int96, 12)?))
        }
        PhysicalType::FLOAT => pq::Statistics::Float(typed(
            stats,
            min_max(min, max, |b| f32::from_le_bytes(fixed(b)), 4)?,
        )),
        PhysicalType::DOUBLE => pq::Statistics::Double(typed(
            stats,
            min_max(min, max, |b| f64::from_le_bytes(fixed(b)), 8)?,
        )),
        PhysicalType::BYTE_ARRAY => pq::Statistics::ByteArray(typed(
            stats,
            min_max(min, max, |b| ByteArray::from(b.to_vec()), 0)?,
        )),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => pq::Statistics::FixedLenByteArray(typed(
            stats,
            min_max(min, max, |b| FixedLenByteArray::from(b.to_vec()), 0)?,
        )),
    })
}

/// Converts `parquet`'s statistics, keeping every field it exposes.
pub fn statistics_from_parquet(stats: &pq::Statistics) -> Statistics {
    let encoding = match (
        stats.is_min_max_deprecated(),
        stats.is_min_max_backwards_compatible(),
    ) {
        (true, _) => MinMaxEncoding::DeprecatedOnly,
        (false, true) => MinMaxEncoding::CurrentAndDeprecated,
        (false, false) => MinMaxEncoding::Current,
    };
    Statistics::new(
        stats.min_bytes_opt().map(StatValue::new),
        stats.max_bytes_opt().map(StatValue::new),
    )
    .with_distinct_count(stats.distinct_count_opt())
    .with_null_count(stats.null_count_opt())
    .with_min_max_encoding(encoding)
    .with_min_is_exact(stats.min_is_exact())
    .with_max_is_exact(stats.max_is_exact())
    .with_nan_count(stats.nan_count_opt())
}

/// The first `N` bytes of a value checked to have at least `N`.
fn fixed<const N: usize>(b: &[u8]) -> [u8; N] {
    let mut out = [0; N];
    out.copy_from_slice(&b[..N]);
    out
}

fn int96(b: &[u8]) -> Int96 {
    let word = |i: usize| u32::from_le_bytes(fixed(&b[i * 4..]));
    let mut v = Int96::new();
    v.set_data(word(0), word(1), word(2));
    v
}

/// Decodes min and max, each of at least `width` bytes.
fn min_max<T>(
    min: Option<&[u8]>,
    max: Option<&[u8]>,
    decode: impl Fn(&[u8]) -> T,
    width: usize,
) -> Result<(Option<T>, Option<T>)> {
    let decode = |v: Option<&[u8]>, what: &str| {
        v.map(|b| {
            if b.len() < width {
                Err(ParquetError::general_fmt(format_args!(
                    "Insufficient bytes to parse {what} statistic"
                )))
            } else {
                Ok(decode(b))
            }
        })
        .transpose()
    };
    Ok((decode(min, "min")?, decode(max, "max")?))
}

/// `parquet`'s statistics of the values `min_max` and every other field of
/// `stats`.
fn typed<T>(stats: &Statistics, (min, max): (Option<T>, Option<T>)) -> ValueStatistics<T> {
    let encoding = stats.min_max_encoding();
    ValueStatistics::new(
        min,
        max,
        stats.distinct_count(),
        stats.null_count(),
        !encoding.writes_current(),
    )
    .with_min_is_exact(stats.min_is_exact())
    .with_max_is_exact(stats.max_is_exact())
    .with_backwards_compatible_min_max(encoding.writes_deprecated())
    .with_nan_count(stats.nan_count())
}
