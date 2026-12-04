//! The Arrow type of a Parquet leaf: the default one, and the other types a
//! decoder must be able to produce from the same column.

use par1_format::schema::PrimitiveType;
use par1_format::types::{ConvertedType, IntType, LogicalType, TimeUnit, Type as PhysicalType};
use par1_ir::schema::{DataType, IntervalUnit, TimeUnit as TargetTimeUnit};

use par1_ir::schema::LossyTarget;

/// The largest precision of each Arrow decimal type.
const DECIMAL32_MAX_PRECISION: u8 = 9;
const DECIMAL64_MAX_PRECISION: u8 = 18;
const DECIMAL128_MAX_PRECISION: u8 = 38;
const DECIMAL256_MAX_PRECISION: u8 = 76;

/// The default Arrow type of `leaf`, without options or hints: `INT96` is
/// `Timestamp(Nanosecond, None)`, strings are `Utf8`, binaries `Binary`.
///
/// Never fails: a logical or converted type that is unknown, or that Arrow
/// cannot represent (a decimal wider than 76 digits), leaves the type of the
/// physical type.
pub(crate) fn default_type(leaf: &PrimitiveType) -> DataType {
    // UNKNOWN (always null) may annotate any physical type.
    if leaf.logical_type() == Some(&LogicalType::Unknown) {
        return DataType::Null;
    }
    match leaf.physical_type() {
        PhysicalType::BOOLEAN => DataType::Boolean,
        PhysicalType::INT32 => int32_type(leaf),
        PhysicalType::INT64 => int64_type(leaf),
        PhysicalType::INT96 => DataType::Timestamp(TargetTimeUnit::Nanosecond, None),
        PhysicalType::FLOAT => DataType::Float32,
        PhysicalType::DOUBLE => DataType::Float64,
        PhysicalType::BYTE_ARRAY => byte_array_type(leaf),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => fixed_len_byte_array_type(leaf),
    }
}

fn int32_type(leaf: &PrimitiveType) -> DataType {
    match (leaf.logical_type(), leaf.converted_type()) {
        (
            Some(LogicalType::Integer(IntType {
                bit_width,
                is_signed,
            })),
            _,
        ) => match (bit_width, is_signed) {
            (8, true) => DataType::Int8,
            (16, true) => DataType::Int16,
            (8, false) => DataType::UInt8,
            (16, false) => DataType::UInt16,
            (32, false) => DataType::UInt32,
            _ => DataType::Int32,
        },
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(DataType::Int32)
        }
        (Some(LogicalType::Date), _) | (None, Some(ConvertedType::DATE)) => DataType::Date32,
        (Some(LogicalType::Time(time)), _) if time.unit == TimeUnit::MILLIS => {
            DataType::Time32(TargetTimeUnit::Millisecond)
        }
        (None, Some(ConvertedType::TIME_MILLIS)) => DataType::Time32(TargetTimeUnit::Millisecond),
        (None, Some(ConvertedType::UINT_8)) => DataType::UInt8,
        (None, Some(ConvertedType::UINT_16)) => DataType::UInt16,
        (None, Some(ConvertedType::UINT_32)) => DataType::UInt32,
        (None, Some(ConvertedType::INT_8)) => DataType::Int8,
        (None, Some(ConvertedType::INT_16)) => DataType::Int16,
        (None, Some(ConvertedType::DECIMAL)) => {
            converted_decimal_type(leaf).unwrap_or(DataType::Int32)
        }
        _ => DataType::Int32,
    }
}

fn int64_type(leaf: &PrimitiveType) -> DataType {
    let utc = || Some("UTC".into());
    match (leaf.logical_type(), leaf.converted_type()) {
        (
            Some(LogicalType::Integer(IntType {
                bit_width: 64,
                is_signed: false,
            })),
            _,
        )
        | (None, Some(ConvertedType::UINT_64)) => DataType::UInt64,
        (Some(LogicalType::Time(time)), _) => match time.unit {
            TimeUnit::MICROS => DataType::Time64(TargetTimeUnit::Microsecond),
            TimeUnit::NANOS => DataType::Time64(TargetTimeUnit::Nanosecond),
            TimeUnit::MILLIS => DataType::Int64,
        },
        (Some(LogicalType::Timestamp(timestamp)), _) => DataType::Timestamp(
            arrow_time_unit(timestamp.unit),
            if timestamp.is_adjusted_to_utc {
                utc()
            } else {
                None
            },
        ),
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(DataType::Int64)
        }
        (None, Some(ConvertedType::TIME_MICROS)) => DataType::Time64(TargetTimeUnit::Microsecond),
        (None, Some(ConvertedType::TIMESTAMP_MILLIS)) => {
            DataType::Timestamp(TargetTimeUnit::Millisecond, utc())
        }
        (None, Some(ConvertedType::TIMESTAMP_MICROS)) => {
            DataType::Timestamp(TargetTimeUnit::Microsecond, utc())
        }
        (None, Some(ConvertedType::DECIMAL)) => {
            converted_decimal_type(leaf).unwrap_or(DataType::Int64)
        }
        _ => DataType::Int64,
    }
}

fn byte_array_type(leaf: &PrimitiveType) -> DataType {
    match (leaf.logical_type(), leaf.converted_type()) {
        (Some(LogicalType::String | LogicalType::Json), _)
        | (None, Some(ConvertedType::UTF8 | ConvertedType::JSON)) => DataType::Utf8,
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(DataType::Binary)
        }
        (None, Some(ConvertedType::DECIMAL)) => {
            converted_decimal_type(leaf).unwrap_or(DataType::Binary)
        }
        _ => DataType::Binary,
    }
}

fn fixed_len_byte_array_type(leaf: &PrimitiveType) -> DataType {
    // The schema builder requires a non-negative length.
    let length = leaf.type_length().unwrap_or(0);
    let binary = DataType::FixedSizeBinary(length);
    match (leaf.logical_type(), leaf.converted_type()) {
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(binary)
        }
        (None, Some(ConvertedType::DECIMAL)) => converted_decimal_type(leaf).unwrap_or(binary),
        // Months, days and milliseconds: `MonthDayNano` holds all three.
        (None, Some(ConvertedType::INTERVAL)) if length == 12 => {
            DataType::Interval(IntervalUnit::MonthDayNano)
        }
        (Some(LogicalType::Float16), _) if length == 2 => DataType::Float16,
        _ => binary,
    }
}

fn converted_decimal_type(leaf: &PrimitiveType) -> Option<DataType> {
    decimal_type(leaf, leaf.precision()?, leaf.scale()?)
}

/// The Arrow decimal of `precision` and `scale` stored in `leaf`, chosen as
/// arrow-rs chooses it: `Decimal128` for `INT32` and `INT64`, by the length
/// for `FIXED_LEN_BYTE_ARRAY` (up to 16 bytes `Decimal128`, up to 32
/// `Decimal256`), by the precision for `BYTE_ARRAY`. `None` when no Arrow
/// decimal holds it.
fn decimal_type(leaf: &PrimitiveType, precision: i32, scale: i32) -> Option<DataType> {
    let precision = u8::try_from(precision).ok().filter(|&p| p >= 1)?;
    let scale = i8::try_from(scale).ok().filter(|&s| s >= 0)?;
    if scale.unsigned_abs() > precision {
        return None;
    }
    let wide = match leaf.physical_type() {
        PhysicalType::INT32 | PhysicalType::INT64 => false,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => match leaf.type_length()? {
            1..=16 => false,
            17..=32 => true,
            _ => return None,
        },
        PhysicalType::BYTE_ARRAY => precision > DECIMAL128_MAX_PRECISION,
        _ => return None,
    };
    if wide {
        (precision <= DECIMAL256_MAX_PRECISION).then_some(DataType::Decimal256(precision, scale))
    } else {
        (precision <= DECIMAL128_MAX_PRECISION).then_some(DataType::Decimal128(precision, scale))
    }
}

fn arrow_time_unit(unit: TimeUnit) -> TargetTimeUnit {
    match unit {
        TimeUnit::MILLIS => TargetTimeUnit::Millisecond,
        TimeUnit::MICROS => TargetTimeUnit::Microsecond,
        TimeUnit::NANOS => TargetTimeUnit::Nanosecond,
    }
}

/// Whether a decoder must produce `target` from a leaf of `physical` type
/// whose [`default_type`] is `default`: the conversions an embedded Arrow
/// schema may ask for, and the only ones a requested schema may.
///
/// | Default type | Accepted targets besides itself |
/// | --- | --- |
/// | `Int32` | `Timestamp(_, _)`, `Time32(Second)`, `Time32(Millisecond)` |
/// | `Int64` | `Timestamp(_, _)`, `Time64(Microsecond)`, `Time64(Nanosecond)`, `Duration(_)`, `Date64` |
/// | `Date32` | `Date64` |
/// | `Timestamp(u, _)` | `Timestamp(u, Some(_))`; from `INT96`, `Timestamp(_, _)` (see [`lossy`]) |
/// | `Utf8` | `LargeUtf8`, `Utf8View` |
/// | `Binary` | `LargeBinary`, `BinaryView`, `Utf8`, `LargeUtf8`, `Utf8View` |
/// | `Interval(MonthDayNano)` | `Interval(YearMonth)`, `Interval(DayTime)` (see [`lossy`]) |
/// | `Decimal128(p, s)`, `Decimal256(p, s)` | `Decimal32(p, s)`, `Decimal64(p, s)`, `Decimal128(p, s)`, `Decimal256(p, s)` that hold `p` digits |
/// | any | `Dictionary(k, v)` with an integer `k`, `v` accepted and one of [`is_dictionary_value`] |
pub(crate) fn accepts(default: &DataType, physical: PhysicalType, target: &DataType) -> bool {
    use DataType::*;
    if default == target {
        return true;
    }
    match (default, target) {
        (_, Dictionary(key, value)) => {
            matches!(
                key.as_ref(),
                Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64
            ) && is_dictionary_value(value)
                && accepts(default, physical, value)
        }
        (Int32 | Int64, Timestamp(_, _))
        | (Int32, Time32(TargetTimeUnit::Second | TargetTimeUnit::Millisecond))
        | (
            Int64,
            Time64(TargetTimeUnit::Microsecond | TargetTimeUnit::Nanosecond) | Duration(_) | Date64,
        )
        | (Date32, Date64)
        | (Utf8, LargeUtf8 | Utf8View)
        | (Binary, LargeBinary | BinaryView | Utf8 | LargeUtf8 | Utf8View)
        | (Interval(_), Interval(_)) => true,
        (Timestamp(unit, _), Timestamp(target_unit, tz)) => {
            physical == PhysicalType::INT96 || (unit == target_unit && tz.is_some())
        }
        (Decimal128(p, s) | Decimal256(p, s), _) => match target {
            Decimal32(tp, ts) => (p, s) == (tp, ts) && *tp <= DECIMAL32_MAX_PRECISION,
            Decimal64(tp, ts) => (p, s) == (tp, ts) && *tp <= DECIMAL64_MAX_PRECISION,
            Decimal128(tp, ts) => (p, s) == (tp, ts) && *tp <= DECIMAL128_MAX_PRECISION,
            Decimal256(tp, ts) => (p, s) == (tp, ts) && *tp <= DECIMAL256_MAX_PRECISION,
            _ => false,
        },
        _ => false,
    }
}

/// The value types of a dictionary a decoder builds: those of the
/// dictionary arrays the par1 and arrow-rs writers write, which is every
/// type of a leaf (null, boolean, integers, floats, decimals, dates, times,
/// timestamps, durations, intervals, strings, binaries, fixed-size
/// binaries). Not a nested type, a dictionary or run-end encoding: the
/// writers flatten those.
pub(crate) fn is_dictionary_value(data_type: &DataType) -> bool {
    use DataType::*;
    matches!(
        data_type,
        Null | Boolean
            | Int8
            | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Float16
            | Float32
            | Float64
            | Decimal32(_, _)
            | Decimal64(_, _)
            | Decimal128(_, _)
            | Decimal256(_, _)
            | Date32
            | Date64
            | Time32(_)
            | Time64(_)
            | Timestamp(_, _)
            | Duration(_)
            | Interval(_)
            | Utf8
            | LargeUtf8
            | Utf8View
            | Binary
            | LargeBinary
            | BinaryView
            | FixedSizeBinary(_)
    )
}

/// The part of the stored values that `target` (accepted for a leaf of
/// `physical` type whose [`default_type`] is `default`) drops, in a
/// dictionary too.
pub(crate) fn lossy(
    default: &DataType,
    physical: PhysicalType,
    target: &DataType,
) -> Option<LossyTarget> {
    let mut target = target;
    while let DataType::Dictionary(_, value) = target {
        target = value;
    }
    match (default, target) {
        (DataType::Interval(IntervalUnit::MonthDayNano), DataType::Interval(unit)) => match unit {
            IntervalUnit::YearMonth => Some(LossyTarget::IntervalDaysAndMillis),
            IntervalUnit::DayTime => Some(LossyTarget::IntervalMonths),
            IntervalUnit::MonthDayNano => None,
        },
        (DataType::Timestamp(..), DataType::Timestamp(unit, _))
            if physical == PhysicalType::INT96 && *unit != TargetTimeUnit::Nanosecond =>
        {
            Some(LossyTarget::Int96BelowUnit)
        }
        _ => None,
    }
}

/// The type of a leaf whose embedded Arrow schema says `hint`: the hint
/// when [`accepts`] does, the hint's dictionary values when only the
/// dictionary is not, and `default` otherwise.
pub(crate) fn hinted_type(default: &DataType, physical: PhysicalType, hint: &DataType) -> DataType {
    let mut hint = hint;
    loop {
        if accepts(default, physical, hint) {
            return hint.clone();
        }
        match hint {
            DataType::Dictionary(_, value) => hint = value,
            _ => return default.clone(),
        }
    }
}

/// `data_type` read as a string: binaries become the string type of the
/// same layout, in a dictionary too.
pub(crate) fn binary_as_string(data_type: DataType) -> DataType {
    match data_type {
        DataType::Binary => DataType::Utf8,
        DataType::LargeBinary => DataType::LargeUtf8,
        DataType::BinaryView => DataType::Utf8View,
        DataType::Dictionary(key, value) => {
            DataType::Dictionary(key, Box::new(binary_as_string(*value)))
        }
        other => other,
    }
}

/// `data_type` with strings and binaries as views; a dictionary is kept.
pub(crate) fn view_type(data_type: DataType) -> DataType {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 => DataType::Utf8View,
        DataType::Binary | DataType::LargeBinary => DataType::BinaryView,
        other => other,
    }
}

/// Whether `leaf` is a `BYTE_ARRAY` without a logical or converted type.
pub(crate) fn is_unannotated_binary(leaf: &PrimitiveType) -> bool {
    leaf.physical_type() == PhysicalType::BYTE_ARRAY
        && leaf.logical_type().is_none()
        && leaf.converted_type().is_none()
}
