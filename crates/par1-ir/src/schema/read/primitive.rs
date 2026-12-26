//! Determines which IR types the reader can produce from a Parquet leaf column.
//!
//! The reader uses the same rules when inferring a schema and when checking
//! a schema requested by the caller.
//!
//! - [`default_type`] uses the column's physical type and annotations to
//!   choose an [`IrType`]. For example, a `BYTE_ARRAY` defaults to `Binary`
//!   without an annotation and to `Utf8` with a `STRING` annotation.
//! - [`accepts`] checks whether the reader can produce a particular type.
//!   For example, a string column can also be read as `LargeUtf8` or `Utf8View`.
//! - [`lossy`] identifies information a conversion can discard. Reading an
//!   `INT96` timestamp in microseconds drops any sub-microsecond precision.

use std::sync::Arc;

use crate::schema::{BinaryLayout, IntervalUnit, IrType, LossyTarget, TimeUnit as TargetTimeUnit};
use par1_format::schema::PrimitiveType;
use par1_format::types::{
    ConvertedType, EdgeInterpolationAlgorithm, IntType, LogicalType, PhysicalType, TimeUnit,
};

/// Maximum decimal precision supported by each [`IrType`] decimal width.
const DECIMAL32_MAX_PRECISION: u8 = 9;
const DECIMAL64_MAX_PRECISION: u8 = 18;
const DECIMAL128_MAX_PRECISION: u8 = 38;
const DECIMAL256_MAX_PRECISION: u8 = 76;

/// Returns the UTC-adjustment flag (`Some(true)` or `Some(false)`) when `leaf`
/// is a valid Parquet `TIME` column, or `None` for non-`TIME` columns and
/// invalid physical/`TIME` pairings.
///
/// Legacy `ConvertedType::TIME_MILLIS` (`INT32`) and `TIME_MICROS` (`INT64`)
/// without a `LogicalType` return `Some(true)` per the Parquet specification.
pub(crate) fn time_utc_flag(leaf: &PrimitiveType) -> Option<bool> {
    match (
        leaf.physical_type(),
        leaf.logical_type(),
        leaf.converted_type(),
    ) {
        (PhysicalType::INT32, Some(LogicalType::Time(time)), _)
            if time.unit == TimeUnit::MILLIS =>
        {
            Some(time.is_adjusted_to_utc)
        }
        (PhysicalType::INT32, None, Some(ConvertedType::TIME_MILLIS)) => Some(true),
        (PhysicalType::INT64, Some(LogicalType::Time(time)), _)
            if matches!(time.unit, TimeUnit::MICROS | TimeUnit::NANOS) =>
        {
            Some(time.is_adjusted_to_utc)
        }
        (PhysicalType::INT64, None, Some(ConvertedType::TIME_MICROS)) => Some(true),
        _ => None,
    }
}

/// Returns the default [`IrType`] for `leaf` without options or hints: `INT96`
/// maps to `Timestamp(Nanosecond, None)`, strings to `Utf8`, and byte arrays to
/// `Binary`.
///
/// Never fails: an unknown logical or converted annotation, or a decimal wider
/// than 76 digits, falls back to the unannotated physical type mapping.
pub(crate) fn default_type(leaf: &PrimitiveType) -> IrType {
    // UNKNOWN (always null) may annotate any physical type.
    if leaf.logical_type() == Some(&LogicalType::Unknown) {
        return IrType::Null;
    }
    match leaf.physical_type() {
        PhysicalType::BOOLEAN => IrType::Boolean,
        PhysicalType::INT32 => int32_type(leaf),
        PhysicalType::INT64 => int64_type(leaf),
        PhysicalType::INT96 => IrType::Timestamp(TargetTimeUnit::Nanosecond, None),
        PhysicalType::FLOAT => IrType::Float32,
        PhysicalType::DOUBLE => IrType::Float64,
        PhysicalType::BYTE_ARRAY => byte_array_type(leaf),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => fixed_len_byte_array_type(leaf),
    }
}

fn int32_type(leaf: &PrimitiveType) -> IrType {
    match (leaf.logical_type(), leaf.converted_type()) {
        (
            Some(LogicalType::Integer(IntType {
                bit_width,
                is_signed,
            })),
            _,
        ) => match (bit_width, is_signed) {
            (8, true) => IrType::Int8,
            (16, true) => IrType::Int16,
            (8, false) => IrType::UInt8,
            (16, false) => IrType::UInt16,
            (32, false) => IrType::UInt32,
            _ => IrType::Int32,
        },
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(IrType::Int32)
        }
        (Some(LogicalType::Date), _) | (None, Some(ConvertedType::DATE)) => IrType::Date32,
        (Some(LogicalType::Time(time)), _) if time.unit == TimeUnit::MILLIS => {
            IrType::Time32(TargetTimeUnit::Millisecond)
        }
        (None, Some(ConvertedType::TIME_MILLIS)) => IrType::Time32(TargetTimeUnit::Millisecond),
        (None, Some(ConvertedType::UINT_8)) => IrType::UInt8,
        (None, Some(ConvertedType::UINT_16)) => IrType::UInt16,
        (None, Some(ConvertedType::UINT_32)) => IrType::UInt32,
        (None, Some(ConvertedType::INT_8)) => IrType::Int8,
        (None, Some(ConvertedType::INT_16)) => IrType::Int16,
        (None, Some(ConvertedType::DECIMAL)) => {
            converted_decimal_type(leaf).unwrap_or(IrType::Int32)
        }
        _ => IrType::Int32,
    }
}

fn int64_type(leaf: &PrimitiveType) -> IrType {
    let utc = || Some("UTC".into());
    match (leaf.logical_type(), leaf.converted_type()) {
        (
            Some(LogicalType::Integer(IntType {
                bit_width: 64,
                is_signed: false,
            })),
            _,
        )
        | (None, Some(ConvertedType::UINT_64)) => IrType::UInt64,
        (Some(LogicalType::Time(time)), _) => match time.unit {
            TimeUnit::MICROS => IrType::Time64(TargetTimeUnit::Microsecond),
            TimeUnit::NANOS => IrType::Time64(TargetTimeUnit::Nanosecond),
            TimeUnit::MILLIS => IrType::Int64,
        },
        (Some(LogicalType::Timestamp(timestamp)), _) => IrType::Timestamp(
            arrow_time_unit(timestamp.unit),
            if timestamp.is_adjusted_to_utc {
                utc()
            } else {
                None
            },
        ),
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(IrType::Int64)
        }
        (None, Some(ConvertedType::TIME_MICROS)) => IrType::Time64(TargetTimeUnit::Microsecond),
        (None, Some(ConvertedType::TIMESTAMP_MILLIS)) => {
            IrType::Timestamp(TargetTimeUnit::Millisecond, utc())
        }
        (None, Some(ConvertedType::TIMESTAMP_MICROS)) => {
            IrType::Timestamp(TargetTimeUnit::Microsecond, utc())
        }
        (None, Some(ConvertedType::DECIMAL)) => {
            converted_decimal_type(leaf).unwrap_or(IrType::Int64)
        }
        _ => IrType::Int64,
    }
}

fn byte_array_type(leaf: &PrimitiveType) -> IrType {
    match (leaf.logical_type(), leaf.converted_type()) {
        (Some(LogicalType::String | LogicalType::Json), _)
        | (None, Some(ConvertedType::UTF8 | ConvertedType::JSON)) => IrType::Utf8,
        (Some(LogicalType::Geometry(g)), _) => {
            IrType::Geometry(BinaryLayout::Binary, Arc::new(g.clone()))
        }
        (Some(LogicalType::Geography(g)), _) => {
            IrType::Geography(BinaryLayout::Binary, Arc::new(g.clone()))
        }
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(IrType::Binary)
        }
        (None, Some(ConvertedType::DECIMAL)) => {
            converted_decimal_type(leaf).unwrap_or(IrType::Binary)
        }
        _ => IrType::Binary,
    }
}

fn fixed_len_byte_array_type(leaf: &PrimitiveType) -> IrType {
    // The schema builder requires a non-negative length.
    let length = u32::try_from(leaf.type_length().unwrap_or(0)).unwrap_or(0);
    let binary = IrType::FixedSizeBinary(length);
    match (leaf.logical_type(), leaf.converted_type()) {
        (Some(LogicalType::Decimal(decimal)), _) => {
            decimal_type(leaf, decimal.precision, decimal.scale).unwrap_or(binary)
        }
        (None, Some(ConvertedType::DECIMAL)) => converted_decimal_type(leaf).unwrap_or(binary),
        // Months, days and milliseconds: `MonthDayNano` holds all three.
        (None, Some(ConvertedType::INTERVAL)) if length == 12 => {
            IrType::Interval(IntervalUnit::MonthDayNano)
        }
        (Some(LogicalType::Float16), _) if length == 2 => IrType::Float16,
        (Some(LogicalType::Uuid), _) if length == 16 => IrType::Uuid,
        _ => binary,
    }
}

fn converted_decimal_type(leaf: &PrimitiveType) -> Option<IrType> {
    decimal_type(leaf, leaf.precision()?, leaf.scale()?)
}

/// Maps a Parquet decimal `(precision, scale)` onto an [`IrType`] decimal
/// variant following `arrow-rs` conventions: `Decimal128` for `INT32` and
/// `INT64`, width-based selection for `FIXED_LEN_BYTE_ARRAY` (up to 16 bytes
/// `Decimal128`, up to 32 `Decimal256`), and precision-based selection for
/// `BYTE_ARRAY`. Returns `None` when no variant fits.
fn decimal_type(leaf: &PrimitiveType, precision: i32, scale: i32) -> Option<IrType> {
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
        (precision <= DECIMAL256_MAX_PRECISION).then_some(IrType::Decimal256(precision, scale))
    } else {
        (precision <= DECIMAL128_MAX_PRECISION).then_some(IrType::Decimal128(precision, scale))
    }
}

fn arrow_time_unit(unit: TimeUnit) -> TargetTimeUnit {
    match unit {
        TimeUnit::MILLIS => TargetTimeUnit::Millisecond,
        TimeUnit::MICROS => TargetTimeUnit::Microsecond,
        TimeUnit::NANOS => TargetTimeUnit::Nanosecond,
    }
}

/// Whether a decoder must produce `target` from a leaf of `physical` type whose
/// [`default_type`] is `default`, constraining requested schemas and
/// non-geospatial schema hints.
///
/// | Default type | Accepted targets besides itself |
/// | --- | --- |
/// | `Int32` | `Timestamp(_, _)`, `Time32(Second)`, `Time32(Millisecond)` |
/// | `Int64` | `Timestamp(_, _)`, `Time64(Microsecond)`, `Time64(Nanosecond)`, `Duration(_)`, `Date64` |
/// | `Date32` | `Date64` |
/// | `Timestamp(u, Some(_))` | `Timestamp(u, Some(tz))` with non-empty `tz` |
/// | `Timestamp(u, None)` | `Timestamp(u, Some(""))`; from `INT96`, `Timestamp(_, _)` (see [`lossy`]) |
/// | `Utf8` | `LargeUtf8`, `Utf8View` |
/// | `Binary` | `LargeBinary`, `BinaryView`, `Utf8`, `LargeUtf8`, `Utf8View`; plus `Geometry`, `Geography` when `unannotated_binary` |
/// | `Geometry(..)` | `Geometry(..)` (any binary layout), `Binary`, `LargeBinary`, `BinaryView` |
/// | `Geography(..)` | `Geography(..)` (any binary layout), `Binary`, `LargeBinary`, `BinaryView` |
/// | `Uuid` | `FixedSizeBinary(16)` |
/// | `Interval(MonthDayNano)` | `Interval(YearMonth)`, `Interval(DayTime)` (see [`lossy`]) |
/// | `Decimal128(p, s)`, `Decimal256(p, s)` | `Decimal32(p, s)`, `Decimal64(p, s)`, `Decimal128(p, s)`, `Decimal256(p, s)` that hold `p` digits |
/// | any | `Dictionary(k, v)` with an integer `k`, `v` accepted and one of [`is_dictionary_value`] |
pub(crate) fn accepts(
    default: &IrType,
    physical: PhysicalType,
    unannotated_binary: bool,
    target: &IrType,
) -> bool {
    use IrType::*;
    if default == target {
        return true;
    }
    match (default, target) {
        (_, Dict { value, .. }) => {
            is_dictionary_value(value) && accepts(default, physical, unannotated_binary, value)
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
        | (Geometry(..), Geometry(..) | Binary | LargeBinary | BinaryView)
        | (Geography(..), Geography(..) | Binary | LargeBinary | BinaryView)
        | (Uuid, FixedSizeBinary(16))
        | (Interval(_), Interval(_)) => true,
        (Binary, Geometry(..) | Geography(..)) => unannotated_binary,
        (Timestamp(unit, default_tz), Timestamp(target_unit, target_tz)) => {
            // Per the Arrow spec (matching writer schema conversion and filter
            // binding), `None` and `Some("")` are timezone-naive while non-empty
            // `Some(tz)` is UTC-adjusted. Preserve Parquet's `isAdjustedToUTC`
            // semantics for non-INT96 timestamps.
            let is_utc =
                |tz: &Option<std::sync::Arc<str>>| tz.as_deref().is_some_and(|s| !s.is_empty());
            physical == PhysicalType::INT96
                || (unit == target_unit && is_utc(default_tz) == is_utc(target_tz))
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
pub(crate) fn is_dictionary_value(data_type: &IrType) -> bool {
    use IrType::*;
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
            | Geometry(_, _)
            | Geography(_, _)
            | FixedSizeBinary(_)
            | Uuid
    )
}

/// The part of the stored values that `target` (accepted for a leaf of
/// `physical` type whose [`default_type`] is `default`) drops, in a
/// dictionary too.
pub(crate) fn lossy(
    default: &IrType,
    physical: PhysicalType,
    target: &IrType,
) -> Option<LossyTarget> {
    let mut target = target;
    while let IrType::Dict { value, .. } = target {
        target = value;
    }
    match (default, target) {
        (IrType::Interval(IntervalUnit::MonthDayNano), IrType::Interval(unit)) => match unit {
            IntervalUnit::YearMonth => Some(LossyTarget::IntervalDaysAndMillis),
            IntervalUnit::DayTime => Some(LossyTarget::IntervalMonths),
            IntervalUnit::MonthDayNano => None,
        },
        (IrType::Timestamp(..), IrType::Timestamp(unit, _))
            if physical == PhysicalType::INT96 && *unit != TargetTimeUnit::Nanosecond =>
        {
            Some(LossyTarget::Int96BelowUnit)
        }
        _ => None,
    }
}

/// Resolves a leaf's target type from a schema `hint`.
///
/// For Parquet `GEOMETRY` and `GEOGRAPHY` columns, Parquet's own geospatial
/// logical type is authoritative: any binary-storage hint (plain binary,
/// geometry, or geography, optionally dictionary-wrapped) contributes only its
/// [`BinaryLayout`] and dictionary wrapper while preserving Parquet's CRS and
/// edge interpolation algorithm.
///
/// For unannotated `BYTE_ARRAY` columns, compatible geospatial hints with known
/// edge interpolation algorithms are adopted directly.
pub(crate) fn hinted_type(
    default: &IrType,
    physical: PhysicalType,
    unannotated_binary: bool,
    hint: &IrType,
) -> Option<IrType> {
    if default.is_geospatial() {
        return reconcile_geospatial_hint(default, hint);
    }
    let mut hint = hint;
    loop {
        if !has_unknown_geo_algorithm(hint) && accepts(default, physical, unannotated_binary, hint)
        {
            return Some(hint.clone());
        }
        match hint {
            IrType::Dict { value, .. } => hint = value,
            _ => return None,
        }
    }
}

fn has_unknown_geo_algorithm(ty: &IrType) -> bool {
    matches!(
        ty.geospatial_ref().and_then(|g| g.algorithm()),
        Some(EdgeInterpolationAlgorithm::_Unknown(_))
    )
}

fn reconcile_geospatial_hint(default: &IrType, mut hint: &IrType) -> Option<IrType> {
    loop {
        match hint {
            IrType::Dict {
                key,
                value,
                ordered,
            } => {
                if let Some(layout) = value.binary_layout() {
                    return Some(IrType::Dict {
                        key: *key,
                        value: Box::new(default.clone().with_binary_layout(layout)),
                        ordered: *ordered,
                    });
                }
                hint = value;
            }
            other => {
                let layout = other.binary_layout()?;
                return Some(default.clone().with_binary_layout(layout));
            }
        }
    }
}

/// `data_type` read as a string: plain binaries become the string type of the
/// same layout, in a dictionary too. Geospatial types (`Geometry`,
/// `Geography`) are left unchanged.
pub(crate) fn binary_as_string(mut data_type: IrType) -> IrType {
    let mut cur = &mut data_type;
    while let IrType::Dict { value, .. } = cur {
        cur = value;
    }
    match cur {
        IrType::Binary => *cur = IrType::Utf8,
        IrType::LargeBinary => *cur = IrType::LargeUtf8,
        IrType::BinaryView => *cur = IrType::Utf8View,
        _ => {}
    }
    data_type
}

/// `data_type` with strings, binaries, and geospatial columns as views; a
/// dictionary is kept.
pub(crate) fn view_type(mut data_type: IrType) -> IrType {
    match &mut data_type {
        IrType::Utf8 | IrType::LargeUtf8 => return IrType::Utf8View,
        IrType::Binary | IrType::LargeBinary => return IrType::BinaryView,
        IrType::Geometry(layout @ (BinaryLayout::Binary | BinaryLayout::LargeBinary), _)
        | IrType::Geography(layout @ (BinaryLayout::Binary | BinaryLayout::LargeBinary), _) => {
            *layout = BinaryLayout::BinaryView;
        }
        _ => {}
    }
    data_type
}

/// Whether `leaf` is a `BYTE_ARRAY` without a logical or converted type.
pub(crate) fn is_unannotated_binary(leaf: &PrimitiveType) -> bool {
    leaf.physical_type() == PhysicalType::BYTE_ARRAY
        && leaf.logical_type().is_none()
        && leaf.converted_type().is_none()
}
