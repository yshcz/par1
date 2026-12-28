//! Type names and validation for schemas supplied by the host language.
//!
//! A binding builds an [`IrSchema`] from the fields in a host schema. A name
//! such as `"string"` carries enough information for [`parse_primitive_type`]
//! to produce a complete type. A timestamp also needs a unit and may include
//! a time zone. The binding parses the unit with [`parse_time_unit`] and
//! passes both parameters to [`IrType::Timestamp`].
//!
//! Once the fields are assembled, [`validate_schema`] checks the entire
//! schema, including nested fields. This catches errors such as a nullable
//! map key or an invalid decimal precision before a read or write starts.
//!
//! When a binding returns a schema to the host, [`type_name`] gives each
//! type a consistent spelling. The binding reports parameters such as
//! the timestamp unit separately.
//!
//! ```
//! use par1_bridge::ir::{IrField, IrSchema, IrType};
//! use par1_bridge::schema::{
//!     parse_primitive_type, parse_time_unit, type_name, validate_schema,
//! };
//!
//! # fn main() -> par1_bridge::Result<()> {
//! let city = parse_primitive_type("string")?;
//! let time = IrType::Timestamp(parse_time_unit("ms")?, None);
//! let schema = IrSchema::new(vec![
//!     IrField::new("city", city, false),
//!     IrField::new("observed_at", time, false),
//! ]);
//! validate_schema(&schema)?;
//!
//! assert_eq!(type_name(schema.fields()[0].data_type()), "utf8");
//! # Ok(())
//! # }
//! ```

use par1_format::errors::{ParquetError, Result};
use par1_format::types::EdgeInterpolationAlgorithm;
use par1_ir::schema::{
    BinaryLayout, DictKey, IntervalUnit, IrSchema, IrType, MAX_TYPE_DEPTH, TimeUnit,
};

/// Parses a standalone primitive [`IrType`] from its canonical binding name.
///
/// Accepts lowercase or mixed-case ASCII names with `-` or `_` separators (for
/// example `"int64"`, `"string"` / `"utf8"`, `"large-utf8"` / `"large_utf8"`,
/// `"bool"` / `"boolean"`, `"date32"`, `"uuid"`). Parameterized types such as
/// `timestamp`, `decimal`, `fixed-size-binary`, `list`, `fixed-size-list`,
/// `struct`, and `map` are constructed explicitly by the caller with their
/// parameters.
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `name` is not a recognized standalone primitive type.
pub fn parse_primitive_type(name: &str) -> Result<IrType> {
    let mut buf = [0u8; 32];
    let Some(token) = normalize_ascii_token(name, &mut buf) else {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown primitive type {name:?}"
        )));
    };
    match token {
        "null" => Ok(IrType::Null),
        "bool" | "boolean" => Ok(IrType::Boolean),
        "int8" | "i8" => Ok(IrType::Int8),
        "int16" | "i16" => Ok(IrType::Int16),
        "int32" | "i32" => Ok(IrType::Int32),
        "int64" | "i64" => Ok(IrType::Int64),
        "uint8" | "u8" => Ok(IrType::UInt8),
        "uint16" | "u16" => Ok(IrType::UInt16),
        "uint32" | "u32" => Ok(IrType::UInt32),
        "uint64" | "u64" => Ok(IrType::UInt64),
        "float16" | "f16" => Ok(IrType::Float16),
        "float32" | "f32" => Ok(IrType::Float32),
        "float64" | "f64" => Ok(IrType::Float64),
        "date32" | "date" => Ok(IrType::Date32),
        "date64" => Ok(IrType::Date64),
        "binary" => Ok(IrType::Binary),
        "large-binary" => Ok(IrType::LargeBinary),
        "binary-view" => Ok(IrType::BinaryView),
        "uuid" => Ok(IrType::Uuid),
        "string" | "utf8" => Ok(IrType::Utf8),
        "large-string" | "large-utf8" => Ok(IrType::LargeUtf8),
        "string-view" | "utf8-view" => Ok(IrType::Utf8View),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown primitive type {name:?}"
        ))),
    }
}

/// Parses a [`TimeUnit`] (`"second"` / `"seconds"` / `"s"`,
/// `"millisecond"` / `"milliseconds"` / `"ms"`,
/// `"microsecond"` / `"microseconds"` / `"us"`,
/// `"nanosecond"` / `"nanoseconds"` / `"ns"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized time units.
pub fn parse_time_unit(name: &str) -> Result<TimeUnit> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("second" | "seconds" | "s") => Ok(TimeUnit::Second),
        Some("millisecond" | "milliseconds" | "ms") => Ok(TimeUnit::Millisecond),
        Some("microsecond" | "microseconds" | "us") => Ok(TimeUnit::Microsecond),
        Some("nanosecond" | "nanoseconds" | "ns") => Ok(TimeUnit::Nanosecond),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown time unit {name:?}"
        ))),
    }
}

/// Parses an [`IntervalUnit`] (`"year-month"`, `"day-time"`,
/// `"month-day-nano"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized interval units.
pub fn parse_interval_unit(name: &str) -> Result<IntervalUnit> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("year-month") => Ok(IntervalUnit::YearMonth),
        Some("day-time") => Ok(IntervalUnit::DayTime),
        Some("month-day-nano") => Ok(IntervalUnit::MonthDayNano),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown interval unit {name:?}"
        ))),
    }
}

/// Parses a dictionary key integer type (`"int8"`..`"uint64"` or `"i8"`..`"u64"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized dictionary key types.
pub fn parse_dict_key(name: &str) -> Result<DictKey> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("int8" | "i8") => Ok(DictKey::I8),
        Some("int16" | "i16") => Ok(DictKey::I16),
        Some("int32" | "i32") => Ok(DictKey::I32),
        Some("int64" | "i64") => Ok(DictKey::I64),
        Some("uint8" | "u8") => Ok(DictKey::U8),
        Some("uint16" | "u16") => Ok(DictKey::U16),
        Some("uint32" | "u32") => Ok(DictKey::U32),
        Some("uint64" | "u64") => Ok(DictKey::U64),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown dictionary key type {name:?}"
        ))),
    }
}

/// Parses a variable-width [`BinaryLayout`] (`"binary"`, `"large-binary"`,
/// `"binary-view"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized binary layouts.
pub fn parse_binary_layout(name: &str) -> Result<BinaryLayout> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("binary") => Ok(BinaryLayout::Binary),
        Some("large-binary") => Ok(BinaryLayout::LargeBinary),
        Some("binary-view") => Ok(BinaryLayout::BinaryView),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown binary layout {name:?}"
        ))),
    }
}

/// Parses a Parquet [`EdgeInterpolationAlgorithm`] (`"spherical"`,
/// `"vincenty"`, `"thomas"`, `"andoyer"`, `"karney"`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for unrecognized edge interpolation algorithms.
pub fn parse_edge_interpolation_algorithm(name: &str) -> Result<EdgeInterpolationAlgorithm> {
    let mut buf = [0u8; 32];
    match normalize_ascii_token(name, &mut buf) {
        Some("spherical") => Ok(EdgeInterpolationAlgorithm::SPHERICAL),
        Some("vincenty") => Ok(EdgeInterpolationAlgorithm::VINCENTY),
        Some("thomas") => Ok(EdgeInterpolationAlgorithm::THOMAS),
        Some("andoyer") => Ok(EdgeInterpolationAlgorithm::ANDOYER),
        Some("karney") => Ok(EdgeInterpolationAlgorithm::KARNEY),
        _ => Err(ParquetError::invalid_input_fmt(format_args!(
            "Unknown edge interpolation algorithm {name:?}"
        ))),
    }
}

/// Returns the canonical kebab-case type tag for `ty`.
#[must_use]
pub const fn type_name(ty: &IrType) -> &'static str {
    match ty {
        IrType::Null => "null",
        IrType::Boolean => "boolean",
        IrType::Int8 => "int8",
        IrType::Int16 => "int16",
        IrType::Int32 => "int32",
        IrType::Int64 => "int64",
        IrType::UInt8 => "uint8",
        IrType::UInt16 => "uint16",
        IrType::UInt32 => "uint32",
        IrType::UInt64 => "uint64",
        IrType::Float16 => "float16",
        IrType::Float32 => "float32",
        IrType::Float64 => "float64",
        IrType::Timestamp(_, _) => "timestamp",
        IrType::Date32 => "date32",
        IrType::Date64 => "date64",
        IrType::Time32(_) => "time32",
        IrType::Time64(_) => "time64",
        IrType::Duration(_) => "duration",
        IrType::Interval(_) => "interval",
        IrType::Binary => "binary",
        IrType::FixedSizeBinary(_) => "fixed-size-binary",
        IrType::Uuid => "uuid",
        IrType::LargeBinary => "large-binary",
        IrType::BinaryView => "binary-view",
        IrType::Geometry(_, _) => "geometry",
        IrType::Geography(_, _) => "geography",
        IrType::Utf8 => "utf8",
        IrType::LargeUtf8 => "large-utf8",
        IrType::Utf8View => "utf8-view",
        IrType::List(_) => "list",
        IrType::ListView(_) => "list-view",
        IrType::FixedSizeList(_, _) => "fixed-size-list",
        IrType::LargeList(_) => "large-list",
        IrType::LargeListView(_) => "large-list-view",
        IrType::Struct(_) => "struct",
        IrType::Dict { .. } => "dictionary",
        IrType::Decimal32(_, _) => "decimal32",
        IrType::Decimal64(_, _) => "decimal64",
        IrType::Decimal128(_, _) => "decimal128",
        IrType::Decimal256(_, _) => "decimal256",
        IrType::Map(_) => "map",
        _ => "unknown",
    }
}

/// Returns the canonical lowercase name for a [`TimeUnit`].
#[must_use]
pub const fn time_unit_name(unit: TimeUnit) -> &'static str {
    match unit {
        TimeUnit::Second => "second",
        TimeUnit::Millisecond => "millisecond",
        TimeUnit::Microsecond => "microsecond",
        TimeUnit::Nanosecond => "nanosecond",
    }
}

/// Returns the canonical kebab-case name for an [`IntervalUnit`].
#[must_use]
pub const fn interval_unit_name(unit: IntervalUnit) -> &'static str {
    match unit {
        IntervalUnit::YearMonth => "year-month",
        IntervalUnit::DayTime => "day-time",
        IntervalUnit::MonthDayNano => "month-day-nano",
    }
}

/// Returns the canonical name for a [`DictKey`].
#[must_use]
pub const fn dict_key_name(key: DictKey) -> &'static str {
    match key {
        DictKey::I8 => "int8",
        DictKey::I16 => "int16",
        DictKey::I32 => "int32",
        DictKey::I64 => "int64",
        DictKey::U8 => "uint8",
        DictKey::U16 => "uint16",
        DictKey::U32 => "uint32",
        DictKey::U64 => "uint64",
    }
}

/// Returns the canonical kebab-case name for a [`BinaryLayout`].
#[must_use]
pub const fn binary_layout_name(layout: BinaryLayout) -> &'static str {
    match layout {
        BinaryLayout::Binary => "binary",
        BinaryLayout::LargeBinary => "large-binary",
        BinaryLayout::BinaryView => "binary-view",
    }
}

/// Returns the canonical lowercase name for a known
/// [`EdgeInterpolationAlgorithm`], or `None` for unknown wire codes read from
/// a file.
#[must_use]
pub const fn edge_interpolation_algorithm_name(
    algorithm: EdgeInterpolationAlgorithm,
) -> Option<&'static str> {
    match algorithm {
        EdgeInterpolationAlgorithm::SPHERICAL => Some("spherical"),
        EdgeInterpolationAlgorithm::VINCENTY => Some("vincenty"),
        EdgeInterpolationAlgorithm::THOMAS => Some("thomas"),
        EdgeInterpolationAlgorithm::ANDOYER => Some("andoyer"),
        EdgeInterpolationAlgorithm::KARNEY => Some("karney"),
        EdgeInterpolationAlgorithm::_Unknown(_) => None,
    }
}

/// Validates every field and nested type in `schema` for Parquet read/write use.
///
/// Checks that every field name (including list items, struct fields, and map
/// entry/key/value names) is non-empty, structs contain at least one field,
/// `FixedSizeBinary` lengths fit in `i32`, temporal and decimal parameters are
/// within valid bounds, map keys are non-nullable, and nesting depth stays
/// within [`MAX_TYPE_DEPTH`] (counting each `Map` as two levels: list wrapper
/// and entries struct, matching `par1-ir`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// on the first invalid field or type parameter.
pub fn validate_schema(schema: &IrSchema) -> Result<()> {
    for field in schema.fields() {
        check_non_empty(field.name(), "Schema field")?;
        validate_type(field.data_type())?;
    }
    Ok(())
}

/// Validates `ty` iteratively within [`MAX_TYPE_DEPTH`].
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `ty` has invalid parameters, empty nested names, an empty struct, or
/// exceeds [`MAX_TYPE_DEPTH`].
pub fn validate_type(root: &IrType) -> Result<()> {
    let mut stack = vec![(root, 0usize)];
    while let Some((ty, depth)) = stack.pop() {
        if depth >= MAX_TYPE_DEPTH {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Schema nesting depth exceeds maximum of {MAX_TYPE_DEPTH}"
            )));
        }
        match ty {
            IrType::Time32(unit) => {
                if !matches!(unit, TimeUnit::Second | TimeUnit::Millisecond) {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Time32 requires second or millisecond unit, got {}",
                        time_unit_name(*unit)
                    )));
                }
            }
            IrType::Time64(unit) => {
                if !matches!(unit, TimeUnit::Microsecond | TimeUnit::Nanosecond) {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Time64 requires microsecond or nanosecond unit, got {}",
                        time_unit_name(*unit)
                    )));
                }
            }
            IrType::FixedSizeBinary(len) => {
                if i32::try_from(*len).is_err() {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "FixedSizeBinary byte length {len} exceeds i32::MAX"
                    )));
                }
            }
            IrType::Decimal32(p, s) => validate_decimal(*p, *s, 9, "Decimal32")?,
            IrType::Decimal64(p, s) => validate_decimal(*p, *s, 18, "Decimal64")?,
            IrType::Decimal128(p, s) => validate_decimal(*p, *s, 38, "Decimal128")?,
            IrType::Decimal256(p, s) => validate_decimal(*p, *s, 76, "Decimal256")?,
            IrType::Geography(_, geog) => {
                if let Some(EdgeInterpolationAlgorithm::_Unknown(code)) = geog.algorithm {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Unsupported edge interpolation algorithm ({code})"
                    )));
                }
            }
            IrType::List(item)
            | IrType::ListView(item)
            | IrType::LargeList(item)
            | IrType::LargeListView(item)
            | IrType::FixedSizeList(item, _) => {
                check_non_empty(item.name(), "List item field")?;
                stack.push((item.data_type(), depth + 1));
            }
            IrType::Struct(fields) => {
                if fields.is_empty() {
                    return Err(ParquetError::invalid_input(
                        "Struct type must contain at least one field",
                    ));
                }
                for field in fields {
                    check_non_empty(field.name(), "Struct field")?;
                    stack.push((field.data_type(), depth + 1));
                }
            }
            IrType::Dict { value, .. } => {
                stack.push((value, depth + 1));
            }
            IrType::Map(map) => {
                check_non_empty(map.entries_name.as_ref(), "Map entries")?;
                check_non_empty(map.key.name(), "Map key field")?;
                check_non_empty(map.value.name(), "Map value field")?;
                if map.key.is_nullable() {
                    return Err(ParquetError::invalid_input(
                        "Map key field must be non-nullable",
                    ));
                }
                if depth + 1 >= MAX_TYPE_DEPTH {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Schema nesting depth exceeds maximum of {MAX_TYPE_DEPTH}"
                    )));
                }
                stack.push((map.value.data_type(), depth + 2));
                stack.push((map.key.data_type(), depth + 2));
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_non_empty(name: &str, kind: &str) -> Result<()> {
    if name.is_empty() {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{kind} name cannot be empty"
        )));
    }
    Ok(())
}

fn validate_decimal(precision: u8, scale: i8, max_precision: u8, label: &str) -> Result<()> {
    if precision == 0 || precision > max_precision {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{label} precision must be in 1..={max_precision}, got {precision}"
        )));
    }
    if scale < 0 || i16::from(scale) > i16::from(precision) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{label} scale must be in 0..={precision}, got {scale}"
        )));
    }
    Ok(())
}

/// Normalizes a trimmed ASCII token into `buf` (lowercased, `_` -> `-`) with
/// zero heap allocation. Returns `None` if `input` contains non-ASCII bytes or
/// exceeds `buf.len()`.
pub(crate) fn normalize_ascii_token<'a>(input: &str, buf: &'a mut [u8; 32]) -> Option<&'a str> {
    let trimmed = input.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() > buf.len() || !bytes.is_ascii() {
        return None;
    }
    for (dst, &src) in buf.iter_mut().zip(bytes) {
        *dst = match src {
            b'_' => b'-',
            b => b.to_ascii_lowercase(),
        };
    }
    std::str::from_utf8(&buf[..bytes.len()]).ok()
}

#[cfg(test)]
mod tests {
    use par1_format::errors::ParquetErrorKind;
    use par1_ir::schema::{IrField, IrMap};

    use super::*;

    #[test]
    fn parses_primitive_types_and_roundtrips_units() {
        assert_eq!(parse_primitive_type("string").unwrap(), IrType::Utf8);
        assert_eq!(parse_primitive_type("UTF8").unwrap(), IrType::Utf8);
        assert_eq!(parse_primitive_type("bool").unwrap(), IrType::Boolean);
        assert_eq!(
            parse_primitive_type("large_binary").unwrap(),
            IrType::LargeBinary
        );
        assert_eq!(parse_primitive_type("float16").unwrap(), IrType::Float16);
        assert_eq!(type_name(&IrType::Utf8), "utf8");
        assert_eq!(
            type_name(&IrType::FixedSizeList(
                Box::new(IrField::new("item", IrType::Float32, false)),
                1536,
            )),
            "fixed-size-list"
        );
        assert!(matches!(
            parse_primitive_type("decimal128").unwrap_err().kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        // Non-ASCII and overlong tokens fail cleanly without panicking.
        assert!(parse_primitive_type("문자열").is_err());
        assert!(parse_primitive_type(&"a".repeat(64)).is_err());

        for unit in [
            TimeUnit::Second,
            TimeUnit::Millisecond,
            TimeUnit::Microsecond,
            TimeUnit::Nanosecond,
        ] {
            assert_eq!(parse_time_unit(time_unit_name(unit)).unwrap(), unit);
        }
        assert_eq!(parse_time_unit("us").unwrap(), TimeUnit::Microsecond);

        for unit in [
            IntervalUnit::YearMonth,
            IntervalUnit::DayTime,
            IntervalUnit::MonthDayNano,
        ] {
            assert_eq!(parse_interval_unit(interval_unit_name(unit)).unwrap(), unit);
        }
        assert_eq!(
            parse_interval_unit("month_day_nano").unwrap(),
            IntervalUnit::MonthDayNano
        );

        for key in [
            DictKey::I8,
            DictKey::I16,
            DictKey::I32,
            DictKey::I64,
            DictKey::U8,
            DictKey::U16,
            DictKey::U32,
            DictKey::U64,
        ] {
            assert_eq!(parse_dict_key(dict_key_name(key)).unwrap(), key);
        }

        for layout in [
            BinaryLayout::Binary,
            BinaryLayout::LargeBinary,
            BinaryLayout::BinaryView,
        ] {
            assert_eq!(
                parse_binary_layout(binary_layout_name(layout)).unwrap(),
                layout
            );
        }
        assert_eq!(
            parse_binary_layout("large_binary").unwrap(),
            BinaryLayout::LargeBinary
        );
        assert!(parse_binary_layout("fixed").is_err());

        for alg in [
            EdgeInterpolationAlgorithm::SPHERICAL,
            EdgeInterpolationAlgorithm::VINCENTY,
            EdgeInterpolationAlgorithm::THOMAS,
            EdgeInterpolationAlgorithm::ANDOYER,
            EdgeInterpolationAlgorithm::KARNEY,
        ] {
            let name = edge_interpolation_algorithm_name(alg).unwrap();
            assert_eq!(parse_edge_interpolation_algorithm(name).unwrap(), alg);
        }
        assert_eq!(
            edge_interpolation_algorithm_name(EdgeInterpolationAlgorithm::_Unknown(99)),
            None
        );
        assert!(parse_edge_interpolation_algorithm("geodesic").is_err());
        assert_eq!(type_name(&IrType::geometry(None)), "geometry");
        assert_eq!(type_name(&IrType::geography(None, None)), "geography");
    }

    #[test]
    fn validates_geospatial_types_and_rejects_unknown_algorithm() {
        let valid = IrSchema::new(vec![
            IrField::new("geom", IrType::geometry(Some("OGC:CRS84".to_owned())), true),
            IrField::new(
                "geog",
                IrType::geography_with_layout(
                    BinaryLayout::LargeBinary,
                    Some("EPSG:4326".to_owned()),
                    Some(EdgeInterpolationAlgorithm::KARNEY),
                ),
                true,
            ),
        ]);
        validate_schema(&valid).unwrap();

        let unknown_alg = IrType::geography(None, Some(EdgeInterpolationAlgorithm::_Unknown(77)));
        let err = validate_type(&unknown_alg).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
    }

    #[test]
    fn validates_temporal_decimal_struct_fixed_and_map_rules() {
        let valid = IrSchema::new(vec![
            IrField::new("id", IrType::Int64, false),
            IrField::new("price", IrType::Decimal128(18, 2), true),
            IrField::new("t32", IrType::Time32(TimeUnit::Millisecond), true),
            IrField::new("t64", IrType::Time64(TimeUnit::Microsecond), true),
            IrField::new("fixed", IrType::FixedSizeBinary(16), true),
            IrField::new(
                "kv",
                IrType::Map(Box::new(IrMap::new(
                    "entries",
                    IrField::new("key", IrType::Utf8, false),
                    IrField::new("value", IrType::Int32, true),
                    false,
                ))),
                true,
            ),
        ]);
        validate_schema(&valid).unwrap();

        assert!(validate_type(&IrType::Time32(TimeUnit::Nanosecond)).is_err());
        assert!(validate_type(&IrType::Time64(TimeUnit::Second)).is_err());
        assert!(validate_type(&IrType::Decimal32(10, 2)).is_err());
        assert!(validate_type(&IrType::Decimal128(10, -1)).is_err());
        assert!(validate_type(&IrType::Decimal128(10, 11)).is_err());
        assert!(validate_type(&IrType::FixedSizeBinary(u32::MAX)).is_err());
        assert!(validate_type(&IrType::Struct(Box::new([]))).is_err());

        for bad_map in [
            IrMap::new(
                "entries",
                IrField::new("key", IrType::Utf8, true),
                IrField::new("value", IrType::Int32, true),
                false,
            ),
            IrMap::new(
                "",
                IrField::new("key", IrType::Utf8, false),
                IrField::new("value", IrType::Int32, true),
                false,
            ),
            IrMap::new(
                "entries",
                IrField::new("", IrType::Utf8, false),
                IrField::new("value", IrType::Int32, true),
                false,
            ),
            IrMap::new(
                "entries",
                IrField::new("key", IrType::Utf8, false),
                IrField::new("", IrType::Int32, true),
                false,
            ),
        ] {
            assert!(validate_type(&IrType::Map(Box::new(bad_map))).is_err());
        }

        let empty_name = IrSchema::new(vec![IrField::new("", IrType::Int32, false)]);
        assert!(validate_schema(&empty_name).is_err());
    }

    #[test]
    fn rejects_deeply_nested_map_keys_without_stack_overflow() {
        let mut key_ty = IrType::Int32;
        for _ in 0..=MAX_TYPE_DEPTH {
            key_ty = IrType::List(Box::new(IrField::new("item", key_ty, true)));
        }
        let deep_map = IrType::Map(Box::new(IrMap::new(
            "entries",
            IrField::new("key", key_ty, false),
            IrField::new("value", IrType::Int32, true),
            false,
        )));
        let err = validate_type(&deep_map).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
    }
}
