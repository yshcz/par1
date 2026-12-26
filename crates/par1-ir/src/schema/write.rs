//! Maps columnar schemas to the corresponding Parquet schema.

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use par1_format::types::{ConvertedType, LogicalType, PhysicalType, Repetition, TimeUnit};

use crate::schema::{
    IrField, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY, TimeUnit as IrTimeUnit,
    time_adjusted_to_utc,
};

const DEFAULT_SCHEMA_ROOT: &str = "par1_schema";

const LIST_ELEMENT_NAME: &str = "element";
const MAP_ENTRIES_NAME: &str = "key_value";
const MAP_KEY_NAME: &str = "key";
const MAP_VALUE_NAME: &str = "value";

fn invalid_input(message: String) -> ParquetError {
    ParquetError::invalid_input(message)
}

/// Converts an IR schema to a Parquet schema whose root is named
/// `schema_root` (`"par1_schema"` when `None`).
///
/// With `coerce_types`, `Date64` is stored as a 32-bit `DATE`, and the
/// children of lists and maps take the names the Parquet specification
/// prescribes (`element`; `key_value`, `key`, `value`) instead of their
/// field names. Dictionary fields take the type of their values. The
/// `PARQUET:field_id` metadata of a field, when it is an integer, becomes its
/// field id.
///
/// Errors on an empty struct, a nullable map key, a decimal that Parquet cannot
/// annotate (precision 0, negative scale, scale above precision), a
/// `FixedSizeBinary` length exceeding `i32::MAX`, or a `Time32`/`Time64` of an
/// unsupported unit.
pub fn ir_to_parquet_schema(
    schema: &IrSchema,
    coerce_types: bool,
    schema_root: Option<&str>,
) -> Result<SchemaDescriptor> {
    for field in schema.fields() {
        validate_map_key_type(field.data_type())?;
    }
    let fields = schema
        .fields()
        .iter()
        .map(|field| convert_field(field, coerce_types))
        .collect::<Result<_>>()?;
    let root = GroupType::builder(schema_root.unwrap_or(DEFAULT_SCHEMA_ROOT))
        .with_fields(fields)
        .build()?;
    SchemaDescriptor::try_new(root)
}

/// Rejects map keys that are nullable once dictionary encoding is looked
/// through anywhere in `data_type`.
pub fn validate_map_key_type(data_type: &IrType) -> Result<()> {
    match data_type {
        IrType::Map(map) => {
            let key = &map.key;
            if key.is_nullable() {
                return Err(invalid_input(format!(
                    "Map key field '{}' must be non-nullable, including its encoded values",
                    key.name()
                )));
            }
            validate_map_key_type(key.data_type())?;
            validate_map_key_type(map.value.data_type())
        }
        IrType::Struct(fields) => fields
            .iter()
            .try_for_each(|field| validate_map_key_type(field.data_type())),
        IrType::List(field)
        | IrType::LargeList(field)
        | IrType::FixedSizeList(field, _)
        | IrType::ListView(field)
        | IrType::LargeListView(field) => validate_map_key_type(field.data_type()),
        IrType::Dict { value, .. } => validate_map_key_type(value),
        _ => Ok(()),
    }
}

fn convert_field(field: &IrField, coerce_types: bool) -> Result<SchemaType> {
    convert(
        field,
        field.name(),
        field.data_type(),
        field.is_nullable(),
        coerce_types,
    )
}

/// Converts `field` as if it were named `name`, of type `data_type` and
/// nullable when `nullable`; its metadata (field id, `adjusted_to_utc`) is
/// taken as it is.
fn convert(
    field: &IrField,
    name: &str,
    data_type: &IrType,
    nullable: bool,
    coerce_types: bool,
) -> Result<SchemaType> {
    let repetition = if nullable {
        Repetition::OPTIONAL
    } else {
        Repetition::REQUIRED
    };
    let id = field.field_id();
    let leaf = |physical_type| {
        PrimitiveType::builder(name, physical_type)
            .with_repetition(repetition)
            .with_id(id)
    };
    let group = |name, logical_type, child: SchemaType| -> Result<SchemaType> {
        Ok(GroupType::builder(name)
            .with_fields(vec![child])
            .with_logical_type(logical_type)
            .with_repetition(repetition)
            .with_id(id)
            .build()?
            .into())
    };
    let integer = |physical_type, bit_width, is_signed| -> Result<SchemaType> {
        Ok(leaf(physical_type)
            .with_logical_type(LogicalType::integer(bit_width, is_signed))
            .build()?
            .into())
    };
    match data_type {
        IrType::Null => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(LogicalType::Unknown)
            .build()?
            .into()),
        IrType::Boolean => Ok(leaf(PhysicalType::BOOLEAN).build()?.into()),
        IrType::Int8 => integer(PhysicalType::INT32, 8, true),
        IrType::Int16 => integer(PhysicalType::INT32, 16, true),
        IrType::Int32 => Ok(leaf(PhysicalType::INT32).build()?.into()),
        IrType::Int64 => Ok(leaf(PhysicalType::INT64).build()?.into()),
        IrType::UInt8 => integer(PhysicalType::INT32, 8, false),
        IrType::UInt16 => integer(PhysicalType::INT32, 16, false),
        IrType::UInt32 => integer(PhysicalType::INT32, 32, false),
        IrType::UInt64 => integer(PhysicalType::INT64, 64, false),
        IrType::Float16 => Ok(leaf(PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_logical_type(LogicalType::Float16)
            .with_length(2)
            .build()?
            .into()),
        IrType::Float32 => Ok(leaf(PhysicalType::FLOAT).build()?.into()),
        IrType::Float64 => Ok(leaf(PhysicalType::DOUBLE).build()?.into()),
        IrType::Duration(_) => Ok(leaf(PhysicalType::INT64).build()?.into()),
        IrType::Timestamp(unit, tz) => {
            let unit = match unit {
                // A logical timestamp or time cannot be in seconds.
                IrTimeUnit::Second => return Ok(leaf(PhysicalType::INT64).build()?.into()),
                IrTimeUnit::Millisecond => TimeUnit::MILLIS,
                IrTimeUnit::Microsecond => TimeUnit::MICROS,
                IrTimeUnit::Nanosecond => TimeUnit::NANOS,
            };
            // Values with a time zone are normalized to UTC.
            let adjusted_to_utc = tz.as_ref().is_some_and(|tz| !tz.is_empty());
            Ok(leaf(PhysicalType::INT64)
                .with_logical_type(LogicalType::timestamp(adjusted_to_utc, unit))
                .build()?
                .into())
        }
        IrType::Date32 => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(LogicalType::Date)
            .build()?
            .into()),
        IrType::Date64 if coerce_types => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(LogicalType::Date)
            .build()?
            .into()),
        IrType::Date64 => Ok(leaf(PhysicalType::INT64).build()?.into()),
        IrType::Time32(IrTimeUnit::Second) => Ok(leaf(PhysicalType::INT32).build()?.into()),
        IrType::Time32(IrTimeUnit::Millisecond) => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(time_type(field, TimeUnit::MILLIS))
            .build()?
            .into()),
        IrType::Time64(IrTimeUnit::Microsecond) => Ok(leaf(PhysicalType::INT64)
            .with_logical_type(time_type(field, TimeUnit::MICROS))
            .build()?
            .into()),
        IrType::Time64(IrTimeUnit::Nanosecond) => Ok(leaf(PhysicalType::INT64)
            .with_logical_type(time_type(field, TimeUnit::NANOS))
            .build()?
            .into()),
        IrType::Time32(unit) => Err(invalid_input(format!(
            "Invalid unit for Time32: {unit:?} of field '{name}'"
        ))),
        IrType::Time64(unit) => Err(invalid_input(format!(
            "Invalid unit for Time64: {unit:?} of field '{name}'"
        ))),
        IrType::Interval(_) => Ok(leaf(PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_converted_type(ConvertedType::INTERVAL)
            .with_length(12)
            .build()?
            .into()),
        IrType::Binary | IrType::LargeBinary | IrType::BinaryView => {
            Ok(leaf(PhysicalType::BYTE_ARRAY).build()?.into())
        }
        IrType::Geometry(_, g) => Ok(leaf(PhysicalType::BYTE_ARRAY)
            .with_logical_type(LogicalType::Geometry((**g).clone()))
            .build()?
            .into()),
        IrType::Geography(_, g) => Ok(leaf(PhysicalType::BYTE_ARRAY)
            .with_logical_type(LogicalType::Geography((**g).clone()))
            .build()?
            .into()),
        IrType::FixedSizeBinary(length) => {
            let length = i32::try_from(*length).map_err(|_| {
                invalid_input(format!(
                    "FixedSizeBinary length {length} exceeds i32::MAX for field '{name}'"
                ))
            })?;
            Ok(leaf(PhysicalType::FIXED_LEN_BYTE_ARRAY)
                .with_length(length)
                .build()?
                .into())
        }
        IrType::Uuid => Ok(leaf(PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_logical_type(LogicalType::Uuid)
            .with_length(16)
            .build()?
            .into()),
        IrType::Decimal32(precision, scale)
        | IrType::Decimal64(precision, scale)
        | IrType::Decimal128(precision, scale)
        | IrType::Decimal256(precision, scale) => {
            // https://github.com/apache/parquet-format/blob/master/LogicalTypes.md#decimal
            let (physical_type, length) = match precision {
                1..=9 => (PhysicalType::INT32, None),
                0 | 10..=18 => (PhysicalType::INT64, None),
                _ => (
                    PhysicalType::FIXED_LEN_BYTE_ARRAY,
                    Some(decimal_length_from_precision(*precision)),
                ),
            };
            let (precision, scale) = (i32::from(*precision), i32::from(*scale));
            Ok(leaf(physical_type)
                .with_length(length)
                .with_logical_type(LogicalType::decimal(scale, precision))
                .with_precision(precision)
                .with_scale(scale)
                .build()?
                .into())
        }
        IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View => Ok(leaf(PhysicalType::BYTE_ARRAY)
            .with_logical_type(LogicalType::String)
            .build()?
            .into()),
        IrType::List(element)
        | IrType::FixedSizeList(element, _)
        | IrType::LargeList(element)
        | IrType::ListView(element)
        | IrType::LargeListView(element) => {
            let element_name = if coerce_types {
                LIST_ELEMENT_NAME
            } else {
                element.name()
            };
            let element = convert(
                element,
                element_name,
                element.data_type(),
                element.is_nullable(),
                coerce_types,
            )?;
            let list = GroupType::builder("list")
                .with_fields(vec![element])
                .with_repetition(Repetition::REPEATED)
                .build()?;
            group(name, LogicalType::List, list.into())
        }
        IrType::Struct(fields) => {
            if fields.is_empty() {
                return Err(invalid_input(
                    "Parquet does not support writing empty structs".to_string(),
                ));
            }
            let fields = fields
                .iter()
                .map(|field| convert_field(field, coerce_types))
                .collect::<Result<_>>()?;
            Ok(GroupType::builder(name)
                .with_fields(fields)
                .with_repetition(repetition)
                .with_id(id)
                .build()?
                .into())
        }
        IrType::Map(map) => {
            let (entries_name, key_name, value_name) = if coerce_types {
                (MAP_ENTRIES_NAME, MAP_KEY_NAME, MAP_VALUE_NAME)
            } else {
                (map.entries_name.as_ref(), map.key.name(), map.value.name())
            };
            let key = convert(
                &map.key,
                key_name,
                map.key.data_type(),
                map.key.is_nullable(),
                coerce_types,
            )?;
            let value = convert(
                &map.value,
                value_name,
                map.value.data_type(),
                map.value.is_nullable(),
                coerce_types,
            )?;
            let entries_id = map
                .entries_meta
                .get(PARQUET_FIELD_ID_META_KEY)
                .and_then(|v| v.parse::<i32>().ok());
            let entries = GroupType::builder(entries_name)
                .with_fields(vec![key, value])
                .with_repetition(Repetition::REPEATED)
                .with_id(entries_id)
                .build()?;
            group(name, LogicalType::Map, entries.into())
        }
        // Dictionary encoding is not part of the schema.
        IrType::Dict { value, .. } => convert(field, name, value, nullable, coerce_types),
    }
}

/// A `TIME` of `unit`, adjusted to UTC according to [`time_adjusted_to_utc`].
fn time_type(field: &IrField, unit: TimeUnit) -> LogicalType {
    LogicalType::time(time_adjusted_to_utc(field.metadata()), unit)
}

/// Returns the byte length of the smallest `FIXED_LEN_BYTE_ARRAY` that holds a
/// signed decimal of `precision` digits.
#[must_use]
pub fn decimal_length_from_precision(precision: u8) -> i32 {
    // digits = floor(log10(2^(8 * n - 1) - 1)), solved for n.
    (((10.0_f64.powi(i32::from(precision)) + 1.0).log2() + 1.0) / 8.0).ceil() as i32
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::schema::IrMap;

    #[test]
    fn map_entries_field_id_is_forwarded() {
        let key = IrField::new("k", IrType::Utf8, false)
            .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_string(), "12".to_string())]);
        let value = IrField::new("v", IrType::Int32, true)
            .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_string(), "13".to_string())]);
        let map = IrMap::new("entries", key.clone(), value.clone(), false).with_entries_meta(
            BTreeMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), "11".to_string())]),
        );
        let field = IrField::new("m", IrType::Map(Box::new(map)), true)
            .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_string(), "10".to_string())]);
        let schema = IrSchema::new(vec![field]);

        for coerce_types in [false, true] {
            let desc = ir_to_parquet_schema(&schema, coerce_types, None).unwrap();
            let root_field = &desc.root().fields()[0];
            assert_eq!(root_field.field_id(), Some(10));
            let SchemaType::Group(map_group) = root_field else {
                panic!("expected map group");
            };
            assert_eq!(map_group.fields()[0].field_id(), Some(11));
        }

        let invalid =
            IrMap::new("entries", key, value, false).with_entries_meta(BTreeMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "invalid".to_string(),
            )]));
        let invalid_schema = IrSchema::new(vec![IrField::new(
            "m",
            IrType::Map(Box::new(invalid)),
            true,
        )]);
        let desc = ir_to_parquet_schema(&invalid_schema, false, None).unwrap();
        let SchemaType::Group(map_group) = &desc.root().fields()[0] else {
            panic!("expected map group");
        };
        assert_eq!(map_group.fields()[0].field_id(), None);
    }

    #[test]
    fn time_adjusted_to_utc_metadata_values() {
        use crate::schema::{ADJUSTED_TO_UTC_META_KEY, DictKey};

        let cases: &[(Option<&str>, bool)] = &[
            (None, false),
            (Some(""), true),
            (Some("true"), true),
            (Some("TRUE"), true),
            (Some("1"), true),
            (Some("false"), false),
            (Some("False"), false),
            (Some("FALSE"), false),
            (Some(" false "), false),
            (Some("\tFALSE\n"), false),
            (Some("0"), false),
            (Some(" 0 "), false),
        ];
        let units = [
            (IrType::Time32(IrTimeUnit::Millisecond), TimeUnit::MILLIS),
            (IrType::Time64(IrTimeUnit::Microsecond), TimeUnit::MICROS),
            (IrType::Time64(IrTimeUnit::Nanosecond), TimeUnit::NANOS),
        ];

        for &(raw, expected_utc) in cases {
            let meta = raw
                .map(|v| BTreeMap::from([(ADJUSTED_TO_UTC_META_KEY.to_string(), v.to_string())]))
                .unwrap_or_default();
            assert_eq!(time_adjusted_to_utc(&meta), expected_utc, "raw={raw:?}");

            for (ir_ty, pq_unit) in &units {
                let expected_lt = LogicalType::time(expected_utc, *pq_unit);
                let flat = IrField::new("t", ir_ty.clone(), true).with_metadata(meta.clone());
                let dict = IrField::new(
                    "d",
                    IrType::Dict {
                        key: DictKey::I32,
                        value: Box::new(ir_ty.clone()),
                        ordered: false,
                    },
                    true,
                )
                .with_metadata(meta.clone());
                let in_struct = IrField::new(
                    "s",
                    IrType::Struct(Box::new([
                        IrField::new("st", ir_ty.clone(), true).with_metadata(meta.clone())
                    ])),
                    true,
                );
                let in_list = IrField::new(
                    "l",
                    IrType::List(Box::new(
                        IrField::new("item", ir_ty.clone(), true).with_metadata(meta.clone()),
                    )),
                    true,
                );
                let schema = IrSchema::new(vec![flat, dict, in_struct, in_list]);
                let desc = ir_to_parquet_schema(&schema, false, None).unwrap();
                for leaf in 0..4 {
                    assert_eq!(
                        desc.column(leaf).logical_type(),
                        Some(&expected_lt),
                        "raw={raw:?} ir_ty={ir_ty:?} leaf={leaf}"
                    );
                }
            }
        }
    }

    #[test]
    fn geospatial_fields_lower_to_parquet_logical_types() {
        use par1_format::types::{EdgeInterpolationAlgorithm, SortOrder};

        use crate::schema::{BinaryLayout, DictKey};

        let geom_default = IrType::geometry(None);
        let geom_crs =
            IrType::geometry_with_layout(BinaryLayout::LargeBinary, Some("EPSG:3857".to_string()));
        let geog_alg = IrType::geography_with_layout(
            BinaryLayout::BinaryView,
            Some("OGC:CRS84".to_string()),
            Some(EdgeInterpolationAlgorithm::KARNEY),
        );

        let schema = IrSchema::new(vec![
            IrField::new("g_bin", geom_default, true),
            IrField::new("g_large", geom_crs, false),
            IrField::new("g_view", geog_alg, true),
            IrField::new(
                "g_dict",
                IrType::dict(
                    DictKey::I32,
                    IrType::geometry(Some("EPSG:3857".to_string())),
                ),
                true,
            ),
            IrField::new(
                "g_list",
                IrType::List(Box::new(IrField::new(
                    "item",
                    IrType::geography(
                        Some("OGC:CRS84".to_string()),
                        Some(EdgeInterpolationAlgorithm::KARNEY),
                    ),
                    true,
                ))),
                true,
            ),
        ]);

        let desc = ir_to_parquet_schema(&schema, false, None).unwrap();
        assert_eq!(desc.num_columns(), 5);
        for leaf in desc.columns() {
            assert_eq!(leaf.physical_type(), PhysicalType::BYTE_ARRAY);
            assert_eq!(leaf.converted_type(), None);
            assert_eq!(leaf.sort_order(), SortOrder::UNDEFINED);
        }
        assert_eq!(
            desc.column(0).logical_type(),
            Some(&LogicalType::geometry(None))
        );
        assert_eq!(
            desc.column(1).logical_type(),
            Some(&LogicalType::geometry(Some("EPSG:3857".to_string())))
        );
        assert_eq!(
            desc.column(2).logical_type(),
            Some(&LogicalType::geography(
                Some("OGC:CRS84".to_string()),
                Some(EdgeInterpolationAlgorithm::KARNEY),
            ))
        );
        assert_eq!(
            desc.column(3).logical_type(),
            Some(&LogicalType::geometry(Some("EPSG:3857".to_string())))
        );
        assert_eq!(
            desc.column(4).logical_type(),
            Some(&LogicalType::geography(
                Some("OGC:CRS84".to_string()),
                Some(EdgeInterpolationAlgorithm::KARNEY),
            ))
        );
    }

    #[test]
    fn with_geospatial_rejects_non_binary_storage() {
        use par1_format::errors::ParquetErrorKind;

        use crate::schema::{DictKey, GeospatialType};

        let geo = GeospatialType::geometry(None);
        for bad_ty in [
            IrType::Utf8,
            IrType::LargeUtf8,
            IrType::Utf8View,
            IrType::FixedSizeBinary(16),
            IrType::Int32,
            IrType::dict(DictKey::I32, IrType::Utf8),
            IrType::List(Box::new(IrField::new("item", IrType::Binary, true))),
        ] {
            let err = bad_ty.with_geospatial(geo.clone()).unwrap_err();
            assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        }
    }
}
