//! Maps columnar schemas to the corresponding Parquet schema.

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, Type};
use par1_format::types::{ConvertedType, LogicalType, Repetition, TimeUnit, Type as PhysicalType};
use par1_ir::schema::{DataType, Field, Schema, TimeUnit as IrTimeUnit};

const DEFAULT_SCHEMA_ROOT: &str = "par1_schema";

const LIST_ELEMENT_NAME: &str = "element";
const MAP_ENTRIES_NAME: &str = "key_value";
const MAP_KEY_NAME: &str = "key";
const MAP_VALUE_NAME: &str = "value";

fn invalid_input(message: String) -> ParquetError {
    ParquetError::InvalidInput(message)
}

/// Converts an IR schema to a Parquet schema whose root is named
/// `schema_root` ([`DEFAULT_SCHEMA_ROOT`] when `None`).
///
/// With `coerce_types`, `Date64` is stored as a 32-bit `DATE`, and the
/// children of lists and maps take the names the Parquet specification
/// prescribes (`element`; `key_value`, `key`, `value`) instead of their
/// field names. Dictionary and run-end encoded fields take the type of their
/// values. The `PARQUET:field_id` metadata of a field, when it is an
/// integer, becomes its field id.
///
/// Errors on an empty struct, a map whose entries are not a struct of two
/// fields, a nullable map key (including nullable run-end encoded key
/// values), a decimal that Parquet cannot annotate (precision 0, negative
/// scale, scale above precision), a negative `FixedSizeBinary` length, or a `Time32`/`Time64` of an unsupported unit.
pub(crate) fn ir_to_parquet_schema(
    schema: &Schema,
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

/// Rejects map keys that are nullable once dictionary and run-end encoding
/// are looked through, and map entries that are not a struct of two fields,
/// anywhere in `data_type`.
fn validate_map_key_type(data_type: &DataType) -> Result<()> {
    match data_type {
        DataType::Map(entries, _) => {
            let DataType::Struct(fields) = entries.data_type() else {
                return Err(invalid_input(
                    "DataType::Map should contain a struct field child".to_string(),
                ));
            };
            let [key, _] = fields.as_slice() else {
                return Err(invalid_input(
                    "DataType::Map entries must contain two fields".to_string(),
                ));
            };
            let mut key_type = key.data_type();
            let mut nullable = key.is_nullable();
            loop {
                match key_type {
                    DataType::Dictionary(_, value) => key_type = value,
                    DataType::RunEndEncoded(_, value) => {
                        nullable |= value.is_nullable();
                        key_type = value.data_type();
                    }
                    _ => break,
                }
            }
            if nullable {
                return Err(invalid_input(format!(
                    "Map key field '{}' must be non-nullable, including its encoded values",
                    key.name()
                )));
            }
            validate_map_key_type(entries.data_type())
        }
        DataType::Struct(fields) => fields
            .iter()
            .try_for_each(|field| validate_map_key_type(field.data_type())),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::RunEndEncoded(_, field) => validate_map_key_type(field.data_type()),
        DataType::Dictionary(_, value) => validate_map_key_type(value),
        _ => Ok(()),
    }
}

fn convert_field(field: &Field, coerce_types: bool) -> Result<Type> {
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
    field: &Field,
    name: &str,
    data_type: &DataType,
    nullable: bool,
    coerce_types: bool,
) -> Result<Type> {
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
    let group = |name, logical_type, child: Type| -> Result<Type> {
        Ok(GroupType::builder(name)
            .with_fields(vec![child])
            .with_logical_type(logical_type)
            .with_repetition(repetition)
            .with_id(id)
            .build()?
            .into())
    };
    let integer = |physical_type, bit_width, is_signed| -> Result<Type> {
        Ok(leaf(physical_type)
            .with_logical_type(LogicalType::integer(bit_width, is_signed))
            .build()?
            .into())
    };
    match data_type {
        DataType::Null => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(LogicalType::Unknown)
            .build()?
            .into()),
        DataType::Boolean => Ok(leaf(PhysicalType::BOOLEAN).build()?.into()),
        DataType::Int8 => integer(PhysicalType::INT32, 8, true),
        DataType::Int16 => integer(PhysicalType::INT32, 16, true),
        DataType::Int32 => Ok(leaf(PhysicalType::INT32).build()?.into()),
        DataType::Int64 => Ok(leaf(PhysicalType::INT64).build()?.into()),
        DataType::UInt8 => integer(PhysicalType::INT32, 8, false),
        DataType::UInt16 => integer(PhysicalType::INT32, 16, false),
        DataType::UInt32 => integer(PhysicalType::INT32, 32, false),
        DataType::UInt64 => integer(PhysicalType::INT64, 64, false),
        DataType::Float16 => Ok(leaf(PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_logical_type(LogicalType::Float16)
            .with_length(2)
            .build()?
            .into()),
        DataType::Float32 => Ok(leaf(PhysicalType::FLOAT).build()?.into()),
        DataType::Float64 => Ok(leaf(PhysicalType::DOUBLE).build()?.into()),
        DataType::Duration(_) => Ok(leaf(PhysicalType::INT64).build()?.into()),
        DataType::Timestamp(unit, tz) => {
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
        DataType::Date32 => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(LogicalType::Date)
            .build()?
            .into()),
        DataType::Date64 if coerce_types => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(LogicalType::Date)
            .build()?
            .into()),
        DataType::Date64 => Ok(leaf(PhysicalType::INT64).build()?.into()),
        DataType::Time32(IrTimeUnit::Second) => Ok(leaf(PhysicalType::INT32).build()?.into()),
        DataType::Time32(IrTimeUnit::Millisecond) => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(time_type(field, TimeUnit::MILLIS))
            .build()?
            .into()),
        DataType::Time64(IrTimeUnit::Microsecond) => Ok(leaf(PhysicalType::INT64)
            .with_logical_type(time_type(field, TimeUnit::MICROS))
            .build()?
            .into()),
        DataType::Time64(IrTimeUnit::Nanosecond) => Ok(leaf(PhysicalType::INT64)
            .with_logical_type(time_type(field, TimeUnit::NANOS))
            .build()?
            .into()),
        DataType::Time32(unit) => Err(invalid_input(format!(
            "Invalid unit for Time32: {unit:?} of field '{name}'"
        ))),
        DataType::Time64(unit) => Err(invalid_input(format!(
            "Invalid unit for Time64: {unit:?} of field '{name}'"
        ))),
        DataType::Interval(_) => Ok(leaf(PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_converted_type(ConvertedType::INTERVAL)
            .with_length(12)
            .build()?
            .into()),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            Ok(leaf(PhysicalType::BYTE_ARRAY).build()?.into())
        }
        DataType::FixedSizeBinary(length) => Ok(leaf(PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_length(*length)
            .build()?
            .into()),
        DataType::Decimal32(precision, scale)
        | DataType::Decimal64(precision, scale)
        | DataType::Decimal128(precision, scale)
        | DataType::Decimal256(precision, scale) => {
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
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            Ok(leaf(PhysicalType::BYTE_ARRAY)
                .with_logical_type(LogicalType::String)
                .build()?
                .into())
        }
        DataType::List(element)
        | DataType::FixedSizeList(element, _)
        | DataType::LargeList(element)
        | DataType::ListView(element)
        | DataType::LargeListView(element) => {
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
        DataType::Struct(fields) => {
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
        DataType::Map(entries, _) => {
            let DataType::Struct(entry_fields) = entries.data_type() else {
                return Err(invalid_input(
                    "DataType::Map should contain a struct field child".to_string(),
                ));
            };
            let [key, value] = entry_fields.as_slice() else {
                return Err(invalid_input(
                    "DataType::Map entries must contain two fields".to_string(),
                ));
            };
            let (entries_name, key_name, value_name) = if coerce_types {
                (MAP_ENTRIES_NAME, MAP_KEY_NAME, MAP_VALUE_NAME)
            } else {
                (entries.name(), key.name(), value.name())
            };
            let key = convert(
                key,
                key_name,
                key.data_type(),
                key.is_nullable(),
                coerce_types,
            )?;
            let value = convert(
                value,
                value_name,
                value.data_type(),
                value.is_nullable(),
                coerce_types,
            )?;
            let entries = GroupType::builder(entries_name)
                .with_fields(vec![key, value])
                .with_repetition(Repetition::REPEATED)
                .build()?;
            group(name, LogicalType::Map, entries.into())
        }
        // Dictionary encoding is not part of the schema.
        DataType::Dictionary(_, value) => convert(field, name, value, nullable, coerce_types),
        // Run-end encoding is a physical layout: the column has the type of
        // the values, and is optional when the runs or the values are.
        DataType::RunEndEncoded(_, values) => convert(
            field,
            name,
            values.data_type(),
            nullable || values.is_nullable(),
            coerce_types,
        ),
        _ => Err(ParquetError::NYI(format!(
            "par1 cannot write {data_type} columns yet"
        ))),
    }
}

/// A `TIME` of `unit`, adjusted to UTC when the field's metadata has the key
/// `adjusted_to_utc` (whatever its value).
fn time_type(field: &Field, unit: TimeUnit) -> LogicalType {
    LogicalType::time(field.metadata().contains_key("adjusted_to_utc"), unit)
}

/// The length of the smallest FIXED_LEN_BYTE_ARRAY that holds a decimal of
/// `precision` digits.
fn decimal_length_from_precision(precision: u8) -> i32 {
    // digits = floor(log10(2^(8 * n - 1) - 1)), solved for n.
    (((10.0_f64.powi(i32::from(precision)) + 1.0).log2() + 1.0) / 8.0).ceil() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_leaf_ids_and_normalizes_dictionary_schema() {
        let ty = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8));
        let field = Field::new("label", ty, true)
            .with_metadata([("PARQUET:field_id".to_owned(), "7".to_owned())]);
        let native = Schema::new(vec![field]);
        let parquet = ir_to_parquet_schema(&native, false, Some("records")).unwrap();
        assert_eq!(parquet.root().name(), "records");
        let leaf = parquet.column(0);
        assert_eq!(leaf.physical_type(), PhysicalType::BYTE_ARRAY);
        assert_eq!(leaf.primitive().logical_type(), Some(&LogicalType::String));
        assert_eq!(leaf.primitive().field_id(), Some(7));
    }
}
