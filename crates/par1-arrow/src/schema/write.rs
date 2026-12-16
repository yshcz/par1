//! Conversion of an Arrow schema to a native Parquet schema, and the
//! `ARROW:schema` key-value pair that embeds the Arrow schema in a file.
//!
//! Canonical extension types (JSON, UUID), Variant, File, and geospatial
//! logical types are not mapped.

#[cfg(any(feature = "ipc", test))]
use std::sync::Arc;

#[cfg(feature = "ipc")]
use arrow_ipc::writer::{DictionaryTracker, IpcDataGenerator, IpcWriteOptions};
use arrow_schema::{DataType, Field, Schema, TimeUnit as ArrowTimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use par1_format::types::{ConvertedType, LogicalType, PhysicalType, Repetition, TimeUnit};

use super::depth::check_depth;

/// The key of the key-value pair that holds the embedded Arrow schema.
pub const ARROW_SCHEMA_META_KEY: &str = "ARROW:schema";

pub use par1_ir::schema::PARQUET_FIELD_ID_META_KEY;

/// The name of the root of the Parquet schema when none is given.
pub const DEFAULT_SCHEMA_ROOT: &str = "arrow_schema";

const LIST_ELEMENT_NAME: &str = "element";
const MAP_ENTRIES_NAME: &str = "key_value";
const MAP_KEY_NAME: &str = "key";
const MAP_VALUE_NAME: &str = "value";

fn invalid_input(message: String) -> ParquetError {
    ParquetError::invalid_input(message)
}

/// Converts an Arrow schema to a Parquet schema whose root is named
/// `schema_root` ([`DEFAULT_SCHEMA_ROOT`] when `None`).
///
/// With `coerce_types`, `Date64` is stored as a 32-bit `DATE`, and the
/// children of lists and maps take the names the Parquet specification
/// prescribes (`element`; `key_value`, `key`, `value`) instead of their Arrow
/// names. Dictionary and run-end encoded fields take the type of their
/// values. The `PARQUET:field_id` metadata of a field, when it is an
/// integer, becomes its field id.
///
/// Errors on an empty struct, a map whose entries are not a struct of two
/// fields, a nullable map key (including nullable run-end encoded key
/// values), a decimal that Parquet cannot annotate (precision 0, negative
/// scale, scale above precision), a negative `FixedSizeBinary` length, a
/// union, and a `Time32`/`Time64` of an invalid unit. Rejects over-deep
/// Arrow type trees before traversing them recursively.
pub fn arrow_to_parquet_schema(
    schema: &Schema,
    coerce_types: bool,
    schema_root: Option<&str>,
) -> Result<SchemaDescriptor> {
    check_depth(schema.fields().iter().map(|f| f.data_type()))?;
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
pub(crate) fn validate_map_key_type(data_type: &DataType) -> Result<()> {
    match data_type {
        DataType::Map(entries, _) => {
            let DataType::Struct(fields) = entries.data_type() else {
                return Err(invalid_input(
                    "DataType::Map should contain a struct field child".to_string(),
                ));
            };
            let [key, _] = fields.as_ref() else {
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

fn convert_field(field: &Field, coerce_types: bool) -> Result<SchemaType> {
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
) -> Result<SchemaType> {
    let repetition = if nullable {
        Repetition::OPTIONAL
    } else {
        Repetition::REQUIRED
    };
    let id = field_id(field);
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
                ArrowTimeUnit::Second => return Ok(leaf(PhysicalType::INT64).build()?.into()),
                ArrowTimeUnit::Millisecond => TimeUnit::MILLIS,
                ArrowTimeUnit::Microsecond => TimeUnit::MICROS,
                ArrowTimeUnit::Nanosecond => TimeUnit::NANOS,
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
        DataType::Time32(ArrowTimeUnit::Second) => Ok(leaf(PhysicalType::INT32).build()?.into()),
        DataType::Time32(ArrowTimeUnit::Millisecond) => Ok(leaf(PhysicalType::INT32)
            .with_logical_type(time_type(field, TimeUnit::MILLIS))
            .build()?
            .into()),
        DataType::Time64(ArrowTimeUnit::Microsecond) => Ok(leaf(PhysicalType::INT64)
            .with_logical_type(time_type(field, TimeUnit::MICROS))
            .build()?
            .into()),
        DataType::Time64(ArrowTimeUnit::Nanosecond) => Ok(leaf(PhysicalType::INT64)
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
            let [key, value] = entry_fields.as_ref() else {
                return Err(invalid_input(
                    "DataType::Map entries must contain two fields".to_string(),
                ));
            };
            let (entries_name, key_name, value_name) = if coerce_types {
                (MAP_ENTRIES_NAME, MAP_KEY_NAME, MAP_VALUE_NAME)
            } else {
                (
                    entries.name().as_str(),
                    key.name().as_str(),
                    value.name().as_str(),
                )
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
        DataType::Union(_, _) => Err(invalid_input(format!(
            "Parquet does not support writing the union field '{name}' (ARROW-8817)"
        ))),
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
    }
}

/// A `TIME` of `unit`, adjusted to UTC when the field's metadata has the key
/// `adjusted_to_utc` (whatever its value).
fn time_type(field: &Field, unit: TimeUnit) -> LogicalType {
    LogicalType::time(field.metadata().contains_key("adjusted_to_utc"), unit)
}

/// The field id of `field`, or `None` when its metadata has none or it is
/// not an `i32`.
fn field_id(field: &Field) -> Option<i32> {
    field
        .metadata()
        .get(PARQUET_FIELD_ID_META_KEY)?
        .parse()
        .ok()
}

/// The length of the smallest FIXED_LEN_BYTE_ARRAY that holds a decimal of
/// `precision` digits.
fn decimal_length_from_precision(precision: u8) -> i32 {
    // digits = floor(log10(2^(8 * n - 1) - 1)), solved for n.
    (((10.0_f64.powi(i32::from(precision)) + 1.0).log2() + 1.0) / 8.0).ceil() as i32
}

/// Embeds `schema` in the file's `key_value_metadata`: removes the first pair
/// whose key is [`ARROW_SCHEMA_META_KEY`], if
/// any, and appends the new pair at the end; metadata that was `None`
/// becomes a list of this one pair.
///
/// The value is the base64 (standard alphabet, padded) of the IPC `Schema`
/// message after a continuation marker (`FF FF FF FF`) and its
/// little-endian `u32` length. Run-end encoding is removed at any depth (a
/// field takes its values' type, nullable when the runs or the values are),
/// and so is a dictionary of a nested type; dictionaries of other types are
/// kept.
///
/// Without the `ipc` feature, this leaves `key_value_metadata` unchanged.
/// Callers must remove or replace any stale embedded schema themselves. If
/// none is present, readers reconstruct the Arrow schema from the Parquet
/// schema alone, so field ids, extension types, dictionary fields, and
/// schema metadata can be lost on a round trip.
pub fn embed_arrow_schema(schema: &Schema, key_value_metadata: &mut Option<Vec<KeyValue>>) {
    embed_arrow_schema_impl(schema, key_value_metadata);
}

#[cfg(feature = "ipc")]
fn embed_arrow_schema_impl(schema: &Schema, key_value_metadata: &mut Option<Vec<KeyValue>>) {
    let metadata = key_value_metadata.get_or_insert_with(Vec::new);
    if let Some(i) = metadata
        .iter()
        .position(|kv| kv.key() == ARROW_SCHEMA_META_KEY)
    {
        metadata.remove(i);
    }
    metadata.push(encoded_arrow_schema(schema));
}

#[cfg(not(feature = "ipc"))]
fn embed_arrow_schema_impl(_schema: &Schema, _key_value_metadata: &mut Option<Vec<KeyValue>>) {}

/// The key-value pair that [`embed_arrow_schema`] appends.
#[cfg(feature = "ipc")]
fn encoded_arrow_schema(schema: &Schema) -> KeyValue {
    let normalized;
    let schema = if schema
        .fields()
        .iter()
        .any(|field| needs_metadata_normalization(field.data_type()))
    {
        let fields: Vec<Field> = schema
            .fields()
            .iter()
            .map(|field| normalize_metadata_field(field))
            .collect();
        normalized = Schema::new_with_metadata(fields, schema.metadata().clone());
        &normalized
    } else {
        schema
    };

    let mut dictionary_tracker = DictionaryTracker::new(true);
    let message = IpcDataGenerator::default()
        .schema_to_bytes_with_dictionary_tracker(
            schema,
            &mut dictionary_tracker,
            &IpcWriteOptions::default(),
        )
        .ipc_message;
    let mut framed = Vec::with_capacity(message.len() + 8);
    framed.extend_from_slice(&[0xFF; 4]);
    framed.extend_from_slice(&(message.len() as u32).to_le_bytes());
    framed.extend_from_slice(&message);

    KeyValue::new(ARROW_SCHEMA_META_KEY.to_string(), base64_encode(&framed))
}

/// Whether `data_type` has run-end encoding, or a dictionary of a nested
/// type, at any depth.
#[cfg(feature = "ipc")]
fn needs_metadata_normalization(data_type: &DataType) -> bool {
    match data_type {
        DataType::RunEndEncoded(_, _) => true,
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| needs_metadata_normalization(field.data_type())),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::Map(field, _) => needs_metadata_normalization(field.data_type()),
        DataType::Dictionary(_, value) => value.is_nested() || needs_metadata_normalization(value),
        _ => false,
    }
}

/// `field` without the run-end encoding and nested dictionaries that the
/// Parquet reader does not rebuild.
#[cfg(feature = "ipc")]
fn normalize_metadata_field(field: &Field) -> Field {
    match field.data_type() {
        DataType::RunEndEncoded(_, values) => {
            let values = normalize_metadata_field(values);
            field
                .clone()
                .with_data_type(values.data_type().clone())
                .with_nullable(field.is_nullable() || values.is_nullable())
        }
        DataType::Dictionary(key, value_type) => {
            // Dictionary values have no field: a non-nullable stand-in keeps
            // the nullability of run-end encoded values.
            let values =
                normalize_metadata_field(&Field::new("", value_type.as_ref().clone(), false));
            let value_type = values.data_type();
            let data_type = if value_type.is_nested() {
                value_type.clone()
            } else {
                DataType::Dictionary(key.clone(), Box::new(value_type.clone()))
            };
            field
                .clone()
                .with_data_type(data_type)
                .with_nullable(field.is_nullable() || values.is_nullable())
        }
        data_type => field
            .clone()
            .with_data_type(normalize_metadata_children(data_type)),
    }
}

#[cfg(feature = "ipc")]
fn normalize_metadata_children(data_type: &DataType) -> DataType {
    let normalize = |field: &Field| Arc::new(normalize_metadata_field(field));
    match data_type {
        DataType::Struct(fields) => {
            DataType::Struct(fields.iter().map(|field| normalize(field)).collect())
        }
        DataType::List(field) => DataType::List(normalize(field)),
        DataType::LargeList(field) => DataType::LargeList(normalize(field)),
        DataType::FixedSizeList(field, size) => DataType::FixedSizeList(normalize(field), *size),
        DataType::ListView(field) => DataType::ListView(normalize(field)),
        DataType::LargeListView(field) => DataType::LargeListView(normalize(field)),
        DataType::Map(field, sorted) => DataType::Map(normalize(field), *sorted),
        _ => data_type.clone(),
    }
}

/// Base64 of `bytes` with the standard alphabet and `=` padding (RFC 4648).
#[cfg(any(feature = "ipc", test))]
pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let triple = (byte(0) << 16) | (byte(1) << 8) | byte(2);
        let sextet = |shift: u32| char::from(ALPHABET[((triple >> shift) & 0x3F) as usize]);
        encoded.push(sextet(18));
        encoded.push(sextet(12));
        encoded.push(if chunk.len() > 1 { sextet(6) } else { '=' });
        encoded.push(if chunk.len() > 2 { sextet(0) } else { '=' });
    }
    encoded
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use std::collections::HashMap;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use arrow_schema::{Fields, IntervalUnit, UnionFields, UnionMode};
    use parquet::arrow::ArrowSchemaConverter;
    #[cfg(feature = "ipc")]
    use parquet::arrow::add_encoded_arrow_schema_to_metadata;
    #[cfg(feature = "ipc")]
    use parquet::file::metadata::KeyValue as PqKeyValue;
    #[cfg(feature = "ipc")]
    use parquet::file::properties::WriterProperties;
    use parquet::schema::types::{SchemaDescriptor as PqSchemaDescriptor, Type as PqType};

    fn parquet_convert(
        schema: &Schema,
        coerce_types: bool,
        root: Option<&str>,
    ) -> parquet::errors::Result<PqSchemaDescriptor> {
        let mut converter = ArrowSchemaConverter::new().with_coerce_types(coerce_types);
        if let Some(root) = root {
            converter = converter.schema_root(root);
        }
        converter.convert(schema)
    }

    fn assert_same_type(ours: &SchemaType, theirs: &PqType, path: &str) {
        let b = theirs.get_basic_info();
        assert_eq!(ours.name(), b.name(), "name at {path}");
        assert_eq!(
            ours.repetition().is_some(),
            b.has_repetition(),
            "repetition at {path}"
        );
        if b.has_repetition() {
            assert_eq!(
                ours.repetition().unwrap().to_string(),
                b.repetition().to_string(),
                "repetition at {path}"
            );
        }
        let our_converted = ours
            .converted_type()
            .map_or_else(|| "NONE".to_string(), |c| c.to_string());
        assert_eq!(
            our_converted,
            b.converted_type().to_string(),
            "converted type at {path}"
        );
        assert_eq!(
            format!("{:?}", ours.logical_type())
                .replace("is_adjusted_to_utc", "is_adjusted_to_u_t_c"),
            format!("{:?}", b.logical_type_ref()),
            "logical type at {path}"
        );
        assert_eq!(
            ours.field_id(),
            b.has_id().then(|| b.id()),
            "field id at {path}"
        );
        match (ours, theirs) {
            (
                SchemaType::Primitive(p),
                PqType::PrimitiveType {
                    physical_type: their_physical_type,
                    type_length: their_type_length,
                    scale: their_scale,
                    precision: their_precision,
                    ..
                },
            ) => {
                assert_eq!(
                    format!("{:?}", p.sort_order()),
                    format!("{:?}", b.sort_order()),
                    "sort order at {path}"
                );
                assert_eq!(
                    p.physical_type().to_string(),
                    their_physical_type.to_string(),
                    "physical type at {path}"
                );
                assert_eq!(
                    p.type_length().unwrap_or(-1),
                    *their_type_length,
                    "length at {path}"
                );
                assert_eq!(p.scale().unwrap_or(-1), *their_scale, "scale at {path}");
                assert_eq!(
                    p.precision().unwrap_or(-1),
                    *their_precision,
                    "precision at {path}"
                );
            }
            (
                SchemaType::Group(g),
                PqType::GroupType {
                    fields: their_fields,
                    ..
                },
            ) => {
                assert_eq!(g.fields().len(), their_fields.len(), "fields at {path}");
                for (a, b) in g.fields().iter().zip(their_fields) {
                    assert_same_type(a, b, &format!("{path}.{}", a.name()));
                }
            }
            _ => panic!("primitive and group at {path}"),
        }
    }

    /// Asserts that every node and every leaf of `ours` equals `theirs`.
    fn assert_same_schema(ours: &SchemaDescriptor, theirs: &PqSchemaDescriptor) {
        assert_same_type(
            &SchemaType::Group(ours.root().clone()),
            theirs.root_schema(),
            ours.name(),
        );
        assert_eq!(ours.num_columns(), theirs.num_columns());
        for (a, b) in ours.columns().iter().zip(theirs.columns()) {
            let path = a.path().to_string();
            assert_eq!(a.path().parts(), b.path().parts(), "path of {path}");
            assert_eq!(a.max_def_level(), b.max_def_level(), "def level of {path}");
            assert_eq!(a.max_rep_level(), b.max_rep_level(), "rep level of {path}");
            assert_eq!(
                a.repeated_ancestor_def_level(),
                b.repeated_ancestor_def_level(),
                "repeated ancestor def level of {path}"
            );
        }
    }

    /// `parquet`'s counterpart of an error, for comparing the variant and the
    /// message (`InvalidInput` is `ArrowError` there).
    fn as_parquet_error(e: &ParquetError) -> parquet::errors::ParquetError {
        use par1_format::errors::ParquetErrorKind as K;
        use parquet::errors::ParquetError as Pq;
        match e.kind() {
            K::General(m) => Pq::General(m.clone().into_owned()),
            K::NYI(m) => Pq::NYI(m.clone().into_owned()),
            K::EOF(m) => Pq::EOF(m.clone().into_owned()),
            K::InvalidInput(m) => Pq::ArrowError(m.clone().into_owned()),
            other => panic!("schema conversion returned {other:?}"),
        }
    }

    /// Converts `schema` with every option and compares with `parquet`;
    /// returns whether the conversion succeeded.
    fn check(schema: &Schema) -> bool {
        let mut ok = false;
        for coerce_types in [false, true] {
            for root in [None, Some("custom_root"), Some("")] {
                let ours = arrow_to_parquet_schema(schema, coerce_types, root);
                let theirs = parquet_convert(schema, coerce_types, root);
                match (&ours, &theirs) {
                    (Ok(a), Ok(b)) => {
                        assert_same_schema(a, b);
                        ok = true;
                    }
                    (Err(a), Err(b)) => {
                        let a = as_parquet_error(a);
                        assert_eq!(format!("{a:?}"), format!("{b:?}"), "error for {schema:?}");
                        assert_eq!(a.to_string(), b.to_string(), "error for {schema:?}");
                    }
                    _ => panic!(
                        "ours {ours:?} but parquet {theirs:?} for {schema:?} \
                         (coerce_types {coerce_types}, root {root:?})"
                    ),
                }
            }
        }
        ok
    }

    #[cfg(feature = "ipc")]
    fn parquet_encoded(schema: &Schema, existing: Option<Vec<PqKeyValue>>) -> Vec<PqKeyValue> {
        let mut props = WriterProperties::builder()
            .set_key_value_metadata(existing)
            .build();
        add_encoded_arrow_schema_to_metadata(schema, &mut props);
        props.key_value_metadata().cloned().unwrap_or_default()
    }

    #[cfg(feature = "ipc")]
    fn check_encoded(schema: &Schema) {
        let ours = encoded_arrow_schema(schema);
        let theirs = parquet_encoded(schema, None);
        assert_eq!(theirs.len(), 1);
        assert_eq!(ours.key(), theirs[0].key.as_str());
        assert_eq!(
            ours.value(),
            theirs[0].value.as_deref(),
            "embedded schema of {schema:?}"
        );
    }

    #[cfg(not(feature = "ipc"))]
    fn check_encoded(_schema: &Schema) {}

    /// A xorshift generator, so that the generated schemas are the same on
    /// every run.
    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        pub(crate) fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        pub(crate) fn one_in(&mut self, n: usize) -> bool {
            self.below(n) == 0
        }

        pub(crate) fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
            &items[self.below(items.len())]
        }
    }

    fn decimal_types() -> Vec<DataType> {
        let mut types = Vec::new();
        for precision in 0..=80_u8 {
            for scale in [0, (precision / 2) as i8, precision as i8, -1] {
                if precision <= 9 {
                    types.push(DataType::Decimal32(precision, scale));
                }
                if precision <= 18 {
                    types.push(DataType::Decimal64(precision, scale));
                }
                if precision <= 38 {
                    types.push(DataType::Decimal128(precision, scale));
                }
                types.push(DataType::Decimal256(precision, scale));
            }
        }
        types.push(DataType::Decimal128(10, 11));
        types.push(DataType::Decimal256(u8::MAX, 0));
        types
    }

    /// Every type without children that `parquet` converts (or rejects)
    /// without panicking.
    pub(crate) fn leaf_types() -> Vec<DataType> {
        use ArrowTimeUnit::*;
        let mut types = vec![
            DataType::Null,
            DataType::Boolean,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
            DataType::Date32,
            DataType::Date64,
            DataType::Time32(Second),
            DataType::Time32(Millisecond),
            DataType::Time64(Microsecond),
            DataType::Time64(Nanosecond),
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Interval(IntervalUnit::DayTime),
            DataType::Interval(IntervalUnit::MonthDayNano),
            DataType::Binary,
            DataType::LargeBinary,
            DataType::BinaryView,
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::FixedSizeBinary(0),
            DataType::FixedSizeBinary(1),
            DataType::FixedSizeBinary(2),
            DataType::FixedSizeBinary(12),
            DataType::FixedSizeBinary(16),
            DataType::FixedSizeBinary(1000),
            DataType::FixedSizeBinary(-1),
        ];
        for unit in [Second, Millisecond, Microsecond, Nanosecond] {
            types.push(DataType::Duration(unit));
            for tz in [None, Some(""), Some("UTC"), Some("+01:00")] {
                types.push(DataType::Timestamp(unit, tz.map(Into::into)));
            }
        }
        types.extend(decimal_types());
        types
    }

    const NAMES: [&str; 9] = [
        "a",
        "item",
        "element",
        "list",
        "key",
        "value",
        "entries",
        "key_value",
        "",
    ];

    fn random_metadata(rng: &mut Rng) -> HashMap<String, String> {
        let mut metadata = HashMap::new();
        if rng.one_in(3) {
            let id = rng.pick(&["0", "7", "-3", "2147483647", "2147483648", "x", " 1"]);
            metadata.insert(PARQUET_FIELD_ID_META_KEY.to_string(), (*id).to_string());
        }
        if rng.one_in(4) {
            metadata.insert("adjusted_to_utc".to_string(), String::new());
        }
        if rng.one_in(6) {
            metadata.insert("other".to_string(), "x".to_string());
        }
        metadata
    }

    fn random_field(rng: &mut Rng, depth: usize, leaves: &[DataType]) -> Field {
        let name = *rng.pick(&NAMES);
        let data_type = random_type(rng, depth, leaves);
        Field::new(name, data_type, rng.one_in(2)).with_metadata(random_metadata(rng))
    }

    fn random_key(rng: &mut Rng) -> DataType {
        rng.pick(&[
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
        ])
        .clone()
    }

    fn random_run_ends(rng: &mut Rng) -> Arc<Field> {
        let data_type = rng
            .pick(&[DataType::Int16, DataType::Int32, DataType::Int64])
            .clone();
        Arc::new(Field::new("run_ends", data_type, false))
    }

    fn random_type(rng: &mut Rng, depth: usize, leaves: &[DataType]) -> DataType {
        if depth == 0 || rng.one_in(4) {
            let leaf = rng.pick(leaves).clone();
            return match rng.below(8) {
                0 => DataType::Dictionary(Box::new(random_key(rng)), Box::new(leaf)),
                1 => DataType::RunEndEncoded(
                    random_run_ends(rng),
                    Arc::new(Field::new("values", leaf, rng.one_in(2))),
                ),
                _ => leaf,
            };
        }
        let child = |rng: &mut Rng| Arc::new(random_field(rng, depth - 1, leaves));
        match rng.below(11) {
            0 | 1 => {
                let n = if rng.one_in(40) { 0 } else { 1 + rng.below(3) };
                DataType::Struct((0..n).map(|_| child(rng)).collect::<Fields>())
            }
            2 => DataType::List(child(rng)),
            3 => DataType::LargeList(child(rng)),
            4 => DataType::ListView(child(rng)),
            5 => DataType::LargeListView(child(rng)),
            6 => DataType::FixedSizeList(child(rng), 1 + rng.below(3) as i32),
            7 | 8 => {
                let key_name = *rng.pick(&["key", "keys", "k"]);
                let key_type = match rng.below(4) {
                    0 => DataType::Dictionary(Box::new(random_key(rng)), Box::new(DataType::Utf8)),
                    1 => DataType::RunEndEncoded(
                        random_run_ends(rng),
                        Arc::new(Field::new("values", DataType::Int32, rng.one_in(4))),
                    ),
                    _ => rng.pick(leaves).clone(),
                };
                let key = Field::new(key_name, key_type, rng.one_in(10))
                    .with_metadata(random_metadata(rng));
                let mut value = random_field(rng, depth - 1, leaves);
                if rng.one_in(2) {
                    value = value.with_name("value");
                }
                let entries_name = *rng.pick(&["entries", "key_value", "kv"]);
                let entries = Field::new(
                    entries_name,
                    DataType::Struct(Fields::from(vec![key, value])),
                    rng.one_in(4),
                );
                DataType::Map(Arc::new(entries), rng.one_in(2))
            }
            9 => DataType::Dictionary(
                Box::new(random_key(rng)),
                Box::new(random_type(rng, depth - 1, leaves)),
            ),
            _ => DataType::RunEndEncoded(
                random_run_ends(rng),
                Arc::new(random_field(rng, depth - 1, leaves).with_name("values")),
            ),
        }
    }

    pub(crate) fn random_schema(rng: &mut Rng, leaves: &[DataType]) -> Schema {
        let n = rng.below(5);
        let depth = rng.below(5);
        let fields: Vec<Field> = (0..n).map(|_| random_field(rng, depth, leaves)).collect();
        let mut metadata = HashMap::new();
        if rng.one_in(3) {
            metadata.insert("schema_key".to_string(), "schema_value".to_string());
            metadata.insert("other_key".to_string(), String::new());
        }
        Schema::new_with_metadata(fields, metadata)
    }

    #[test]
    fn every_leaf_type_matches_parquet() {
        let mut converted = 0;
        for data_type in leaf_types() {
            for nullable in [false, true] {
                for metadata in [
                    HashMap::new(),
                    HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), "42".to_string())]),
                    HashMap::from([("adjusted_to_utc".to_string(), "false".to_string())]),
                ] {
                    let field =
                        Field::new("f", data_type.clone(), nullable).with_metadata(metadata);
                    let wrapped = [
                        field.clone(),
                        field.clone().with_data_type(DataType::Dictionary(
                            Box::new(DataType::Int32),
                            Box::new(data_type.clone()),
                        )),
                        field.clone().with_data_type(DataType::RunEndEncoded(
                            Arc::new(Field::new("run_ends", DataType::Int32, false)),
                            Arc::new(Field::new("values", data_type.clone(), !nullable)),
                        )),
                    ];
                    for field in wrapped {
                        let schema = Schema::new(vec![field]);
                        converted += usize::from(check(&schema));
                        check_encoded(&schema);
                    }
                }
            }
        }
        assert!(converted > 1000, "only {converted} schemas converted");
    }

    #[test]
    fn wide_flat_schema_matches_parquet() {
        let fields: Vec<Field> = leaf_types()
            .into_iter()
            .filter(|data_type| {
                parquet_convert(
                    &Schema::new(vec![Field::new("f", data_type.clone(), true)]),
                    false,
                    None,
                )
                .is_ok()
            })
            .enumerate()
            .map(|(i, data_type)| Field::new(format!("c{i}"), data_type, i % 2 == 0))
            .collect();
        let schema = Schema::new(fields);
        assert!(check(&schema));
        check_encoded(&schema);
    }

    #[test]
    fn generated_nested_schemas_match_parquet() {
        let leaves = leaf_types();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut converted, mut rejected) = (0, 0);
        for _ in 0..4000 {
            let schema = random_schema(&mut rng, &leaves);
            if check(&schema) {
                converted += 1;
            } else {
                rejected += 1;
            }
            check_encoded(&schema);
        }
        assert!(converted > 1000, "only {converted} schemas converted");
        assert!(rejected > 100, "only {rejected} schemas rejected");
    }

    #[test]
    fn list_and_map_names_match_parquet() {
        let element = Arc::new(Field::new("item", DataType::Int32, true));
        let entries = |key: &str, value: &str, nullable_key: bool| {
            Arc::new(Field::new(
                "entries",
                DataType::Struct(Fields::from(vec![
                    Field::new(key, DataType::Utf8, nullable_key),
                    Field::new(value, DataType::List(Arc::clone(&element)), true),
                ])),
                false,
            ))
        };
        let schema = Schema::new(vec![
            Field::new("l", DataType::List(Arc::clone(&element)), true),
            Field::new(
                "ll",
                DataType::LargeList(Arc::new(Field::new(
                    "element",
                    DataType::List(Arc::clone(&element)),
                    false,
                ))),
                false,
            ),
            Field::new("m", DataType::Map(entries("k", "v", false), false), true),
            Field::new(
                "m2",
                DataType::Map(entries("key", "value", false), true),
                false,
            ),
        ]);
        assert!(check(&schema));
        let ours = arrow_to_parquet_schema(&schema, true, None).unwrap();
        let paths: Vec<String> = ours
            .columns()
            .iter()
            .map(|c| c.path().to_string())
            .collect();
        assert_eq!(
            paths,
            [
                "l.list.element",
                "ll.list.element.list.element",
                "m.key_value.key",
                "m.key_value.value.list.element",
                "m2.key_value.key",
                "m2.key_value.value.list.element",
            ]
        );
        let ours = arrow_to_parquet_schema(&schema, false, None).unwrap();
        assert_eq!(ours.column(2).path().to_string(), "m.entries.k");

        let nullable_key = Schema::new(vec![Field::new(
            "m",
            DataType::Map(entries("k", "v", true), false),
            true,
        )]);
        assert!(!check(&nullable_key));
    }

    #[test]
    fn invalid_maps_and_structs_match_parquet() {
        let map = |entries: DataType| {
            DataType::Map(Arc::new(Field::new("entries", entries, false)), false)
        };
        let one = Field::new("key", DataType::Int32, false);
        let schemas = [
            map(DataType::Int32),
            map(DataType::Struct(Fields::from(vec![one.clone()]))),
            map(DataType::Struct(Fields::from(vec![
                one.clone(),
                one.clone(),
                one,
            ]))),
            DataType::Struct(Fields::empty()),
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(Fields::empty()),
                true,
            ))),
        ];
        for data_type in schemas {
            let schema = Schema::new(vec![
                Field::new("ok", DataType::Int32, true),
                Field::new("bad", data_type, true),
            ]);
            assert!(!check(&schema));
        }
        // The map keys of every field are checked before any field is
        // converted.
        let schema = Schema::new(vec![
            Field::new("empty", DataType::Struct(Fields::empty()), true),
            Field::new("bad", map(DataType::Int32), true),
        ]);
        assert!(!check(&schema));
    }

    #[test]
    fn rejects_over_depth_schema_before_recursive_validation() {
        let mut ty = DataType::Int32;
        for _ in 0..super::super::depth::MAX_TYPE_DEPTH {
            ty = DataType::List(Arc::new(Field::new("item", ty, false)));
        }
        let invalid_map = DataType::Map(Arc::new(Field::new("kv", DataType::Int32, false)), false);
        let schema = Schema::new(vec![
            Field::new("bad_map", invalid_map, true),
            Field::new("deep", ty, true),
        ]);
        let error = arrow_to_parquet_schema(&schema, false, None).unwrap_err();
        assert!(
            matches!(
                error.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(_)
            ),
            "{error}"
        );
        assert!(error.to_string().contains("nested deeper"), "{error}");
    }

    #[test]
    fn panics_of_parquet_are_errors() {
        use ArrowTimeUnit::*;
        let union = DataType::Union(
            UnionFields::try_new(vec![0], vec![Field::new("a", DataType::Int32, true)]).unwrap(),
            UnionMode::Dense,
        );
        for data_type in [
            union.clone(),
            DataType::List(Arc::new(Field::new("item", union, true))),
            DataType::Time32(Microsecond),
            DataType::Time32(Nanosecond),
            DataType::Time64(Second),
            DataType::Time64(Millisecond),
        ] {
            let schema = Schema::new(vec![Field::new("f", data_type, true)]);
            let theirs = catch_unwind(AssertUnwindSafe(|| parquet_convert(&schema, false, None)));
            assert!(theirs.is_err(), "parquet converts {schema:?}");
            let ours = arrow_to_parquet_schema(&schema, false, None);
            assert!(
                matches!(
                    (ours).as_ref().map_err(|e| e.kind()),
                    Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
                ),
                "{ours:?}"
            );
        }
    }

    #[cfg(feature = "ipc")]
    #[test]
    fn embedded_schema_matches_parquet() {
        let dictionary =
            |value: DataType| DataType::Dictionary(Box::new(DataType::Int16), Box::new(value));
        let ree = |value: DataType, nullable: bool| {
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", value, nullable)),
            )
        };
        let element = Arc::new(Field::new("item", dictionary(DataType::Utf8), true));
        let schema = Schema::new_with_metadata(
            vec![
                Field::new("d", dictionary(DataType::Utf8), true).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_string(), "1".to_string()),
                    ("k".to_string(), "v".to_string()),
                ])),
                Field::new("dv", dictionary(DataType::Utf8View), false),
                Field::new("db", dictionary(DataType::BinaryView), false),
                Field::new("r", ree(DataType::Int64, true), false),
                Field::new("rd", ree(dictionary(DataType::Utf8), false), false),
                Field::new("dr", dictionary(ree(DataType::Utf8, true)), false),
                Field::new("dl", dictionary(DataType::List(Arc::clone(&element))), true),
                Field::new("l", DataType::List(element), true),
                Field::new(
                    "s",
                    DataType::Struct(Fields::from(vec![Field::new(
                        "x",
                        ree(DataType::Float64, false),
                        false,
                    )])),
                    true,
                ),
            ],
            HashMap::from([
                ("a".to_string(), "1".to_string()),
                ("b".to_string(), "\u{e9}".to_string()),
            ]),
        );
        check_encoded(&schema);
        check_encoded(&Schema::empty());

        // Merging into existing metadata.
        let pairs = |pairs: &[(&str, Option<&str>)]| -> Vec<PqKeyValue> {
            pairs
                .iter()
                .map(|(k, v)| PqKeyValue::new((*k).to_string(), v.map(str::to_string)))
                .collect()
        };
        for existing in [
            None,
            Some(Vec::new()),
            Some(pairs(&[("x", Some("1"))])),
            Some(pairs(&[
                ("x", Some("1")),
                (ARROW_SCHEMA_META_KEY, Some("old")),
                ("y", None),
                (ARROW_SCHEMA_META_KEY, None),
            ])),
        ] {
            let mut ours: Option<Vec<KeyValue>> = existing.as_ref().map(|pairs| {
                pairs
                    .iter()
                    .map(|kv| KeyValue::new(kv.key.clone(), kv.value.clone()))
                    .collect()
            });
            embed_arrow_schema(&schema, &mut ours);

            let theirs = parquet_encoded(&schema, existing);
            let ours: Vec<(String, Option<String>)> = ours
                .unwrap_or_default()
                .into_iter()
                .map(KeyValue::into_parts)
                .collect();
            let theirs: Vec<(String, Option<String>)> =
                theirs.into_iter().map(|kv| (kv.key, kv.value)).collect();
            assert_eq!(ours, theirs);
        }
    }

    #[test]
    fn base64_matches_rfc_4648() {
        for (input, expected) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64_encode(input.as_bytes()), expected);
        }
        let all: Vec<u8> = (0..=255).collect();
        assert!(
            base64_encode(&all).ends_with("+/w=="),
            "{}",
            base64_encode(&all)
        );
    }
}
