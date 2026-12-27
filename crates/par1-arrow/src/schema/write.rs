//! Conversion of an Arrow schema to a native Parquet schema, and the
//! `ARROW:schema` key-value pair that embeds the Arrow schema in a file.
//!
//! Arrow fields carrying the `geoarrow.wkb` extension type map to Parquet
//! `GEOMETRY` and `GEOGRAPHY` logical types. CRS strings and PROJJSON objects
//! are passed through as opaque metadata without a bundled CRS registry, so
//! callers writing `GEOGRAPHY` columns (non-planar `"edges"`) are responsible
//! for supplying a geographic CRS (`[-180, 180] × [-90, 90]`). Canonical
//! extension types (JSON, UUID), Variant, and File are not mapped.

use std::sync::Arc;

#[cfg(feature = "ipc")]
use arrow_ipc::writer::{DictionaryTracker, IpcDataGenerator, IpcWriteOptions};
use arrow_schema::{DataType, Field, Fields, Schema};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::SchemaDescriptor;

/// The key of the key-value pair that holds the embedded Arrow schema.
pub const ARROW_SCHEMA_META_KEY: &str = "ARROW:schema";

pub use par1_ir::schema::PARQUET_FIELD_ID_META_KEY;

/// The name of the root of the Parquet schema when none is given.
pub const DEFAULT_SCHEMA_ROOT: &str = "arrow_schema";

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
    super::depth::check_depth(schema.fields().iter().map(|f| f.data_type()))?;
    if schema
        .fields()
        .iter()
        .any(|f| has_negative_fsb(f.data_type()))
    {
        return Err(negative_fsb_error(schema, coerce_types));
    }
    let ir = super::arrow_to_ir::write_schema_inner(schema)?;
    let root = Some(schema_root.unwrap_or(DEFAULT_SCHEMA_ROOT));
    par1_ir::schema::ir_to_parquet_schema(&ir, coerce_types, root)
}

fn has_negative_fsb(data_type: &DataType) -> bool {
    match data_type {
        DataType::FixedSizeBinary(width) => *width < 0,
        DataType::Dictionary(_, inner) => has_negative_fsb(inner),
        DataType::RunEndEncoded(_, values)
        | DataType::List(values)
        | DataType::LargeList(values)
        | DataType::ListView(values)
        | DataType::LargeListView(values)
        | DataType::FixedSizeList(values, _)
        | DataType::Map(values, _) => has_negative_fsb(values.data_type()),
        DataType::Struct(children) => children.iter().any(|c| has_negative_fsb(c.data_type())),
        _ => false,
    }
}

fn zero_negative_fsb_field(field: &Field) -> Field {
    field
        .clone()
        .with_data_type(zero_negative_fsb_type(field.data_type()))
}

fn zero_negative_fsb_type(data_type: &DataType) -> DataType {
    let map_field = |f: &Arc<Field>| Arc::new(zero_negative_fsb_field(f));
    match data_type {
        DataType::FixedSizeBinary(width) if *width < 0 => DataType::FixedSizeBinary(0),
        DataType::Dictionary(k, v) => {
            DataType::Dictionary(k.clone(), Box::new(zero_negative_fsb_type(v)))
        }
        DataType::RunEndEncoded(r, v) => DataType::RunEndEncoded(r.clone(), map_field(v)),
        DataType::List(f) => DataType::List(map_field(f)),
        DataType::LargeList(f) => DataType::LargeList(map_field(f)),
        DataType::ListView(f) => DataType::ListView(map_field(f)),
        DataType::LargeListView(f) => DataType::LargeListView(map_field(f)),
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(map_field(f), *n),
        DataType::Map(f, sorted) => DataType::Map(map_field(f), *sorted),
        DataType::Struct(children) => {
            DataType::Struct(children.iter().map(map_field).collect::<Fields>())
        }
        other => other.clone(),
    }
}

/// Validates a depth-checked Arrow schema that contains at least one negative
/// `FixedSizeBinary` width, preserving Arrow translation errors, map-key checks,
/// depth-first field error precedence, and coerced Parquet child names.
#[cold]
#[inline(never)]
fn negative_fsb_error(schema: &Schema, coerce_types: bool) -> ParquetError {
    let sanitized = Schema::new_with_metadata(
        schema
            .fields()
            .iter()
            .map(|f| Arc::new(zero_negative_fsb_field(f)))
            .collect::<Vec<_>>(),
        schema.metadata().clone(),
    );
    if let Err(err) = super::arrow_to_ir::write_schema_inner(&sanitized) {
        return err;
    }
    for field in schema.fields() {
        if let Err(err) = check_field_negative_fsb(field, field.name(), coerce_types) {
            return err;
        }
    }
    unreachable!("caller verified schema contains a negative FixedSizeBinary width")
}

fn check_field_negative_fsb(field: &Field, effective_name: &str, coerce_types: bool) -> Result<()> {
    let mut data_type = field.data_type();
    loop {
        match data_type {
            DataType::Dictionary(_, inner) => data_type = inner,
            DataType::RunEndEncoded(_, values) => data_type = values.data_type(),
            _ => break,
        }
    }
    match data_type {
        DataType::FixedSizeBinary(width) if *width < 0 => {
            Err(ParquetError::general_fmt(format_args!(
                "Invalid FIXED_LEN_BYTE_ARRAY length: {width} for field '{effective_name}'"
            )))
        }
        DataType::Struct(children) if !children.is_empty() => children
            .iter()
            .try_for_each(|c| check_field_negative_fsb(c, c.name(), coerce_types)),
        DataType::List(el)
        | DataType::LargeList(el)
        | DataType::ListView(el)
        | DataType::LargeListView(el)
        | DataType::FixedSizeList(el, _) => {
            let name = if coerce_types { "element" } else { el.name() };
            check_field_negative_fsb(el, name, coerce_types)
        }
        DataType::Map(entries, _) => {
            let DataType::Struct(pair) = entries.data_type() else {
                unreachable!("sanitized write schema validated map entries struct");
            };
            let key_name = if coerce_types { "key" } else { pair[0].name() };
            let val_name = if coerce_types {
                "value"
            } else {
                pair[1].name()
            };
            check_field_negative_fsb(&pair[0], key_name, coerce_types)?;
            check_field_negative_fsb(&pair[1], val_name, coerce_types)
        }
        _ => {
            let single = Schema::new(vec![field.clone().with_name(effective_name)]);
            let ir = super::arrow_to_ir::write_schema_inner(&single)?;
            par1_ir::schema::ir_to_parquet_schema(&ir, coerce_types, None).map(|_| ())
        }
    }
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

#[cfg(feature = "ipc")]
fn hoist_extension_metadata(field: &mut Field, inner: &Field) {
    use super::geoarrow::{ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY};

    if field.metadata().contains_key(ARROW_EXTENSION_NAME_KEY) {
        return;
    }
    let Some(ext_name) = inner.metadata().get(ARROW_EXTENSION_NAME_KEY) else {
        return;
    };
    let mut meta = field.metadata().clone();
    meta.insert(ARROW_EXTENSION_NAME_KEY.to_owned(), ext_name.clone());
    if let Some(ext_meta) = inner.metadata().get(ARROW_EXTENSION_METADATA_KEY) {
        meta.insert(ARROW_EXTENSION_METADATA_KEY.to_owned(), ext_meta.clone());
    } else {
        meta.remove(ARROW_EXTENSION_METADATA_KEY);
    }
    field.set_metadata(meta);
}

/// `field` without the run-end encoding and nested dictionaries that the
/// Parquet reader does not rebuild.
#[cfg(feature = "ipc")]
fn normalize_metadata_field(field: &Field) -> Field {
    match field.data_type() {
        DataType::RunEndEncoded(_, values) => {
            let values = normalize_metadata_field(values);
            let mut out = field
                .clone()
                .with_data_type(values.data_type().clone())
                .with_nullable(field.is_nullable() || values.is_nullable());
            hoist_extension_metadata(&mut out, &values);
            out
        }
        DataType::Dictionary(key, value_type) => {
            // Dictionary values have no field: a non-nullable stand-in keeps
            // the nullability and extension metadata of run-end encoded values.
            let values =
                normalize_metadata_field(&Field::new("", value_type.as_ref().clone(), false));
            let value_type = values.data_type();
            let data_type = if value_type.is_nested() {
                value_type.clone()
            } else {
                DataType::Dictionary(key.clone(), Box::new(value_type.clone()))
            };
            let mut out = field
                .clone()
                .with_data_type(data_type)
                .with_nullable(field.is_nullable() || values.is_nullable());
            hoist_extension_metadata(&mut out, &values);
            out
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
    use super::super::test_gen::{Rng, leaf_types, random_schema};
    use super::*;

    use std::collections::HashMap;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use arrow_schema::{UnionFields, UnionMode};
    use par1_format::schema::SchemaType;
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

    #[test]
    fn every_leaf_type_matches_parquet() {
        let mut converted = 0;
        for data_type in leaf_types() {
            for nullable in [false, true] {
                for metadata in [
                    HashMap::new(),
                    HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), "42".to_string())]),
                    HashMap::from([("adjusted_to_utc".to_string(), String::new())]),
                    HashMap::from([("adjusted_to_utc".to_string(), "true".to_string())]),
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
    fn time_adjusted_to_utc_honors_false_and_zero_values() {
        use arrow_schema::TimeUnit;
        use par1_format::types::{LogicalType, TimeUnit as PqTimeUnit};

        let cases: &[(Option<&str>, bool)] = &[
            (None, false),
            (Some(""), true),
            (Some("true"), true),
            (Some("1"), true),
            (Some("false"), false),
            (Some("False"), false),
            (Some("FALSE"), false),
            (Some(" false "), false),
            (Some("0"), false),
            (Some(" 0 "), false),
        ];
        let units = [
            (DataType::Time32(TimeUnit::Millisecond), PqTimeUnit::MILLIS),
            (DataType::Time64(TimeUnit::Microsecond), PqTimeUnit::MICROS),
            (DataType::Time64(TimeUnit::Nanosecond), PqTimeUnit::NANOS),
        ];

        for &(raw, expected_utc) in cases {
            let meta: HashMap<String, String> = raw
                .map(|v| HashMap::from([("adjusted_to_utc".to_string(), v.to_string())]))
                .unwrap_or_default();
            for (dt, pq_unit) in &units {
                let expected = LogicalType::time(expected_utc, *pq_unit);
                let flat = Field::new("f", dt.clone(), true).with_metadata(meta.clone());
                let dict = Field::new(
                    "d",
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(dt.clone())),
                    true,
                )
                .with_metadata(meta.clone());
                let ree = Field::new(
                    "r",
                    DataType::RunEndEncoded(
                        Arc::new(Field::new("run_ends", DataType::Int32, false)),
                        Arc::new(Field::new("values", dt.clone(), true)),
                    ),
                    true,
                )
                .with_metadata(meta.clone());
                let in_struct = Field::new(
                    "s",
                    DataType::Struct(Fields::from(vec![
                        Field::new("st", dt.clone(), true).with_metadata(meta.clone()),
                    ])),
                    true,
                );
                let in_list = Field::new(
                    "l",
                    DataType::List(Arc::new(
                        Field::new("item", dt.clone(), true).with_metadata(meta.clone()),
                    )),
                    true,
                );
                let schema = Schema::new(vec![flat, dict, ree, in_struct, in_list]);
                let pq = arrow_to_parquet_schema(&schema, false, None).unwrap();
                for leaf in 0..5 {
                    assert_eq!(
                        pq.column(leaf).logical_type(),
                        Some(&expected),
                        "raw={raw:?} dt={dt:?} leaf={leaf}"
                    );
                }
            }
        }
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
        use arrow_schema::TimeUnit::*;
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
