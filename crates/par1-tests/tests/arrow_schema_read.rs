//! Tests of the Parquet to Arrow schema conversion: differential against
//! arrow-rs over generated schemas, the specification's legacy shapes, type
//! rules, the embedded schema, options, requested schemas, lookups,
//! projections, and hostile schemas.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields, IntervalUnit, Schema, TimeUnit};
use par1_format::metadata::KeyValue;
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use par1_format::types::{ConvertedType, LogicalType, PhysicalType, Repetition};
use parquet::arrow::{ProjectionMask, parquet_to_arrow_field_levels, parquet_to_arrow_schema};
use parquet::schema::parser::parse_message_type;

#[cfg(feature = "ipc")]
#[path = "../../par1-arrow/src/schema/test_gen.rs"]
mod test_gen;
#[cfg(not(feature = "ipc"))]
#[expect(dead_code, reason = "only Rng is exercised without the ipc feature")]
#[path = "../../par1-arrow/src/schema/test_gen.rs"]
mod test_gen;

#[cfg(feature = "ipc")]
use par1_arrow::schema::arrow_to_parquet_schema;
use par1_arrow::schema::read::{
    ArrowSchemaMapping, ArrowSchemaOptions, FieldMatching, ParquetField, ParquetFieldKind,
    decode_arrow_schema, parquet_to_arrow, parquet_to_arrow_requested,
};
#[cfg(feature = "ipc")]
use par1_arrow::schema::read::{Int96Timestamp, LossyTarget, MAX_NESTING_DEPTH};
use par1_arrow::schema::{ARROW_SCHEMA_META_KEY, PARQUET_FIELD_ID_META_KEY, embed_arrow_schema};
use test_gen::Rng;
#[cfg(feature = "ipc")]
use test_gen::{leaf_types, random_schema};

fn is_dictionary_value(data_type: &DataType) -> bool {
    use par1_ir::schema::IrType;
    par1_arrow::type_from_arrow_checked(data_type).is_ok_and(|ir| {
        matches!(
            ir,
            IrType::Null
                | IrType::Boolean
                | IrType::Int8
                | IrType::Int16
                | IrType::Int32
                | IrType::Int64
                | IrType::UInt8
                | IrType::UInt16
                | IrType::UInt32
                | IrType::UInt64
                | IrType::Float16
                | IrType::Float32
                | IrType::Float64
                | IrType::Decimal32(_, _)
                | IrType::Decimal64(_, _)
                | IrType::Decimal128(_, _)
                | IrType::Decimal256(_, _)
                | IrType::Date32
                | IrType::Date64
                | IrType::Time32(_)
                | IrType::Time64(_)
                | IrType::Timestamp(_, _)
                | IrType::Duration(_)
                | IrType::Interval(_)
                | IrType::Utf8
                | IrType::LargeUtf8
                | IrType::Utf8View
                | IrType::Binary
                | IrType::LargeBinary
                | IrType::BinaryView
                | IrType::FixedSizeBinary(_)
                | IrType::Uuid
        )
    })
}

fn base64_encode(bytes: &[u8]) -> String {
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

#[cfg(feature = "ipc")]
fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(b - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let pad1 = chunk[2] == b'=';
        let pad2 = chunk[3] == b'=';
        let c = if pad1 { 0 } else { val(chunk[2])? };
        let d = if pad2 { 0 } else { val(chunk[3])? };
        let triple = (a << 18) | (b << 12) | (c << 6) | d;
        out.push((triple >> 16) as u8);
        if !pad1 {
            out.push((triple >> 8) as u8);
        }
        if !pad2 {
            out.push(triple as u8);
        }
    }
    Some(out)
}

fn descriptor(message: &str) -> SchemaDescriptor {
    let parsed = parse_message_type(message).unwrap();
    let SchemaType::Group(root) = par1_tests::reference::schema_type_from_parquet(&parsed).unwrap()
    else {
        panic!("not a group: {message}");
    };
    SchemaDescriptor::try_new(root).unwrap()
}

fn convert(schema: &SchemaDescriptor) -> ArrowSchemaMapping {
    parquet_to_arrow(schema, None, &ArrowSchemaOptions::default()).unwrap()
}

fn convert_message(message: &str) -> ArrowSchemaMapping {
    convert(&descriptor(message))
}

/// The levels of every node in pre-order (the root first), and the leaves.
type Levels = (Vec<(i16, i16, bool)>, Vec<usize>);

/// arrow-rs's schema and levels, or its error (a panic is an error).
fn theirs(schema: &SchemaDescriptor, kv: Option<&[KeyValue]>) -> Result<(Schema, Levels), String> {
    let kv: Option<Vec<_>> = kv.map(|kv| {
        kv.iter()
            .map(par1_tests::reference::key_value_to_parquet)
            .collect()
    });
    catch_unwind(AssertUnwindSafe(|| {
        let pq = par1_tests::reference::schema_descriptor_to_parquet(schema)
            .map_err(|e| e.to_string())?;
        let schema = parquet_to_arrow_schema(&pq, kv.as_ref()).map_err(|e| e.to_string())?;
        let levels = parquet_to_arrow_field_levels(&pq, ProjectionMask::all(), None)
            .map_err(|e| e.to_string())?;
        Ok((schema, their_levels(&format!("{levels:?}"))))
    }))
    .unwrap_or_else(|_| Err("panic".to_string()))
}

/// The levels in the `Debug` of arrow-rs's `FieldLevels` (its
/// `ParquetField` is not public).
fn their_levels(debug: &str) -> Levels {
    let number = |text: &str, key: &str| -> Option<i64> {
        let rest = &text[text.find(key)? + key.len()..];
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        rest[..end].parse().ok()
    };
    let nodes = debug
        .match_indices("ParquetField { rep_level: ")
        .map(|(i, _)| {
            let text = &debug[i..];
            let rep = number(text, "rep_level: ").unwrap() as i16;
            let def = number(text, "def_level: ").unwrap() as i16;
            let nullable = text[text.find("nullable: ").unwrap() + 10..].starts_with("true");
            (rep, def, nullable)
        })
        .collect();
    let leaves = debug
        .match_indices("col_idx: ")
        .map(|(i, _)| number(&debug[i..], "col_idx: ").unwrap() as usize)
        .collect();
    (nodes, leaves)
}

fn our_levels(mapping: &ArrowSchemaMapping) -> Levels {
    fn walk(node: &ParquetField, out: &mut Levels) {
        out.0
            .push((node.rep_level(), node.def_level(), node.nullable()));
        match node.kind() {
            ParquetFieldKind::Primitive { leaf } => out.1.push(*leaf),
            ParquetFieldKind::Struct { children } => {
                children.iter().for_each(|c| walk(c, out));
            }
            ParquetFieldKind::List { element } => walk(element, out),
            ParquetFieldKind::Map { key, value } => {
                walk(key, out);
                walk(value, out);
            }
        }
    }
    let mut out = (Vec::new(), Vec::new());
    if !mapping.fields().is_empty() {
        out.0.push((0, 0, false));
    }
    for field in mapping.fields() {
        walk(field, &mut out);
    }
    out
}

/// arrow-rs's type with the differences of this conversion on purpose:
/// `INTERVAL` is `MonthDayNano` without a hint (arrow-rs drops the months
/// with `DayTime`), and a dictionary of values no writer writes as a
/// dictionary (a dictionary) is its values.
fn expected_type(data_type: &DataType, hinted: bool) -> DataType {
    let field = |f: &FieldRef| {
        Arc::new(
            f.as_ref()
                .clone()
                .with_data_type(expected_type(f.data_type(), hinted)),
        )
    };
    match data_type {
        DataType::Interval(IntervalUnit::DayTime) if !hinted => {
            DataType::Interval(IntervalUnit::MonthDayNano)
        }
        DataType::Dictionary(_, value) if !is_dictionary_value(value) => {
            expected_type(value, hinted)
        }
        DataType::Dictionary(key, value) => {
            DataType::Dictionary(key.clone(), Box::new(expected_type(value, hinted)))
        }
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(field).collect()),
        DataType::List(f) => DataType::List(field(f)),
        DataType::LargeList(f) => DataType::LargeList(field(f)),
        DataType::ListView(f) => DataType::ListView(field(f)),
        DataType::LargeListView(f) => DataType::LargeListView(field(f)),
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(field(f), *n),
        DataType::Map(f, sorted) => DataType::Map(field(f), *sorted),
        other => other.clone(),
    }
}

/// Returns the UTC-adjustment flag (`Some(true)` / `Some(false)`) for valid
/// Parquet `TIME` columns (including legacy `TIME_MILLIS` / `TIME_MICROS`),
/// or `None` otherwise.
fn parquet_time_utc_flag(leaf: &PrimitiveType) -> Option<bool> {
    match (
        leaf.physical_type(),
        leaf.logical_type(),
        leaf.converted_type(),
    ) {
        (PhysicalType::INT32, Some(LogicalType::Time(time)), _)
            if time.unit == par1_format::types::TimeUnit::MILLIS =>
        {
            Some(time.is_adjusted_to_utc)
        }
        (PhysicalType::INT32, None, Some(ConvertedType::TIME_MILLIS)) => Some(true),
        (PhysicalType::INT64, Some(LogicalType::Time(time)), _)
            if matches!(
                time.unit,
                par1_format::types::TimeUnit::MICROS | par1_format::types::TimeUnit::NANOS
            ) =>
        {
            Some(time.is_adjusted_to_utc)
        }
        (PhysicalType::INT64, None, Some(ConvertedType::TIME_MICROS)) => Some(true),
        _ => None,
    }
}

fn expected_field(
    field: &Field,
    node: &ParquetField,
    parquet: &SchemaDescriptor,
    hinted: bool,
) -> Field {
    let data_type = match (field.data_type(), node.kind()) {
        (DataType::Struct(fields), ParquetFieldKind::Struct { children })
            if fields.len() == children.len() =>
        {
            DataType::Struct(
                fields
                    .iter()
                    .zip(children)
                    .map(|(f, n)| Arc::new(expected_field(f, n, parquet, hinted)))
                    .collect(),
            )
        }
        (DataType::List(f), ParquetFieldKind::List { element }) => {
            DataType::List(Arc::new(expected_field(f, element, parquet, hinted)))
        }
        (DataType::LargeList(f), ParquetFieldKind::List { element }) => {
            DataType::LargeList(Arc::new(expected_field(f, element, parquet, hinted)))
        }
        (DataType::ListView(f), ParquetFieldKind::List { element }) => {
            DataType::ListView(Arc::new(expected_field(f, element, parquet, hinted)))
        }
        (DataType::LargeListView(f), ParquetFieldKind::List { element }) => {
            DataType::LargeListView(Arc::new(expected_field(f, element, parquet, hinted)))
        }
        (DataType::FixedSizeList(f, n), ParquetFieldKind::List { element }) => {
            DataType::FixedSizeList(Arc::new(expected_field(f, element, parquet, hinted)), *n)
        }
        (DataType::Map(entries, sorted), ParquetFieldKind::Map { key, value }) => {
            if let DataType::Struct(kv) = entries.data_type()
                && kv.len() == 2
            {
                let k = Arc::new(expected_field(&kv[0], key, parquet, hinted));
                let v = Arc::new(expected_field(&kv[1], value, parquet, hinted));
                DataType::Map(
                    Arc::new(
                        entries
                            .as_ref()
                            .clone()
                            .with_data_type(DataType::Struct(Fields::from(vec![k, v]))),
                    ),
                    *sorted,
                )
            } else {
                expected_type(field.data_type(), hinted)
            }
        }
        _ => expected_type(field.data_type(), hinted),
    };
    let mut out = field.clone().with_data_type(data_type);
    if let ParquetFieldKind::Primitive { leaf } = node.kind() {
        let meta_btree: std::collections::BTreeMap<String, String> = out
            .metadata()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        match parquet_time_utc_flag(parquet.column(*leaf).primitive()) {
            Some(true) if !par1_ir::schema::time_adjusted_to_utc(&meta_btree) => {
                let mut meta = out.metadata().clone();
                meta.insert(
                    par1_ir::schema::ADJUSTED_TO_UTC_META_KEY.to_string(),
                    "true".to_string(),
                );
                out = out.with_metadata(meta);
            }
            Some(false) if par1_ir::schema::time_adjusted_to_utc(&meta_btree) => {
                let mut meta = out.metadata().clone();
                meta.remove(par1_ir::schema::ADJUSTED_TO_UTC_META_KEY);
                out = out.with_metadata(meta);
            }
            _ => {}
        }
    }
    out
}

fn expected_schema(
    schema: &Schema,
    hinted: bool,
    parquet: &SchemaDescriptor,
    nodes: &[ParquetField],
) -> Schema {
    assert_eq!(schema.fields().len(), nodes.len());
    Schema::new_with_metadata(
        schema
            .fields()
            .iter()
            .zip(nodes)
            .map(|(f, n)| expected_field(f, n, parquet, hinted))
            .collect::<Vec<_>>(),
        schema.metadata().clone(),
    )
}

/// Asserts that both conversions fail, or give the same schema and levels.
/// Returns whether they succeeded.
fn assert_agrees(schema: &SchemaDescriptor, kv: Option<&[KeyValue]>, what: &str) -> bool {
    let ours = parquet_to_arrow(schema, kv, &ArrowSchemaOptions::default());
    match (ours, theirs(schema, kv)) {
        (Ok(ours), Ok((theirs, levels))) => {
            let expected = expected_schema(&theirs, kv.is_some(), schema, ours.fields());
            assert_eq!(ours.schema().as_ref(), &expected, "{what}");
            assert_eq!(our_levels(&ours), levels, "levels of {what}");
            true
        }
        (Err(_), Err(_)) => false,
        (ours, theirs) => panic!("ours {ours:?}, arrow-rs {theirs:?} for {what}"),
    }
}

fn field_id_metadata(id: i32) -> HashMap<String, String> {
    HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), id.to_string())])
}

fn field(name: &str, data_type: DataType, nullable: bool) -> FieldRef {
    Arc::new(Field::new(name, data_type, nullable))
}

fn types(mapping: &ArrowSchemaMapping) -> Vec<DataType> {
    mapping
        .schema()
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect()
}

#[cfg(feature = "ipc")]
/// The leaf types of the writer's tests that are valid Arrow types (not a
/// `Decimal256` of more than 76 digits).
fn valid_leaf_types() -> Vec<DataType> {
    leaf_types()
        .into_iter()
        .filter(|t| !matches!(t, DataType::Decimal256(p, _) if *p > 76))
        .collect()
}

#[cfg(feature = "ipc")]
#[test]
fn generated_schemas_match_arrow_rs() {
    let leaves = valid_leaf_types();
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let (mut converted, mut hinted) = (0, 0);
    for i in 0..1500 {
        let arrow = random_schema(&mut rng, &leaves);
        let coerce = rng.one_in(2);
        let Ok(parquet) = arrow_to_parquet_schema(&arrow, coerce, None) else {
            continue;
        };
        converted += usize::from(assert_agrees(&parquet, None, &format!("#{i} {arrow:?}")));

        let mut kv = None;
        embed_arrow_schema(&arrow, &mut kv);
        if rng.one_in(3) {
            kv.get_or_insert_with(Vec::new)
                .push(KeyValue::new("extra".to_string(), "x".to_string()));
        }
        let kv = kv.unwrap();
        hinted += usize::from(assert_agrees(
            &parquet,
            Some(&kv),
            &format!("#{i} hinted {arrow:?}"),
        ));
    }
    assert!(converted > 600, "{converted}");
    assert!(hinted > 600, "{hinted}");
}

#[cfg(feature = "ipc")]
#[test]
fn every_leaf_type_round_trips_through_the_embedded_schema() {
    // With the embedded schema, a file written from an Arrow schema reads
    // back as that schema wherever arrow-rs does.
    for data_type in valid_leaf_types() {
        for nullable in [false, true] {
            let arrow = Schema::new(vec![Field::new("f", data_type.clone(), nullable)]);
            let Ok(parquet) = arrow_to_parquet_schema(&arrow, false, None) else {
                continue;
            };
            let mut kv = None;
            embed_arrow_schema(&arrow, &mut kv);
            let kv = kv.unwrap();
            assert!(assert_agrees(&parquet, Some(&kv), &format!("{arrow:?}")));
            let ours =
                parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
            // IPC drops an empty timezone: the embedded schema as decoded.
            let decoded = decode_arrow_schema(kv[0].value().unwrap()).unwrap();
            assert_eq!(ours.schema().fields(), decoded.fields(), "{data_type}");
        }
    }
}

/// Schemas where this conversion agrees with arrow-rs (or both reject).
const AGREEING: &[&str] = &[
    "message m {}",
    // Every converted type, without logical types.
    "message converted {
        required int32 u8 (UINT_8); required int32 u16 (UINT_16); required int32 u32 (UINT_32);
        required int64 u64 (UINT_64); required int32 i8 (INT_8); required int32 i16 (INT_16);
        required int32 i32 (INT_32); required int64 i64 (INT_64); optional int32 d (DATE);
        optional int32 tm (TIME_MILLIS); optional int64 tu (TIME_MICROS);
        optional int64 tsm (TIMESTAMP_MILLIS); optional int64 tsu (TIMESTAMP_MICROS);
        optional binary s (UTF8); optional binary e (ENUM); optional binary j (JSON);
        optional binary b (BSON); optional int32 d1 (DECIMAL(9,2));
        optional int64 d2 (DECIMAL(18,3)); optional fixed_len_byte_array(16) d3 (DECIMAL(38,4));
        optional fixed_len_byte_array(20) d4 (DECIMAL(40,5)); optional binary d5 (DECIMAL(20,1));
        optional binary d6 (DECIMAL(60,0));
    }",
    // Every logical type of a primitive.
    "message logical {
        required int32 a (INTEGER(8,true)); required int32 b (INTEGER(16,false));
        required int32 c (INTEGER(32,false)); required int64 d (INTEGER(64,false));
        required int64 d2 (INTEGER(64,true)); optional int32 e (DATE);
        optional int32 f (TIME(MILLIS,true)); optional int64 g (TIME(MICROS,false));
        optional int64 h (TIME(NANOS,true)); optional int64 i (TIMESTAMP(MILLIS,true));
        optional int64 j (TIMESTAMP(MICROS,false)); optional int64 k (TIMESTAMP(NANOS,true));
        optional binary l (STRING); optional binary m (ENUM); optional binary n (JSON);
        optional binary o (BSON); optional fixed_len_byte_array(16) p (UUID);
        optional fixed_len_byte_array(2) q (FLOAT16); optional int32 r (UNKNOWN);
        optional binary r2 (UNKNOWN); optional int32 s (DECIMAL(5,2));
        optional fixed_len_byte_array(3) t (DECIMAL(6,1));
        optional fixed_len_byte_array(17) t2 (DECIMAL(10,1)); optional binary t3 (DECIMAL(76,2));
    }",
    "message physical {
        required boolean a; required int32 b; required int64 c; required int96 d;
        required float e; required double f; required binary g;
        required fixed_len_byte_array(7) h; required fixed_len_byte_array(0) i;
    }",
    "message ids {
        required int32 a = 1;
        optional group s = 2 { optional int64 x = 3; required binary y (STRING) = 4; }
        optional group l (LIST) = 5 { repeated group list = 6 { optional int32 element = 7; } }
        optional group m (MAP) = 8 {
            repeated group key_value { required binary key (STRING) = 9; optional int32 value = 10; }
        }
    }",
    // 2-level lists, rule 1: a repeated primitive is the element.
    "message rule1 { optional group my_list (LIST) { repeated int32 element; } }",
    // Rule 2: a repeated group of several fields is a struct element.
    "message rule2 {
        optional group my_list (LIST) {
            repeated group element { required binary str (STRING); required int32 num; }
        }
    }",
    // Rule 3, with a LIST annotation: the element is a list.
    "message rule3 {
        optional group my_list (LIST) { repeated group array (LIST) { repeated int32 array; } }
    }",
    // Rule 4: one field named `array` or `<name>_tuple` is a struct.
    "message rule4 {
        optional group my_list (LIST) { repeated group array { required binary str (STRING); } }
        optional group my_list2 (LIST) {
            repeated group my_list2_tuple { required binary str (STRING); }
        }
    }",
    // Rule 5: otherwise the one field is the element.
    "message rule5 {
        optional group my_list (LIST) { repeated group element { optional binary str (STRING); } }
        required group l2 (LIST) { repeated group bag { required int64 item; } }
        optional group l3 (LIST) {
            repeated group list { optional group element (LIST) { repeated group list { optional int32 element; } } }
        }
    }",
    // Legacy maps.
    "message maps {
        optional group my_map (MAP) {
            repeated group map { required binary str (STRING); required int32 num; }
        }
        optional group my_map2 (MAP_KEY_VALUE) {
            repeated group map { required binary key (STRING); optional int32 value; }
        }
        required group my_map3 (MAP) {
            repeated group map (MAP_KEY_VALUE) { required binary key (UTF8); optional int64 value; }
        }
        optional group set (MAP) { repeated group key_value { required int32 key; } }
        optional group optional_key (MAP) {
            repeated group key_value { optional int32 key; required int32 value; }
        }
        optional group nested (MAP) {
            repeated group key_value {
                required group key { required int32 a; }
                optional group value (MAP) {
                    repeated group key_value { required int32 key; optional group value (LIST) {
                        repeated group list { required double element; }
                    } }
                }
            }
        }
    }",
    // Repeated fields outside LIST groups.
    "message repeated {
        repeated int32 a;
        repeated group b { required int32 x; repeated binary y (STRING); }
        optional group c { repeated group d { repeated int64 e; } }
    }",
    // Groups without leaves are left out.
    "message empty {
        optional group e {}
        required int32 a;
        optional group s { optional group inner {} required int32 b; }
        optional group l (LIST) { repeated group element {} }
    }",
    // Rejected by both.
    "message bad { repeated group l (LIST) { repeated int32 element; } }",
    "message bad { repeated group m (MAP) { repeated group kv { required int32 key; } } }",
    "message bad { optional group l (LIST) { repeated int32 a; repeated int32 b; } }",
    "message bad { optional group l (LIST) { optional int32 a; } }",
    "message bad { optional group l (LIST) {} }",
    "message bad { optional group m (MAP) { optional group kv { required int32 key; required int32 value; } } }",
    "message bad { optional group m (MAP) { repeated int32 kv; } }",
    "message bad {
        optional group m (MAP) { repeated group kv { required int32 a; required int32 b; required int32 c; } }
    }",
    "message bad { optional group m (MAP) { repeated group kv { repeated int32 key; required int32 value; } } }",
    "message bad { optional group m (MAP) {} }",
];

#[test]
fn hand_written_schemas_match_arrow_rs() {
    for message in AGREEING {
        let converted = assert_agrees(&descriptor(message), None, message);
        assert_eq!(converted, !message.starts_with("message bad"), "{message}");
    }
}

#[test]
fn hand_written_types_are_as_specified() {
    let mapping = convert_message(AGREEING[1]);
    use DataType::*;
    let utc = || Some(Arc::<str>::from("UTC"));
    assert_eq!(
        types(&mapping),
        [
            UInt8,
            UInt16,
            UInt32,
            UInt64,
            Int8,
            Int16,
            Int32,
            Int64,
            Date32,
            Time32(TimeUnit::Millisecond),
            Time64(TimeUnit::Microsecond),
            Timestamp(TimeUnit::Millisecond, utc()),
            Timestamp(TimeUnit::Microsecond, utc()),
            Utf8,
            Binary,
            Utf8,
            Binary,
            Decimal128(9, 2),
            Decimal128(18, 3),
            Decimal128(38, 4),
            Decimal256(40, 5),
            Decimal128(20, 1),
            Decimal256(60, 0),
        ]
    );

    let mapping = convert_message(
        "message m {
            required group l (LIST) { repeated group list { optional int32 element; } }
            optional group m (MAP) { repeated group key_value { required binary key (STRING); required int64 value; } }
            repeated int32 r;
        }",
    );
    let fields = mapping.schema().fields();
    assert_eq!(
        fields[0].as_ref(),
        &Field::new("l", List(field("element", Int32, true)), false)
    );
    assert_eq!(
        fields[1].as_ref(),
        &Field::new(
            "m",
            Map(
                field(
                    "key_value",
                    Struct(Fields::from(vec![
                        Field::new("key", Utf8, false),
                        Field::new("value", Int64, false),
                    ])),
                    false
                ),
                false
            ),
            true
        )
    );
    assert_eq!(
        fields[2].as_ref(),
        &Field::new("r", List(field("r", Int32, false)), false)
    );
    assert_eq!(
        our_levels(&mapping),
        (
            vec![
                (0, 0, false),
                (1, 1, false),
                (1, 2, true),
                (1, 2, true),
                (1, 2, false),
                (1, 2, false),
                (1, 1, false),
                (1, 1, false),
            ],
            vec![0, 1, 2, 3],
        )
    );
}

/// Schemas where this conversion differs from arrow-rs on purpose, with the
/// type of the first field it gives.
#[test]
fn hand_written_schemas_that_differ_from_arrow_rs() {
    use DataType::*;
    let cases: Vec<(&str, DataType)> = vec![
        // Rule 3 without a LIST annotation: the repeated group is a struct
        // element (as the specification and Arrow C++ say); arrow-rs makes
        // the inner repeated field the element.
        (
            "message m { optional group l (LIST) { repeated group bag { repeated int32 x; } } }",
            List(field(
                "bag",
                Struct(Fields::from(vec![field(
                    "x",
                    List(field("x", Int32, false)),
                    false,
                )])),
                false,
            )),
        ),
        // Rule 3 with a MAP annotation: the element is a map; arrow-rs
        // makes a list of lists.
        (
            "message m { optional group l (LIST) { repeated group m (MAP) {
                repeated group key_value { required int32 key; optional int32 value; } } } }",
            List(field(
                "m",
                Map(
                    field(
                        "key_value",
                        Struct(Fields::from(vec![
                            Field::new("key", Int32, false),
                            Field::new("value", Int32, true),
                        ])),
                        false,
                    ),
                    false,
                ),
                false,
            )),
        ),
        // A repeated map value is a list; arrow-rs rejects it.
        (
            "message m { optional group m (MAP) { repeated group key_value {
                required int32 key; repeated int32 value; } } }",
            Map(
                field(
                    "key_value",
                    Struct(Fields::from(vec![
                        Field::new("key", Int32, false),
                        Field::new("value", List(field("value", Int32, false)), false),
                    ])),
                    false,
                ),
                false,
            ),
        ),
        // INTERVAL keeps its months; arrow-rs's `DayTime` drops them.
        (
            "message m { optional fixed_len_byte_array(12) i (INTERVAL); }",
            Interval(IntervalUnit::MonthDayNano),
        ),
        // A decimal no Arrow decimal holds is its physical type; arrow-rs
        // makes an invalid `Decimal256(80, 2)`, or fails.
        ("message m { optional binary d (DECIMAL(80,2)); }", Binary),
        (
            "message m { optional fixed_len_byte_array(40) d (DECIMAL(90,0)); }",
            FixedSizeBinary(40),
        ),
    ];
    for (message, expected) in cases {
        let schema = descriptor(message);
        let ours = convert(&schema);
        assert_eq!(ours.schema().field(0).data_type(), &expected, "{message}");
        if let Ok((theirs, _)) = theirs(&schema, None) {
            assert_ne!(ours.schema().as_ref(), &theirs, "{message}");
        }
    }

    // A 2-level list element keeps the field id of its repeated node;
    // arrow-rs drops it.
    let ours =
        convert_message("message m { optional group l (LIST) = 1 { repeated int32 e = 2; } }");
    assert_eq!(
        ours.schema().field(0),
        &Field::new(
            "l",
            List(Arc::new(
                Field::new("e", Int32, false).with_metadata(field_id_metadata(2))
            )),
            true
        )
        .with_metadata(field_id_metadata(1))
    );
}

/// A primitive of `physical` with `logical` and `converted` types.
fn leaf(
    physical: PhysicalType,
    logical: Option<LogicalType>,
    converted: Option<ConvertedType>,
) -> PrimitiveType {
    PrimitiveType::builder("f", physical)
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_length((physical == PhysicalType::FIXED_LEN_BYTE_ARRAY).then_some(4))
        .build()
        .unwrap()
}

fn single(primitive: PrimitiveType) -> SchemaDescriptor {
    SchemaDescriptor::try_new(
        GroupType::builder("m")
            .with_fields(vec![primitive.into()])
            .build()
            .unwrap(),
    )
    .unwrap()
}

#[test]
fn unknown_annotations_fall_back_to_the_physical_type() {
    use PhysicalType::*;
    let unknown = || Some(LogicalType::_Unknown { field_id: 99 });
    for (physical, expected) in [
        (BOOLEAN, DataType::Boolean),
        (INT32, DataType::Int32),
        (INT64, DataType::Int64),
        (INT96, DataType::Timestamp(TimeUnit::Nanosecond, None)),
        (FLOAT, DataType::Float32),
        (DOUBLE, DataType::Float64),
        (BYTE_ARRAY, DataType::Binary),
        (FIXED_LEN_BYTE_ARRAY, DataType::FixedSizeBinary(4)),
    ] {
        for (logical, converted) in [(unknown(), None), (None, Some(ConvertedType::_Unknown(77)))] {
            let mapping = convert(&single(leaf(physical, logical.clone(), converted)));
            assert_eq!(
                mapping.schema().field(0).data_type(),
                &expected,
                "{physical}"
            );
        }
        // UNKNOWN is null whatever the physical type.
        let mapping = convert(&single(leaf(physical, Some(LogicalType::Unknown), None)));
        assert_eq!(mapping.schema().field(0).data_type(), &DataType::Null);
    }
    // arrow-rs rejects an unknown logical type of INT32 and INT64.
    assert!(theirs(&single(leaf(INT32, unknown(), None)), None).is_err());
}

#[test]
fn contradictory_group_annotations_are_errors() {
    let element = PrimitiveType::builder("element", PhysicalType::INT32)
        .with_repetition(Repetition::REPEATED)
        .build()
        .unwrap();
    let group = GroupType::builder("g")
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::List)
        .with_converted_type(ConvertedType::MAP)
        .with_fields(vec![element.clone().into()])
        .build()
        .unwrap();
    let schema = SchemaDescriptor::try_new(
        GroupType::builder("m")
            .with_fields(vec![group.into()])
            .build()
            .unwrap(),
    )
    .unwrap();
    let error = parquet_to_arrow(&schema, None, &ArrowSchemaOptions::default()).unwrap_err();
    assert!(
        error.to_string().contains("both a list and a map"),
        "{error}"
    );

    // A primitive-only annotation on a group is ignored: a struct.
    let group = GroupType::builder("g")
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::String)
        .with_fields(vec![
            PrimitiveType::builder("x", PhysicalType::INT32)
                .build()
                .unwrap()
                .into(),
        ])
        .build()
        .unwrap();
    let schema = SchemaDescriptor::try_new(
        GroupType::builder("m")
            .with_fields(vec![group.into()])
            .build()
            .unwrap(),
    )
    .unwrap();
    assert!(matches!(
        convert(&schema).schema().field(0).data_type(),
        DataType::Struct(_)
    ));
}

#[cfg(feature = "ipc")]
fn embedded(schema: &Schema) -> Vec<KeyValue> {
    let mut kv = None;
    embed_arrow_schema(schema, &mut kv);
    kv.unwrap()
}

#[test]
fn absent_or_undecodable_embedded_schema_gives_the_defaults() {
    let parquet = descriptor(
        "message m { optional binary s (STRING); optional binary b; optional int64 t; }",
    );
    let defaults = [DataType::Utf8, DataType::Binary, DataType::Int64];
    assert_eq!(types(&convert(&parquet)), defaults);
    for value in [Some("not base64!"), Some("AAAA"), Some(""), None] {
        let kv = vec![
            KeyValue::new("ARROW:schema".to_string(), value.map(str::to_string)),
            KeyValue::new("k".to_string(), "v".to_string()),
            KeyValue::new("no_value".to_string(), None),
        ];
        let mapping =
            parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
        assert_eq!(types(&mapping), defaults);
        assert_eq!(
            mapping.schema().metadata(),
            &HashMap::from([("k".to_string(), "v".to_string())])
        );
    }
    // arrow-rs fails on an undecodable one.
    let kv = vec![KeyValue::new(
        "ARROW:schema".to_string(),
        "AAAA".to_string(),
    )];
    assert!(theirs(&parquet, Some(&kv)).is_err());
}

#[cfg(feature = "ipc")]
#[test]
fn trailing_valueless_schema_keeps_the_last_value_bearing_hint() {
    let parquet = descriptor("message m { optional binary s (STRING); }");
    let mut kv = embedded(&Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
    kv.extend(embedded(&Schema::new(vec![Field::new(
        "s",
        DataType::LargeUtf8,
        true,
    )])));
    kv.push(KeyValue::new(ARROW_SCHEMA_META_KEY.to_string(), None));

    let mapping = parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
    assert_eq!(types(&mapping), [DataType::LargeUtf8]);
    assert!(
        !mapping
            .schema()
            .metadata()
            .contains_key(ARROW_SCHEMA_META_KEY)
    );
}

#[cfg(feature = "ipc")]
#[test]
fn malformed_last_schema_does_not_use_an_earlier_hint() {
    let parquet = descriptor("message m { optional binary s (STRING); }");
    let mut kv = embedded(&Schema::new(vec![Field::new(
        "s",
        DataType::LargeUtf8,
        true,
    )]));
    kv.push(KeyValue::new(
        ARROW_SCHEMA_META_KEY.to_string(),
        "not base64!".to_string(),
    ));

    let mapping = parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
    assert_eq!(types(&mapping), [DataType::Utf8]);
    assert!(
        !mapping
            .schema()
            .metadata()
            .contains_key(ARROW_SCHEMA_META_KEY)
    );
}

#[cfg(not(feature = "ipc"))]
#[test]
fn without_ipc_the_embedded_schema_is_ignored() {
    let value = base64_encode(b"not an IPC message");
    let kv = vec![KeyValue::new(
        ARROW_SCHEMA_META_KEY.to_string(),
        value.clone(),
    )];
    let parquet = descriptor("message m { optional int32 a; }");
    let mapping = parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
    assert_eq!(types(&mapping), [DataType::Int32]);
    assert!(mapping.schema().metadata().is_empty());
    for input in [value.as_str(), "not base64!"] {
        let error = decode_arrow_schema(input).unwrap_err();
        assert!(
            matches!(
                error.kind(),
                par1_format::errors::ParquetErrorKind::General(reason)
                    if reason == "The embedded Arrow schema needs the `ipc` feature"
            ),
            "{error}"
        );
    }
    let mut metadata = Some(kv.clone());
    embed_arrow_schema(&Schema::empty(), &mut metadata);
    assert_eq!(metadata, Some(kv));
}

#[cfg(feature = "ipc")]
#[test]
fn inconsistent_embedded_schema_is_ignored_where_it_does_not_fit() {
    let parquet = descriptor(
        "message m {
            optional binary s (STRING);
            optional group g { optional binary a; optional int64 b; }
            optional group l (LIST) { repeated group list { optional binary element; } }
        }",
    );
    let hint = |g: DataType, l: DataType| {
        Schema::new_with_metadata(
            vec![
                Field::new("s", DataType::LargeUtf8, true),
                Field::new("g", g, true),
                Field::new("l", l, true),
            ],
            HashMap::from([("from_hint".to_string(), "1".to_string())]),
        )
    };
    let good_struct = DataType::Struct(Fields::from(vec![
        Field::new("a", DataType::LargeBinary, true),
        Field::new("b", DataType::Duration(TimeUnit::Second), true),
    ]));
    let good_list = DataType::LargeList(field("element", DataType::Utf8, true));
    let cases = [
        // Fits.
        (
            hint(good_struct.clone(), good_list.clone()),
            [true, true, true],
        ),
        // A struct of other names, or a list hint for it.
        (
            hint(
                DataType::Struct(Fields::from(vec![
                    Field::new("x", DataType::LargeBinary, true),
                    Field::new("b", DataType::Duration(TimeUnit::Second), true),
                ])),
                good_list.clone(),
            ),
            [true, false, true],
        ),
        (
            hint(good_list.clone(), good_list.clone()),
            [true, false, true],
        ),
        // A struct of another length; a struct hint for a list.
        (
            hint(
                DataType::Struct(Fields::from(vec![Field::new("a", DataType::Utf8, true)])),
                good_struct.clone(),
            ),
            [true, false, false],
        ),
        // A leaf type that cannot be read leaves the default.
        (
            hint(good_struct.clone(), DataType::Int32),
            [true, true, false],
        ),
    ];
    let defaults = types(&convert(&parquet));
    for (hint, fits) in cases {
        let kv = embedded(&hint);
        let mapping =
            parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
        for (i, fits) in fits.into_iter().enumerate() {
            let expected = if fits {
                hint.field(i).data_type()
            } else {
                &defaults[i]
            };
            assert_eq!(
                mapping.schema().field(i).data_type(),
                expected,
                "{hint:?} {i}"
            );
        }
        assert_eq!(mapping.schema().metadata()["from_hint"], "1");
        assert_eq!(our_levels(&mapping), our_levels(&convert(&parquet)));
    }
    // The root of another length is ignored whole.
    let kv = embedded(&Schema::new(vec![Field::new(
        "s",
        DataType::LargeUtf8,
        true,
    )]));
    let mapping = parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
    assert_eq!(types(&mapping), defaults);
    assert!(theirs(&parquet, Some(&kv)).is_err());
}

#[cfg(feature = "ipc")]
#[test]
fn embedded_metadata_does_not_override_the_file() {
    let parquet = descriptor("message m { optional int32 a; }");
    let arrow = Schema::new_with_metadata(
        vec![Field::new("a", DataType::Int32, true)],
        HashMap::from([
            ("shared".to_string(), "hint".to_string()),
            ("only_hint".to_string(), "h".to_string()),
        ]),
    );
    let mut kv = Some(vec![KeyValue::new(
        "shared".to_string(),
        "file".to_string(),
    )]);
    embed_arrow_schema(&arrow, &mut kv);
    let kv = kv.unwrap();
    assert!(assert_agrees(&parquet, Some(&kv), "metadata"));
    let mapping = parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
    let metadata = mapping.schema().metadata();
    assert_eq!(metadata["shared"], "file");
    assert_eq!(metadata["only_hint"], "h");
    assert!(!metadata.contains_key("ARROW:schema"));
}

#[cfg(feature = "ipc")]
#[test]
fn embedded_schema_hints_types() {
    use DataType::*;
    let parquet = descriptor(
        "message m {
            optional int96 i96;
            optional int64 ts (TIMESTAMP(NANOS,false));
            optional int64 tsn (TIMESTAMP(MICROS,false));
            optional int64 tsu (TIMESTAMP(MICROS,true));
            optional int64 tsu_bad (TIMESTAMP(MICROS,true));
            optional binary s (STRING);
            optional int32 d (DECIMAL(5,2));
        }",
    );
    let tz = || Some(Arc::<str>::from("Europe/Paris"));
    let hinted = Schema::new(vec![
        Field::new("i96", Timestamp(TimeUnit::Millisecond, tz()), true),
        // A unit change of an INT64 timestamp would misread the values.
        Field::new("ts", Timestamp(TimeUnit::Millisecond, None), true),
        // A timezone hint on a timezone-naive INT64 timestamp is ignored.
        Field::new("tsn", Timestamp(TimeUnit::Microsecond, tz()), true),
        Field::new("tsu", Timestamp(TimeUnit::Microsecond, tz()), true),
        // A naive/empty timezone hint on a UTC-adjusted timestamp is ignored.
        Field::new(
            "tsu_bad",
            Timestamp(TimeUnit::Microsecond, Some("".into())),
            true,
        ),
        Field::new("s", Dictionary(Box::new(Int8), Box::new(Utf8View)), true),
        // A decimal of another scale would misread the values.
        Field::new("d", Decimal32(5, 3), true),
    ]);
    let mapping = parquet_to_arrow(
        &parquet,
        Some(&embedded(&hinted)),
        &ArrowSchemaOptions::default(),
    )
    .unwrap();
    assert_eq!(
        types(&mapping),
        [
            Timestamp(TimeUnit::Millisecond, tz()),
            Timestamp(TimeUnit::Nanosecond, None),
            Timestamp(TimeUnit::Microsecond, None),
            Timestamp(TimeUnit::Microsecond, tz()),
            Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            Dictionary(Box::new(Int8), Box::new(Utf8View)),
            Decimal128(5, 2),
        ]
    );
}

#[cfg(feature = "ipc")]
#[test]
fn options_choose_types() {
    use DataType::*;
    let parquet = descriptor(
        "message m {
            optional binary s (STRING);
            optional binary b;
            optional binary e (ENUM);
            optional int96 t;
            optional group l (LIST) { repeated group list { optional binary element; } }
        }",
    );
    let hint = Schema::new(vec![
        Field::new("s", LargeUtf8, true),
        Field::new(
            "b",
            Dictionary(Box::new(Int32), Box::new(LargeBinary)),
            true,
        ),
        Field::new("e", Binary, true),
        Field::new("t", Timestamp(TimeUnit::Second, None), true),
        Field::new("l", List(field("element", LargeBinary, true)), true),
    ]);
    let kv = embedded(&hint);
    let run = |options: ArrowSchemaOptions| {
        let mapping = parquet_to_arrow(&parquet, Some(&kv), &options).unwrap();
        let mut types = types(&mapping);
        let List(element) = types.pop().unwrap() else {
            panic!()
        };
        types.push(element.data_type().clone());
        types
    };
    let dictionary = |value| Dictionary(Box::new(Int32), Box::new(value));
    assert_eq!(
        run(ArrowSchemaOptions::default()),
        [
            LargeUtf8,
            dictionary(LargeBinary),
            Binary,
            Timestamp(TimeUnit::Second, None),
            LargeBinary
        ]
    );
    assert_eq!(
        run(ArrowSchemaOptions {
            use_embedded_arrow_schema: false,
            ..Default::default()
        }),
        [
            Utf8,
            Binary,
            Binary,
            Timestamp(TimeUnit::Nanosecond, None),
            Binary
        ]
    );
    assert_eq!(
        run(ArrowSchemaOptions {
            binary_as_string: true,
            force_view_types: true,
            ..Default::default()
        }),
        [
            Utf8View,
            dictionary(LargeUtf8),
            BinaryView,
            Timestamp(TimeUnit::Second, None),
            Utf8View
        ]
    );
    let int96 = Int96Timestamp {
        unit: TimeUnit::Microsecond,
        timezone: Some("UTC".into()),
    };
    assert_eq!(
        run(ArrowSchemaOptions {
            int96: Some(int96),
            use_embedded_arrow_schema: false,
            binary_as_string: true,
            ..Default::default()
        })[1..4],
        [
            Utf8,
            Binary,
            Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
        ]
    );
}

const REQUESTED_PARQUET: &str = "message m {
    required int32 a = 1;
    optional binary b = 2;
    optional group s = 3 { optional int64 x = 4; required binary y (STRING) = 5; }
    optional group l (LIST) = 6 { repeated group list { optional int96 element = 7; } }
    optional group m (MAP) = 8 {
        repeated group key_value { required binary key (STRING) = 9; optional int32 value = 10; }
    }
}";

fn with_id(field: Field, id: i32) -> Field {
    field.with_metadata(field_id_metadata(id))
}

#[test]
fn requested_schema_matches_by_name_id_and_position() {
    use DataType::*;
    let parquet = descriptor(REQUESTED_PARQUET);
    let struct_type = |x: &str, y: &str| {
        Struct(Fields::from(vec![
            with_id(Field::new(y, LargeUtf8, true), 5),
            with_id(Field::new(x, Timestamp(TimeUnit::Second, None), true), 4),
        ]))
    };
    let requested = |names: [&str; 5]| {
        Schema::new_with_metadata(
            vec![
                with_id(
                    Field::new(names[0], struct_type(names[1], names[2]), true),
                    3,
                ),
                with_id(Field::new(names[3], Utf8View, true), 2),
                with_id(
                    Field::new(
                        names[4],
                        LargeList(field("item", Timestamp(TimeUnit::Millisecond, None), true)),
                        true,
                    ),
                    6,
                ),
            ],
            HashMap::from([("requested".to_string(), "yes".to_string())]),
        )
    };
    let by_name = requested(["s", "x", "y", "b", "l"]);
    let renamed = requested(["S", "X", "Y", "B", "L"]);
    for (schema, matching) in [
        (&by_name, FieldMatching::Name),
        (&renamed, FieldMatching::FieldId),
    ] {
        let mapping = parquet_to_arrow_requested(&parquet, schema, matching).unwrap();
        assert_eq!(mapping.schema().as_ref(), schema);
        assert_eq!(mapping.leaves(), [1, 2, 3, 4]);
        let ParquetFieldKind::Struct { children } = mapping.fields()[0].kind() else {
            panic!()
        };
        // The requested order: y (leaf 3) before x (leaf 2).
        assert_eq!(children[0].kind(), &ParquetFieldKind::Primitive { leaf: 3 });
        assert_eq!(children[1].kind(), &ParquetFieldKind::Primitive { leaf: 2 });
        assert_eq!(
            mapping.field_for_leaf(4).unwrap().data_type(),
            &Timestamp(TimeUnit::Millisecond, None)
        );
        assert_eq!(mapping.root_for_leaf(4), Some(2));
        assert_eq!(mapping.root_for_leaf(0), None);
    }

    // By position: the first fields, nullable where Parquet is not.
    let positional = Schema::new(vec![
        Field::new("first", Time32(TimeUnit::Millisecond), true),
        Field::new("second", Dictionary(Box::new(UInt16), Box::new(Utf8)), true),
    ]);
    let mapping =
        parquet_to_arrow_requested(&parquet, &positional, FieldMatching::Position).unwrap();
    assert_eq!(mapping.schema().as_ref(), &positional);
    assert!(!mapping.fields()[0].nullable());
    assert_eq!(mapping.leaves(), [0, 1]);

    // A map, its key and value by place.
    let map = Schema::new(vec![Field::new(
        "m",
        Map(
            field(
                "entries",
                Struct(Fields::from(vec![
                    Field::new("k", Utf8View, false),
                    Field::new("v", Timestamp(TimeUnit::Second, None), true),
                ])),
                false,
            ),
            true,
        ),
        true,
    )]);
    let mapping = parquet_to_arrow_requested(&parquet, &map, FieldMatching::Name).unwrap();
    assert_eq!(mapping.leaves(), [5, 6]);
}

#[test]
fn requested_schema_errors_name_the_column() {
    use DataType::*;
    let parquet = descriptor(REQUESTED_PARQUET);
    let request = |fields: Vec<Field>, matching| {
        parquet_to_arrow_requested(&parquet, &Schema::new(fields), matching)
            .unwrap_err()
            .to_string()
    };
    let error = request(vec![Field::new("a", Utf8, false)], FieldMatching::Name);
    assert!(
        error.contains("column 'a'") && error.contains("INT32"),
        "{error}"
    );
    let error = request(
        vec![Field::new(
            "s",
            Struct(Fields::from(vec![Field::new("x", Decimal128(10, 2), true)])),
            true,
        )],
        FieldMatching::Name,
    );
    assert!(error.contains("column 's.x'"), "{error}");
    let error = request(vec![Field::new("b", Binary, false)], FieldMatching::Name);
    assert!(
        error.contains("not nullable") && error.contains("'b'"),
        "{error}"
    );
    let error = request(vec![Field::new("zz", Int32, true)], FieldMatching::Name);
    assert!(error.contains("'zz' matches no field"), "{error}");
    let error = request(vec![Field::new("a", Int32, true)], FieldMatching::FieldId);
    assert!(error.contains("no PARQUET:field_id"), "{error}");
    let error = request(
        vec![with_id(Field::new("a", Int32, true), 99)],
        FieldMatching::FieldId,
    );
    assert!(error.contains("matches no field"), "{error}");
    let error = request(
        vec![
            with_id(Field::new("a", Int32, true), 1),
            with_id(Field::new("again", Int64, true), 1),
        ],
        FieldMatching::FieldId,
    );
    assert!(error.contains("matched already"), "{error}");
    let error = request(
        vec![Field::new("l", Struct(Fields::empty()), true)],
        FieldMatching::Name,
    );
    assert!(error.contains("list 'l'"), "{error}");
    let one = descriptor("message m { required int32 a; }");
    let error = parquet_to_arrow_requested(
        &one,
        &Schema::new(vec![
            Field::new("f0", Int32, true),
            Field::new("f1", Int32, true),
        ]),
        FieldMatching::Position,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("'f1' matches no field"), "{error}");
}

#[test]
fn requested_types_follow_the_accepted_table() {
    use DataType::*;
    let dictionary = |value| Dictionary(Box::new(Int16), Box::new(value));
    let cases: Vec<(&str, Vec<DataType>, Vec<DataType>)> = vec![
        (
            "required int32 f;",
            vec![
                Int32,
                Timestamp(TimeUnit::Second, None),
                Time32(TimeUnit::Millisecond),
                dictionary(Int32),
            ],
            vec![
                Int64,
                Time32(TimeUnit::Microsecond),
                Date32,
                Utf8,
                dictionary(Int64),
            ],
        ),
        (
            "required int64 f;",
            vec![
                Duration(TimeUnit::Nanosecond),
                Date64,
                Time64(TimeUnit::Nanosecond),
                Timestamp(TimeUnit::Microsecond, Some("+02:00".into())),
                dictionary(Duration(TimeUnit::Second)),
                dictionary(Date64),
            ],
            vec![
                Int32,
                Time64(TimeUnit::Second),
                UInt64,
                dictionary(Time64(TimeUnit::Second)),
            ],
        ),
        (
            "required int64 f (TIMESTAMP(MILLIS,true));",
            vec![
                Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
                Timestamp(TimeUnit::Millisecond, Some("Asia/Seoul".into())),
                dictionary(Timestamp(TimeUnit::Millisecond, Some("Asia/Seoul".into()))),
            ],
            vec![
                Timestamp(TimeUnit::Millisecond, None),
                Timestamp(TimeUnit::Millisecond, Some("".into())),
                dictionary(Timestamp(TimeUnit::Millisecond, Some("".into()))),
                Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                Int64,
            ],
        ),
        (
            "required int64 f (TIMESTAMP(MICROS,false));",
            vec![
                Timestamp(TimeUnit::Microsecond, None),
                Timestamp(TimeUnit::Microsecond, Some("".into())),
                dictionary(Timestamp(TimeUnit::Microsecond, None)),
            ],
            vec![
                Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
                dictionary(Timestamp(TimeUnit::Microsecond, Some("UTC".into()))),
                Timestamp(TimeUnit::Millisecond, None),
                Int64,
            ],
        ),
        (
            "required int96 f;",
            vec![
                Timestamp(TimeUnit::Second, None),
                Timestamp(TimeUnit::Millisecond, Some("".into())),
                Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                Timestamp(TimeUnit::Nanosecond, Some("America/New_York".into())),
            ],
            vec![Int64, FixedSizeBinary(12)],
        ),
        (
            "required binary f;",
            vec![
                LargeBinary,
                BinaryView,
                Utf8,
                LargeUtf8,
                Utf8View,
                dictionary(Utf8),
            ],
            vec![FixedSizeBinary(3), dictionary(Int8)],
        ),
        (
            "required binary f (STRING);",
            vec![LargeUtf8, Utf8View, dictionary(LargeUtf8)],
            vec![Binary, BinaryView],
        ),
        (
            "required int32 f (DATE);",
            vec![Date64, dictionary(Date32)],
            vec![Int32, Timestamp(TimeUnit::Second, None)],
        ),
        (
            "required fixed_len_byte_array(9) f (DECIMAL(20,3));",
            vec![Decimal256(20, 3), dictionary(Decimal128(20, 3))],
            vec![
                Decimal64(20, 3),
                Decimal128(20, 2),
                Decimal128(21, 3),
                FixedSizeBinary(9),
            ],
        ),
        (
            "required int32 f (DECIMAL(9,3));",
            vec![Decimal32(9, 3), Decimal64(9, 3), Decimal256(9, 3)],
            vec![Int32, Decimal32(8, 3)],
        ),
        (
            "required fixed_len_byte_array(12) f (INTERVAL);",
            vec![
                Interval(IntervalUnit::YearMonth),
                Interval(IntervalUnit::DayTime),
                dictionary(Interval(IntervalUnit::DayTime)),
                dictionary(Interval(IntervalUnit::MonthDayNano)),
            ],
            vec![FixedSizeBinary(12), dictionary(FixedSizeBinary(12))],
        ),
        (
            "required fixed_len_byte_array(16) f;",
            vec![dictionary(FixedSizeBinary(16))],
            vec![
                FixedSizeBinary(8),
                dictionary(FixedSizeBinary(8)),
                dictionary(Binary),
            ],
        ),
        (
            "required boolean f;",
            vec![Boolean, dictionary(Boolean)],
            vec![Int8, dictionary(Int8)],
        ),
        (
            "required int32 f (UNKNOWN);",
            vec![Null, dictionary(Null)],
            vec![Int32, dictionary(Int32)],
        ),
        (
            "required fixed_len_byte_array(2) f (FLOAT16);",
            vec![Float16, dictionary(Float16)],
            vec![FixedSizeBinary(2), Float32],
        ),
    ];
    for (leaf, accepted, rejected) in cases {
        let parquet = descriptor(&format!("message m {{ {leaf} }}"));
        for (target, ok) in accepted
            .into_iter()
            .map(|t| (t, true))
            .chain(rejected.into_iter().map(|t| (t, false)))
        {
            let requested = Schema::new(vec![Field::new("f", target.clone(), false)]);
            let result = parquet_to_arrow_requested(&parquet, &requested, FieldMatching::Name);
            assert_eq!(result.is_ok(), ok, "{leaf} as {target}: {result:?}");
        }
    }
}

const NESTED: &str = "message m {
    required int32 a = 1;
    optional group s = 2 {
        optional int64 x = 3;
        optional group t { required binary y (STRING) = 4; required double z; }
    }
    optional group l (LIST) { repeated group list { optional group element = 5 {
        optional int32 p; optional int32 q;
    } } }
    optional group m (MAP) {
        repeated group key_value { required binary key (STRING); optional int32 value = 6; }
    }
    optional int32 `dotted.name`;
}";

#[test]
fn lookups_find_leaves() {
    // `parse_message_type` has no quoting: build the dotted name natively.
    let message = NESTED.replace("`dotted.name`", "dotted_name");
    let parquet = descriptor(&message);
    let mut root = parquet.root().clone();
    let fields: Vec<SchemaType> = root
        .fields()
        .iter()
        .map(|f| match f.name() {
            "dotted_name" => PrimitiveType::builder("dotted.name", PhysicalType::INT32)
                .build()
                .unwrap()
                .into(),
            _ => f.clone(),
        })
        .collect();
    root = GroupType::builder("m").with_fields(fields).build().unwrap();
    let parquet = SchemaDescriptor::try_new(root).unwrap();
    let mapping = convert(&parquet);

    assert_eq!(mapping.num_parquet_leaves(), 9);
    assert_eq!(mapping.leaf_for_name("a"), Some(0));
    assert_eq!(mapping.leaf_for_name("s"), None);
    assert_eq!(mapping.leaf_for_name("dotted.name"), Some(8));
    assert_eq!(mapping.leaf_for_path(&["dotted.name"]), Some(8));
    assert_eq!(mapping.leaf_for_path(&["dotted", "name"]), None);
    assert_eq!(mapping.leaf_for_path(&["s", "t", "z"]), Some(3));
    assert_eq!(
        mapping.leaf_for_path(&["l", "list", "element", "q"]),
        Some(5)
    );
    assert_eq!(mapping.leaf_for_path(&["s", "t"]), None);
    assert_eq!(mapping.leaves_for_path(&["s"]), [1, 2, 3]);
    assert_eq!(mapping.leaves_for_path(&["s", "t"]), [2, 3]);
    assert_eq!(mapping.leaves_for_path(&["l"]), [4, 5]);
    assert_eq!(mapping.leaves_for_path(&["a"]), [0]);
    assert!(mapping.leaves_for_path(&["nope"]).is_empty());
    assert_eq!(mapping.leaves_for_path(&[]).len(), 9);
    assert_eq!(mapping.leaf_for_field_id(4), Some(2));
    assert_eq!(mapping.leaf_for_field_id(2), None);
    assert_eq!(mapping.leaves_for_field_id(2), [1, 2, 3]);
    assert_eq!(mapping.leaves_for_field_id(5), [4, 5]);
    assert_eq!(mapping.leaves_for_field_id(6), [7]);
    assert!(mapping.leaves_for_field_id(99).is_empty());

    assert_eq!(mapping.field_for_leaf(2).unwrap().name(), "y");
    assert_eq!(mapping.field_for_leaf(5).unwrap().name(), "q");
    assert_eq!(
        mapping.field_for_leaf(6).unwrap().data_type(),
        &DataType::Utf8
    );
    assert!(!mapping.field_for_leaf(6).unwrap().is_nullable());
    assert_eq!(mapping.root_for_leaf(5), Some(2));
    assert_eq!(mapping.root_for_leaf(8), Some(4));
    assert!(mapping.field_for_leaf(9).is_none());
}

#[test]
fn projections_keep_parents() {
    let parquet = descriptor(&NESTED.replace("`dotted.name`", "dotted_name"));
    let mapping = convert(&parquet);
    let pq = par1_tests::reference::schema_descriptor_to_parquet(&parquet).unwrap();
    for leaves in [
        vec![],
        vec![0],
        vec![2, 0],
        vec![3],
        vec![2, 3],
        vec![5],
        vec![4, 5, 5],
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
        vec![7, 8],
        vec![6],
    ] {
        let projected = mapping.project_leaves(&leaves).unwrap();
        // arrow-rs drops a map unless both key and value are selected; this
        // projection keeps a map whole.
        let mut expanded = leaves.clone();
        if leaves.contains(&6) || leaves.contains(&7) {
            expanded.extend([6, 7]);
        }
        let mask = ProjectionMask::leaves(&pq, expanded.iter().copied());
        let theirs = parquet::arrow::parquet_to_arrow_schema_by_columns(&pq, mask, None).unwrap();
        assert_eq!(
            projected.schema().as_ref(),
            &expected_schema(&theirs, false, &parquet, projected.fields()),
            "{leaves:?}"
        );
        let mut sorted = expanded.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(projected.leaves(), sorted);
        for leaf in 0..9 {
            assert_eq!(
                projected.field_for_leaf(leaf).is_some(),
                sorted.contains(&leaf)
            );
        }
    }
    // A map is kept whole.
    let projected = mapping.project_leaves(&[7]).unwrap();
    assert_eq!(projected.leaves(), [6, 7]);
    assert!(mapping.project_leaves(&[9]).is_err());

    let roots = mapping.project_roots(&[3, 1, 1]).unwrap();
    assert_eq!(roots.leaves(), [1, 2, 3, 6, 7]);
    assert_eq!(roots.schema().field(0).name(), "s");
    assert_eq!(roots.root_for_leaf(7), Some(1));
    assert!(mapping.project_roots(&[5]).is_err());
    // Projecting a projection: a leaf not in it is an error.
    assert!(roots.project_leaves(&[0]).is_err());
    assert_eq!(roots.project_leaves(&[3]).unwrap().leaves(), [3]);
}

#[test]
fn projections_of_maps_keep_the_key_and_prune_the_value() {
    // Leaves: 0 a, 1 m.key.k1, 2 m.key.k2, 3 m.value.v1, 4 m.value.v2.w,
    // 5 m.value.v3, 6 n.key, 7 n.value.e (a list)
    let parquet = descriptor(
        "message m {
            required int32 a;
            optional group m (MAP) { repeated group key_value {
                required group key { required int32 k1; optional binary k2 (STRING); }
                optional group value {
                    optional int64 v1;
                    optional group v2 { optional double w; }
                    required boolean v3;
                }
            } }
            optional group n (MAP) { repeated group key_value {
                required binary key (STRING);
                optional group value (LIST) { repeated group list { optional int32 e; } }
            } }
        }",
    );
    let mapping = convert(&parquet);
    let pq = par1_tests::reference::schema_descriptor_to_parquet(&parquet).unwrap();
    for (leaves, read) in [
        (vec![3], vec![1, 2, 3]),
        (vec![4, 1], vec![1, 2, 4]),
        (vec![2], vec![1, 2, 3, 4, 5]),
        (vec![5, 3], vec![1, 2, 3, 5]),
        (vec![7, 0], vec![0, 6, 7]),
        (vec![6], vec![6, 7]),
    ] {
        let projected = mapping.project_leaves(&leaves).unwrap();
        assert_eq!(projected.leaves(), read, "{leaves:?}");
        // arrow-rs prunes the value the same way when the key is selected
        let mask = ProjectionMask::leaves(&pq, read.iter().copied());
        let theirs = parquet::arrow::parquet_to_arrow_schema_by_columns(&pq, mask, None).unwrap();
        assert_eq!(
            projected.schema().as_ref(),
            &expected_schema(&theirs, false, &parquet, projected.fields()),
            "{leaves:?}"
        );
        for leaf in 0..8 {
            assert_eq!(
                projected.field_for_leaf(leaf).is_some(),
                read.contains(&leaf),
                "{leaves:?}"
            );
        }
    }
    // The pruned entries type is that of the map field
    let projected = mapping.project_leaves(&[4]).unwrap();
    let DataType::Map(entries, _) = projected.schema().field(0).data_type() else {
        panic!("not a map")
    };
    let DataType::Struct(kv) = entries.data_type() else {
        panic!("not a struct")
    };
    assert_eq!(kv[1].data_type().to_string().matches("Struct").count(), 2);
}

#[cfg(feature = "ipc")]
fn nested_structs(depth: usize, repetition: Repetition) -> SchemaDescriptor {
    let mut node: SchemaType = PrimitiveType::builder("leaf", PhysicalType::INT32)
        .build()
        .unwrap()
        .into();
    for i in 0..depth {
        node = GroupType::builder(&format!("g{i}"))
            .with_repetition(repetition)
            .with_fields(vec![node])
            .build()
            .unwrap()
            .into();
    }
    SchemaDescriptor::try_new(
        GroupType::builder("m")
            .with_fields(vec![node])
            .build()
            .unwrap(),
    )
    .unwrap()
}

#[cfg(feature = "ipc")]
#[test]
fn deep_schemas_are_errors_not_overflows() {
    // On a thread of the default test stack (2 MiB).
    std::thread::spawn(|| {
        // Repeated groups are lists of structs: twice as deep in Arrow.
        for repetition in [Repetition::OPTIONAL, Repetition::REPEATED] {
            let ok = nested_structs(MAX_NESTING_DEPTH, repetition);
            let mapping = convert(&ok);
            assert_eq!(mapping.leaves(), [0]);
            let requested = Schema::new(vec![mapping.schema().field(0).clone()]);
            parquet_to_arrow_requested(&ok, &requested, FieldMatching::Name).unwrap();
            // The embedded schema of the deepest Parquet schema decodes,
            // and applies.
            let kv = embedded(&requested);
            let decoded = decode_arrow_schema(kv[0].value().unwrap()).unwrap();
            assert_eq!(decoded.fields(), requested.fields());
            let hinted = parquet_to_arrow(&ok, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
            assert_eq!(hinted.schema().fields(), requested.fields());
            mapping.project_leaves(&[0]).unwrap();
        }
        // An Arrow schema nested deeper than the deepest Parquet schema can
        // be is not decoded.
        let mut deep = Field::new("leaf", DataType::Int32, true);
        for _ in 0..2 * MAX_NESTING_DEPTH + 8 {
            deep = Field::new("s", DataType::Struct(Fields::from(vec![deep])), true);
        }
        let kv = embedded(&Schema::new(vec![deep]));
        let error = decode_arrow_schema(kv[0].value().unwrap()).unwrap_err();
        assert!(error.to_string().contains("not an IPC message"), "{error}");
        for depth in [MAX_NESTING_DEPTH + 1, 1000] {
            let error = parquet_to_arrow(
                &nested_structs(depth, Repetition::OPTIONAL),
                None,
                &ArrowSchemaOptions::default(),
            )
            .unwrap_err();
            assert!(error.to_string().contains("nested deeper"), "{error}");
        }
    })
    .join()
    .unwrap();
}

/// A random Parquet node of valid shape or not, built by the schema
/// builders (which reject some).
fn random_node(rng: &mut Rng, depth: usize, name: &str) -> Option<SchemaType> {
    use PhysicalType::*;
    let repetition = *rng.pick(&[
        Repetition::REQUIRED,
        Repetition::OPTIONAL,
        Repetition::REPEATED,
    ]);
    let id = rng.one_in(12).then(|| rng.below(5) as i32);
    if depth == 0 || rng.one_in(3) {
        let (physical, logical, converted, length): (
            _,
            Option<LogicalType>,
            Option<ConvertedType>,
            Option<i32>,
        ) = rng
            .pick(&[
                (INT32, None, None, None),
                (
                    INT64,
                    Some(LogicalType::timestamp(
                        true,
                        par1_format::types::TimeUnit::MICROS,
                    )),
                    None,
                    None,
                ),
                (BYTE_ARRAY, Some(LogicalType::String), None, None),
                (BYTE_ARRAY, None, None, None),
                (INT96, None, None, None),
                (BOOLEAN, None, None, None),
                (FIXED_LEN_BYTE_ARRAY, None, None, Some(3)),
                (INT32, None, Some(ConvertedType::UINT_16), None),
                (INT32, Some(LogicalType::Unknown), None, None),
            ])
            .clone();
        return PrimitiveType::builder(name, physical)
            .with_repetition(repetition)
            .with_logical_type(logical)
            .with_converted_type(converted)
            .with_length(length)
            .with_id(id)
            .build()
            .ok()
            .map(SchemaType::from);
    }
    let names = [
        "list",
        "element",
        "array",
        "key_value",
        "key",
        "value",
        "map",
        "x",
    ];
    let tuple = format!("{name}_tuple");
    let child = |rng: &mut Rng| {
        let child_name = if rng.one_in(8) {
            tuple.as_str()
        } else {
            *rng.pick(&names)
        };
        random_node(rng, depth - 1, child_name)
    };
    let n = *rng.pick(&[0, 1, 1, 1, 2, 2, 3]);
    let fields: Vec<SchemaType> = (0..n).filter_map(|_| child(rng)).collect();
    let (logical, converted) = rng
        .pick(&[
            (None, None),
            (None, None),
            (Some(LogicalType::List), None),
            (None, Some(ConvertedType::LIST)),
            (Some(LogicalType::Map), None),
            (None, Some(ConvertedType::MAP_KEY_VALUE)),
        ])
        .clone();
    GroupType::builder(name)
        .with_repetition(repetition)
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_fields(fields)
        .with_id(id)
        .build()
        .ok()
        .map(SchemaType::from)
}

/// Whether `node` has a shape this conversion reads differently from
/// arrow-rs on purpose: rule 3 of lists (the element is the repeated group,
/// named after it), a repeated map value, or a field id on the repeated
/// field of a list or map (kept on a 2-level list element or the map
/// entries).
fn differs_on_purpose(node: &SchemaType) -> bool {
    let SchemaType::Group(group) = node else {
        return false;
    };
    let annotated = |g: &GroupType, logical: LogicalType, converted: &[ConvertedType]| {
        g.logical_type() == Some(&logical)
            || g.converted_type().is_some_and(|c| converted.contains(&c))
    };
    let is_list = |g: &GroupType| annotated(g, LogicalType::List, &[ConvertedType::LIST]);
    let is_map = |g: &GroupType| {
        annotated(
            g,
            LogicalType::Map,
            &[ConvertedType::MAP, ConvertedType::MAP_KEY_VALUE],
        )
    };
    if (is_list(group) || is_map(group))
        && let [SchemaType::Group(r)] = group.fields()
        && let [child] = r.fields()
        && child.repetition() == Some(Repetition::REPEATED)
    {
        return true;
    }
    if (is_list(group) || is_map(group))
        && let [repeated] = group.fields()
        && repeated.field_id().is_some()
    {
        return true;
    }
    if is_map(group)
        && !is_list(group)
        && let [SchemaType::Group(kv)] = group.fields()
        && let [_, value] = kv.fields()
        && value.repetition() == Some(Repetition::REPEATED)
    {
        return true;
    }
    group.fields().iter().any(differs_on_purpose)
}

#[test]
fn random_parquet_schemas_match_arrow_rs_or_differ_on_purpose() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut agreed, mut both_failed, mut on_purpose) = (0, 0, 0);
    for i in 0..3000 {
        let fields: Vec<SchemaType> = (0..1 + rng.below(3))
            .filter_map(|j| random_node(&mut rng, 4, &format!("c{j}")))
            .collect();
        let Ok(root) = GroupType::builder("m").with_fields(fields).build() else {
            continue;
        };
        let Ok(schema) = SchemaDescriptor::try_new(root) else {
            continue;
        };
        let ours = parquet_to_arrow(&schema, None, &ArrowSchemaOptions::default());
        if schema.root().fields().iter().any(differs_on_purpose) {
            on_purpose += 1;
            continue;
        }
        match (ours, theirs(&schema, None)) {
            (Ok(ours), Ok((theirs, levels))) => {
                assert_eq!(
                    ours.schema().as_ref(),
                    &expected_schema(&theirs, false, &schema, ours.fields()),
                    "#{i} {schema:?}"
                );
                assert_eq!(our_levels(&ours), levels, "#{i} {schema:?}");
                agreed += 1;
            }
            (Err(_), Err(_)) => both_failed += 1,
            (ours, theirs) => panic!("#{i}: ours {ours:?}, arrow-rs {theirs:?} for {schema:?}"),
        }
    }
    eprintln!("{agreed} agreed, {both_failed} failed, {on_purpose} differ");
    assert!(
        agreed > 300,
        "{agreed} agreed, {both_failed} failed, {on_purpose} differ"
    );
    assert!(
        both_failed > 300,
        "{agreed} agreed, {both_failed} failed, {on_purpose} differ"
    );
}

#[cfg(feature = "ipc")]
#[test]
fn any_embedded_schema_keeps_the_structure() {
    // The embedded schema of another Arrow schema: never a failure, never a
    // change of structure or levels.
    let leaves = valid_leaf_types();
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut parquet_schemas = Vec::new();
    let mut hints = Vec::new();
    for _ in 0..400 {
        let arrow = random_schema(&mut rng, &leaves);
        if let Ok(parquet) = arrow_to_parquet_schema(&arrow, rng.one_in(2), None) {
            parquet_schemas.push(parquet);
            hints.push(embedded(&arrow));
        }
    }
    for (i, parquet) in parquet_schemas.iter().enumerate() {
        let plain = convert(parquet);
        for kv in hints.iter().skip(i % 7).step_by(37) {
            let hinted =
                parquet_to_arrow(parquet, Some(kv), &ArrowSchemaOptions::default()).unwrap();
            assert_eq!(our_levels(&hinted), our_levels(&plain));
            assert_eq!(
                hinted.schema().fields().len(),
                plain.schema().fields().len()
            );
        }
    }
}

#[cfg(feature = "ipc")]
#[test]
fn corrupt_embedded_schemas_are_ignored() {
    // Every prefix and random bit flips of the IPC bytes of a nested
    // schema: the conversion never fails or panics, and keeps the
    // structure.
    use DataType::*;
    let arrow = Schema::new(vec![
        Field::new("a", Dictionary(Box::new(Int8), Box::new(Utf8)), true),
        Field::new(
            "s",
            Struct(Fields::from(vec![
                Field::new(
                    "x",
                    Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
                    true,
                ),
                Field::new("l", LargeList(field("item", Decimal64(10, 2), true)), true),
            ])),
            true,
        ),
        Field::new(
            "m",
            Map(
                field(
                    "entries",
                    Struct(Fields::from(vec![
                        Field::new("key", Utf8, false),
                        Field::new(
                            "value",
                            FixedSizeList(field("item", Float16, true), 3),
                            true,
                        ),
                    ])),
                    false,
                ),
                false,
            ),
            true,
        ),
    ]);
    let parquet = arrow_to_parquet_schema(&arrow, false, None).unwrap();
    let plain = our_levels(&convert(&parquet));
    let value = embedded(&arrow).pop().unwrap().into_parts().1.unwrap();
    let bytes = base64_decode(&value).unwrap();
    let check = |bytes: &[u8]| {
        let kv = vec![KeyValue::new(
            "ARROW:schema".to_string(),
            base64_encode(bytes),
        )];
        let mapping =
            parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
        assert_eq!(our_levels(&mapping), plain);
    };
    check(&bytes);
    for len in 0..bytes.len() {
        check(&bytes[..len]);
    }
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    for _ in 0..3000 {
        let mut flipped = bytes.clone();
        for _ in 0..1 + rng.below(3) {
            let i = rng.below(flipped.len());
            flipped[i] ^= 1 << rng.below(8);
        }
        check(&flipped);
    }
}

#[test]
fn out_of_scope_annotations_read_as_their_storage() {
    use par1_format::types::PhysicalType as P;
    let primitive = |name: &str, physical, logical| -> SchemaType {
        PrimitiveType::builder(name, physical)
            .with_logical_type(logical)
            .build()
            .unwrap()
            .into()
    };
    let group = |name: &str, logical, fields| -> SchemaType {
        GroupType::builder(name)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(logical)
            .with_fields(fields)
            .build()
            .unwrap()
            .into()
    };
    let root = GroupType::builder("m")
        .with_fields(vec![
            group(
                "variant",
                Some(LogicalType::variant(Some(1))),
                vec![
                    primitive("metadata", P::BYTE_ARRAY, None),
                    primitive("value", P::BYTE_ARRAY, None),
                ],
            ),
            group(
                "file",
                Some(LogicalType::File),
                vec![primitive("uri", P::BYTE_ARRAY, Some(LogicalType::String))],
            ),
        ])
        .build()
        .unwrap();
    let schema = SchemaDescriptor::try_new(root).unwrap();
    let mapping = convert(&schema);
    let binary = |name: &str| Field::new(name, DataType::Binary, true);
    assert_eq!(
        types(&mapping),
        [
            DataType::Struct(Fields::from(vec![binary("metadata"), binary("value")])),
            DataType::Struct(Fields::from(vec![Field::new("uri", DataType::Utf8, true)])),
        ]
    );
    assert!(assert_agrees(&schema, None, "out of scope annotations"));
}

#[test]
fn geospatial_annotations_read_as_geoarrow_wkb() {
    use par1_arrow::schema::{
        ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
    };
    use par1_format::types::{EdgeInterpolationAlgorithm, PhysicalType as P};

    let geo_leaf = |name: &str, logical: LogicalType, id: Option<i32>| -> SchemaType {
        let mut b = PrimitiveType::builder(name, P::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(logical);
        if let Some(id) = id {
            b = b.with_id(id);
        }
        b.build().unwrap().into()
    };

    let list_of = |name: &str, item: SchemaType| -> SchemaType {
        let repeated = GroupType::builder("list")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![item])
            .build()
            .unwrap();
        GroupType::builder(name)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::List)
            .with_converted_type(ConvertedType::LIST)
            .with_fields(vec![repeated.into()])
            .build()
            .unwrap()
            .into()
    };

    let map_of = |name: &str, key: SchemaType, val: SchemaType| -> SchemaType {
        let entries = GroupType::builder("key_value")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![key, val])
            .build()
            .unwrap();
        GroupType::builder(name)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::Map)
            .with_converted_type(ConvertedType::MAP)
            .with_fields(vec![entries.into()])
            .build()
            .unwrap()
            .into()
    };

    let projjson = r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4267}}"#;
    let map_key = PrimitiveType::builder("key", P::BYTE_ARRAY)
        .with_repetition(Repetition::REQUIRED)
        .with_logical_type(LogicalType::geometry(Some("srid:0".to_owned())))
        .build()
        .unwrap()
        .into();

    let root = GroupType::builder("m")
        .with_fields(vec![
            geo_leaf("geom_default", LogicalType::geometry(None), Some(1)),
            geo_leaf(
                "geom_empty_crs",
                LogicalType::geometry(Some(String::new())),
                None,
            ),
            geo_leaf(
                "geom_srid0_lower",
                LogicalType::geometry(Some("srid:0".to_owned())),
                None,
            ),
            geo_leaf(
                "geom_srid0_upper",
                LogicalType::geometry(Some("SRID:0".to_owned())),
                None,
            ),
            geo_leaf(
                "geom_epsg",
                LogicalType::geometry(Some("EPSG:3857".to_owned())),
                None,
            ),
            geo_leaf(
                "geom_srid",
                LogicalType::geometry(Some("srid:5070".to_owned())),
                None,
            ),
            geo_leaf(
                "geom_projjson_ref",
                LogicalType::geometry(Some("projjson:epsg_5070".to_owned())),
                None,
            ),
            geo_leaf(
                "geom_projjson_inline",
                LogicalType::geometry(Some(projjson.to_owned())),
                None,
            ),
            geo_leaf(
                "geom_bare_num",
                LogicalType::geometry(Some("5070".to_owned())),
                None,
            ),
            geo_leaf("geog_default", LogicalType::geography(None, None), None),
            geo_leaf(
                "geog_spherical",
                LogicalType::geography(None, Some(EdgeInterpolationAlgorithm::SPHERICAL)),
                None,
            ),
            geo_leaf(
                "geog_vincenty",
                LogicalType::geography(None, Some(EdgeInterpolationAlgorithm::VINCENTY)),
                None,
            ),
            geo_leaf(
                "geog_thomas",
                LogicalType::geography(None, Some(EdgeInterpolationAlgorithm::THOMAS)),
                None,
            ),
            geo_leaf(
                "geog_andoyer",
                LogicalType::geography(None, Some(EdgeInterpolationAlgorithm::ANDOYER)),
                None,
            ),
            geo_leaf(
                "geog_karney",
                LogicalType::geography(
                    Some("EPSG:4267".to_owned()),
                    Some(EdgeInterpolationAlgorithm::KARNEY),
                ),
                None,
            ),
            GroupType::builder("nested_struct")
                .with_repetition(Repetition::OPTIONAL)
                .with_fields(vec![geo_leaf(
                    "g",
                    LogicalType::geometry(Some("EPSG:3857".to_owned())),
                    Some(42),
                )])
                .build()
                .unwrap()
                .into(),
            list_of(
                "nested_list",
                geo_leaf("element", LogicalType::geometry(None), None),
            ),
            map_of(
                "nested_map",
                map_key,
                geo_leaf(
                    "value",
                    LogicalType::geography(Some("srid:0".to_owned()), None),
                    None,
                ),
            ),
            PrimitiveType::builder("plain_bin", P::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .build()
                .unwrap()
                .into(),
        ])
        .build()
        .unwrap();

    let schema = SchemaDescriptor::try_new(root).unwrap();
    let mapping = parquet_to_arrow(&schema, None, &ArrowSchemaOptions::default()).unwrap();

    let expected_meta = [
        (0, r#"{"crs":"OGC:CRS84"}"#),
        (1, r#"{"crs":"OGC:CRS84"}"#),
        (2, "{}"),
        (3, "{}"),
        (4, r#"{"crs":"EPSG:3857"}"#),
        (5, r#"{"crs":"srid:5070"}"#),
        (6, r#"{"crs":"projjson:epsg_5070"}"#),
        (
            7,
            r#"{"crs":{"type":"GeographicCRS","id":{"authority":"EPSG","code":4267}}}"#,
        ),
        (8, r#"{"crs":"5070"}"#),
        (9, r#"{"crs":"OGC:CRS84","edges":"spherical"}"#),
        (10, r#"{"crs":"OGC:CRS84","edges":"spherical"}"#),
        (11, r#"{"crs":"OGC:CRS84","edges":"vincenty"}"#),
        (12, r#"{"crs":"OGC:CRS84","edges":"thomas"}"#),
        (13, r#"{"crs":"OGC:CRS84","edges":"andoyer"}"#),
        (14, r#"{"crs":"EPSG:4267","edges":"karney"}"#),
        (15, r#"{"crs":"EPSG:3857"}"#),
        (16, r#"{"crs":"OGC:CRS84"}"#),
        (17, "{}"),
        (18, r#"{"edges":"spherical"}"#),
    ];

    for (leaf, expected_json) in expected_meta {
        let field = mapping.field_for_leaf(leaf).unwrap();
        assert_eq!(field.data_type(), &DataType::Binary, "leaf {leaf}");
        assert_eq!(
            field
                .metadata()
                .get(ARROW_EXTENSION_NAME_KEY)
                .map(String::as_str),
            Some(GEOARROW_WKB_EXTENSION_NAME),
            "leaf {leaf}"
        );
        assert_eq!(
            field
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_json),
            "leaf {leaf}"
        );
    }
    assert_eq!(
        mapping
            .field_for_leaf(0)
            .unwrap()
            .metadata()
            .get(PARQUET_FIELD_ID_META_KEY)
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        mapping
            .field_for_leaf(15)
            .unwrap()
            .metadata()
            .get(PARQUET_FIELD_ID_META_KEY)
            .map(String::as_str),
        Some("42")
    );
    // Plain unannotated binary has no geoarrow.wkb metadata.
    assert!(
        mapping
            .field_for_leaf(19)
            .unwrap()
            .metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .is_none()
    );

    // binary_as_string affects only plain_bin, leaving all geospatial leaves as Binary + geoarrow.wkb.
    let bin_as_str = parquet_to_arrow(
        &schema,
        None,
        &ArrowSchemaOptions {
            binary_as_string: true,
            ..ArrowSchemaOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        bin_as_str.field_for_leaf(0).unwrap().data_type(),
        &DataType::Binary
    );
    assert_eq!(
        bin_as_str.field_for_leaf(19).unwrap().data_type(),
        &DataType::Utf8
    );

    // force_view_types upgrades geospatial leaves to BinaryView while retaining geoarrow.wkb.
    let view_mapped = parquet_to_arrow(
        &schema,
        None,
        &ArrowSchemaOptions {
            force_view_types: true,
            ..ArrowSchemaOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        view_mapped.field_for_leaf(0).unwrap().data_type(),
        &DataType::BinaryView
    );
    assert_eq!(
        view_mapped
            .field_for_leaf(0)
            .unwrap()
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(r#"{"crs":"OGC:CRS84"}"#)
    );

    // Unknown algorithm code errors when synthesizing geoarrow.wkb.
    let bad_root = GroupType::builder("m")
        .with_fields(vec![geo_leaf(
            "bad",
            LogicalType::geography(None, Some(EdgeInterpolationAlgorithm::_Unknown(42))),
            None,
        )])
        .build()
        .unwrap();
    let bad_schema = SchemaDescriptor::try_new(bad_root).unwrap();
    assert!(parquet_to_arrow(&bad_schema, None, &ArrowSchemaOptions::default()).is_err());

    // Requested schemas accept binary/dict variants (with or without geoarrow.wkb) and reject Utf8*.
    let req_ok = Schema::new(vec![
        Field::new("geom_default", DataType::BinaryView, true),
        Field::new(
            "geog_karney",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::LargeBinary)),
            true,
        )
        .with_metadata(HashMap::from([
            (
                ARROW_EXTENSION_NAME_KEY.to_owned(),
                GEOARROW_WKB_EXTENSION_NAME.to_owned(),
            ),
            (
                ARROW_EXTENSION_METADATA_KEY.to_owned(),
                r#"{"crs":"EPSG:4267","edges":"karney"}"#.to_owned(),
            ),
        ])),
    ]);
    let req_mapped = parquet_to_arrow_requested(&schema, &req_ok, FieldMatching::Name).unwrap();
    assert_eq!(req_mapped.schema().as_ref(), &req_ok);

    for bad_dt in [
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
    ] {
        let req_bad = Schema::new(vec![Field::new("geom_default", bad_dt, true)]);
        assert!(parquet_to_arrow_requested(&schema, &req_bad, FieldMatching::Name).is_err());
    }

    // Requested schemas with conflicting geoarrow.wkb planar/edges/algorithm fail.
    for (col_name, conflicting_meta) in [
        ("geog_karney", r#"{"crs":"EPSG:4267"}"#),
        ("geog_karney", r#"{"crs":"EPSG:4267","edges":"spherical"}"#),
        ("geom_default", r#"{"crs":"OGC:CRS84","edges":"spherical"}"#),
    ] {
        let req_conflict = Schema::new(vec![
            Field::new(col_name, DataType::Binary, true).with_metadata(HashMap::from([
                (
                    ARROW_EXTENSION_NAME_KEY.to_owned(),
                    GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                ),
                (
                    ARROW_EXTENSION_METADATA_KEY.to_owned(),
                    conflicting_meta.to_owned(),
                ),
            ])),
        ]);
        assert!(
            parquet_to_arrow_requested(&schema, &req_conflict, FieldMatching::Name).is_err(),
            "expected conflict error for {col_name} with {conflicting_meta}"
        );
    }

    // Resolving "projjson:<key>" via FileMetaData.key_value_metadata (including across projections).
    let projjson_kv = [KeyValue::new("epsg_5070".to_owned(), projjson.to_owned())];
    let resolved_mapping =
        parquet_to_arrow(&schema, Some(&projjson_kv), &ArrowSchemaOptions::default()).unwrap();
    let expected_resolved = format!(r#"{{"crs":{projjson}}}"#);
    assert_eq!(
        resolved_mapping
            .field_for_leaf(6)
            .unwrap()
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(expected_resolved.as_str())
    );
    let proj_leaf6 = resolved_mapping.project_leaves(&[6]).unwrap();
    assert_eq!(
        proj_leaf6
            .field_for_leaf(6)
            .unwrap()
            .metadata()
            .get(ARROW_EXTENSION_METADATA_KEY)
            .map(String::as_str),
        Some(expected_resolved.as_str())
    );

    // Embedded ARROW:schema preserves storage variants and rich geoarrow.wkb metadata verbatim.
    #[cfg(feature = "ipc")]
    {
        let geo_meta = |meta: &str| {
            HashMap::from([
                (
                    ARROW_EXTENSION_NAME_KEY.to_owned(),
                    GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                ),
                (ARROW_EXTENSION_METADATA_KEY.to_owned(), meta.to_owned()),
            ])
        };
        let arrow_in = Schema::new(vec![
            Field::new("a", DataType::LargeBinary, true).with_metadata(geo_meta(
                r#"{"crs":"OGC:CRS84","crs_type":"authority_code"}"#,
            )),
            Field::new(
                "b",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::BinaryView)),
                true,
            )
            .with_dict_is_ordered(true)
            .with_metadata(geo_meta(r#"{"crs":"EPSG:3857","edges":"planar"}"#)),
            Field::new(
                "nested",
                DataType::Struct(Fields::from(vec![
                    Field::new("g", DataType::BinaryView, true)
                        .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"vincenty"}"#)),
                ])),
                true,
            ),
        ]);
        let pq_from_arrow = arrow_to_parquet_schema(&arrow_in, false, None).unwrap();
        let mut kvs = None;
        embed_arrow_schema(&arrow_in, &mut kvs);

        let with_embedded = parquet_to_arrow(
            &pq_from_arrow,
            kvs.as_deref(),
            &ArrowSchemaOptions::default(),
        )
        .unwrap();
        assert_eq!(with_embedded.schema().as_ref(), &arrow_in);

        let without_embedded = parquet_to_arrow(
            &pq_from_arrow,
            kvs.as_deref(),
            &ArrowSchemaOptions {
                use_embedded_arrow_schema: false,
                ..ArrowSchemaOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            without_embedded.schema().field(0).data_type(),
            &DataType::Binary
        );
        assert_eq!(
            without_embedded
                .schema()
                .field(0)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(r#"{"crs":"OGC:CRS84"}"#)
        );
        assert_eq!(
            without_embedded
                .field_for_leaf(2)
                .unwrap()
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(r#"{"crs":"OGC:CRS84","edges":"vincenty"}"#)
        );

        // Unknown algorithm code STILL fails even with a valid embedded ARROW:schema.
        let bad_hint = Schema::new(vec![
            Field::new("bad", DataType::Binary, true)
                .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#)),
        ]);
        let bad_kvs = embedded(&bad_hint);
        assert!(
            parquet_to_arrow(&bad_schema, Some(&bad_kvs), &ArrowSchemaOptions::default()).is_err()
        );

        // Conflicting embedded geoarrow.wkb is replaced with synthesized authoritative Parquet metadata.
        let conflict_pq = SchemaDescriptor::try_new(
            GroupType::builder("m")
                .with_fields(vec![geo_leaf(
                    "g",
                    LogicalType::geography(
                        Some("EPSG:4267".to_owned()),
                        Some(EdgeInterpolationAlgorithm::KARNEY),
                    ),
                    None,
                )])
                .build()
                .unwrap(),
        )
        .unwrap();
        let conflict_hint = Schema::new(vec![
            Field::new("g", DataType::BinaryView, true)
                .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
        ]);
        let conflict_kvs = embedded(&conflict_hint);
        let reconciled = parquet_to_arrow(
            &conflict_pq,
            Some(&conflict_kvs),
            &ArrowSchemaOptions::default(),
        )
        .unwrap();
        assert_eq!(
            reconciled.schema().field(0).data_type(),
            &DataType::BinaryView
        );
        assert_eq!(
            reconciled
                .schema()
                .field(0)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(r#"{"crs":"EPSG:4267","edges":"karney"}"#)
        );
    }
}

#[cfg(feature = "ipc")]
/// The lossy part of the first leaf of `mapping`, in pre-order.
fn first_lossy(mapping: &ArrowSchemaMapping) -> Option<LossyTarget> {
    fn first(node: &ParquetField) -> &ParquetField {
        match node.kind() {
            ParquetFieldKind::Primitive { .. } => node,
            ParquetFieldKind::Struct { children } => first(&children[0]),
            ParquetFieldKind::List { element } => first(element),
            ParquetFieldKind::Map { key, .. } => first(key),
        }
    }
    first(&mapping.fields()[0]).lossy()
}

#[cfg(feature = "ipc")]
#[test]
fn lossy_targets_are_marked_per_leaf() {
    use DataType::*;
    use LossyTarget::*;
    let dictionary = |value| Dictionary(Box::new(Int8), Box::new(value));
    let cases: Vec<(&str, DataType, Option<LossyTarget>)> = vec![
        (
            "required fixed_len_byte_array(12) f (INTERVAL);",
            Interval(IntervalUnit::YearMonth),
            Some(IntervalDaysAndMillis),
        ),
        (
            "required fixed_len_byte_array(12) f (INTERVAL);",
            Interval(IntervalUnit::DayTime),
            Some(IntervalMonths),
        ),
        (
            "required fixed_len_byte_array(12) f (INTERVAL);",
            dictionary(Interval(IntervalUnit::DayTime)),
            Some(IntervalMonths),
        ),
        (
            "required fixed_len_byte_array(12) f (INTERVAL);",
            Interval(IntervalUnit::MonthDayNano),
            None,
        ),
        (
            "required int96 f;",
            Timestamp(TimeUnit::Second, None),
            Some(Int96BelowUnit),
        ),
        (
            "required int96 f;",
            dictionary(Timestamp(TimeUnit::Microsecond, Some("UTC".into()))),
            Some(Int96BelowUnit),
        ),
        (
            "required int96 f;",
            Timestamp(TimeUnit::Nanosecond, None),
            None,
        ),
        (
            "required int64 f (TIMESTAMP(MILLIS,true));",
            Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            None,
        ),
        ("required int64 f;", Timestamp(TimeUnit::Second, None), None),
    ];
    for (leaf, target, expected) in cases {
        let parquet = descriptor(&format!("message m {{ {leaf} }}"));
        let requested = Schema::new(vec![Field::new("f", target.clone(), false)]);
        let mapping =
            parquet_to_arrow_requested(&parquet, &requested, FieldMatching::Name).unwrap();
        assert_eq!(first_lossy(&mapping), expected, "{leaf} as {target}");
        // The embedded schema marks the same.
        let kv = embedded(&requested);
        let mapping =
            parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
        assert_eq!(mapping.schema().field(0).data_type(), &target, "{leaf}");
        assert_eq!(first_lossy(&mapping), expected, "{leaf} hinted {target}");
    }

    // In a list, through the `int96` option, after a projection; not on
    // the groups above.
    let parquet = descriptor(
        "message m {
            optional group l (LIST) { repeated group list { optional int96 element; } }
            optional int96 t;
        }",
    );
    assert_eq!(first_lossy(&convert(&parquet)), None);
    let options = ArrowSchemaOptions {
        int96: Some(Int96Timestamp {
            unit: TimeUnit::Millisecond,
            timezone: None,
        }),
        ..Default::default()
    };
    let mapping = parquet_to_arrow(&parquet, None, &options).unwrap();
    assert_eq!(mapping.fields()[0].lossy(), None);
    assert_eq!(first_lossy(&mapping), Some(Int96BelowUnit));
    let projected = mapping.project_leaves(&[1]).unwrap();
    assert_eq!(first_lossy(&projected), Some(Int96BelowUnit));
    let options = ArrowSchemaOptions {
        int96: Some(Int96Timestamp {
            unit: TimeUnit::Nanosecond,
            timezone: None,
        }),
        ..Default::default()
    };
    let mapping = parquet_to_arrow(&parquet, None, &options).unwrap();
    assert_eq!(first_lossy(&mapping), None);
}

#[test]
fn requested_structs_must_select_a_leaf() {
    use DataType::*;
    let parquet = descriptor(
        "message m {
            optional group s { optional int32 x; }
            optional group l (LIST) { repeated group list { optional group element { optional int32 y; } } }
            optional group m (MAP) { repeated group key_value {
                required group key { required int32 a; }
                optional group value { optional int32 b; }
            } }
        }",
    );
    let empty = || Struct(Fields::empty());
    let entries = |key: DataType, value: DataType| {
        Map(
            field(
                "key_value",
                Struct(Fields::from(vec![
                    Field::new("key", key, false),
                    Field::new("value", value, true),
                ])),
                false,
            ),
            false,
        )
    };
    let a = || Struct(Fields::from(vec![Field::new("a", Int32, false)]));
    let b = || Struct(Fields::from(vec![Field::new("b", Int32, true)]));
    for (requested, name, group) in [
        (Field::new("s", empty(), true), "s", "s"),
        (
            Field::new("l", List(field("element", empty(), true)), true),
            "element",
            "l",
        ),
        (Field::new("m", entries(a(), empty()), true), "value", "m"),
        (Field::new("m", entries(empty(), b()), true), "key", "m"),
    ] {
        for matching in [FieldMatching::Name, FieldMatching::Position] {
            if matching == FieldMatching::Position && requested.name() != "s" {
                continue;
            }
            let error = parquet_to_arrow_requested(
                &parquet,
                &Schema::new(vec![requested.clone()]),
                matching,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains(&format!("struct field '{name}' selects no column"))
                    && error.contains(&format!("group '{group}'")),
                "{error}"
            );
        }
    }
    // With a leaf they are read.
    let full = Schema::new(vec![
        Field::new(
            "l",
            List(field(
                "element",
                Struct(Fields::from(vec![Field::new("y", Int32, true)])),
                true,
            )),
            true,
        ),
        Field::new("m", entries(a(), b()), true),
    ]);
    let mapping = parquet_to_arrow_requested(&parquet, &full, FieldMatching::Name).unwrap();
    assert_eq!(mapping.leaves(), [1, 2, 3]);
    // An empty requested schema reads no column.
    let mapping =
        parquet_to_arrow_requested(&parquet, &Schema::empty(), FieldMatching::Name).unwrap();
    assert!(mapping.fields().is_empty() && mapping.leaves().is_empty());
}

#[test]
fn matching_by_name_and_id_is_one_lookup_per_level() {
    // Wide levels: each requested field is found without scanning the
    // others, and duplicates are still found.
    let n = 3000;
    let fields: Vec<SchemaType> = (0..n)
        .map(|i| {
            PrimitiveType::builder(&format!("c{i}"), PhysicalType::INT32)
                .with_repetition(Repetition::OPTIONAL)
                .with_id(Some(i))
                .build()
                .unwrap()
                .into()
        })
        .collect();
    let schema =
        SchemaDescriptor::try_new(GroupType::builder("m").with_fields(fields).build().unwrap())
            .unwrap();
    let requested = Schema::new(
        (0..n)
            .rev()
            .map(|i| with_id(Field::new(format!("c{i}"), DataType::Int32, true), i))
            .collect::<Vec<_>>(),
    );
    for matching in [FieldMatching::Name, FieldMatching::FieldId] {
        let mapping = parquet_to_arrow_requested(&schema, &requested, matching).unwrap();
        assert_eq!(mapping.fields().len(), n as usize);
        assert_eq!(
            mapping.fields()[0].kind(),
            &ParquetFieldKind::Primitive {
                leaf: n as usize - 1
            }
        );
    }

    let duplicated = descriptor(
        "message m { optional int32 a = 1; optional int64 a = 2; optional int32 b = 2; optional int32 c = 3; }",
    );
    let request = |field: Field, matching| {
        parquet_to_arrow_requested(&duplicated, &Schema::new(vec![field]), matching)
    };
    let error = request(Field::new("a", DataType::Int64, true), FieldMatching::Name).unwrap_err();
    assert!(error.to_string().contains("matches several"), "{error}");
    let error = request(
        with_id(Field::new("x", DataType::Int64, true), 2),
        FieldMatching::FieldId,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("(field id 2) matches several"),
        "{error}"
    );
    let mapping = request(
        with_id(Field::new("x", DataType::Int32, true), 3),
        FieldMatching::FieldId,
    )
    .unwrap();
    assert_eq!(mapping.leaves(), [3]);
}

/// Every node in pre-order: its kind, name, repetition and definition
/// levels, and whether it is nullable.
fn nodes(mapping: &ArrowSchemaMapping) -> Vec<(&'static str, String, i16, i16, bool)> {
    fn walk(node: &ParquetField, out: &mut Vec<(&'static str, String, i16, i16, bool)>) {
        let kind = match node.kind() {
            ParquetFieldKind::Primitive { .. } => "leaf",
            ParquetFieldKind::Struct { .. } => "struct",
            ParquetFieldKind::List { .. } => "list",
            ParquetFieldKind::Map { .. } => "map",
        };
        out.push((
            kind,
            node.field().name().clone(),
            node.rep_level(),
            node.def_level(),
            node.nullable(),
        ));
        match node.kind() {
            ParquetFieldKind::Primitive { .. } => {}
            ParquetFieldKind::Struct { children } => children.iter().for_each(|c| walk(c, out)),
            ParquetFieldKind::List { element } => walk(element, out),
            ParquetFieldKind::Map { key, value } => {
                walk(key, out);
                walk(value, out);
            }
        }
    }
    let mut out = Vec::new();
    for field in mapping.fields() {
        walk(field, &mut out);
    }
    out
}

#[test]
fn levels_of_the_shapes_that_differ_from_arrow_rs() {
    type Expected = Vec<(&'static str, &'static str, i16, i16, bool)>;
    let cases: Vec<(&str, Expected)> = vec![
        // Rule 3: the repeated group is a struct element, its repeated
        // child a list of its own.
        (
            "message m { optional group l (LIST) { repeated group bag { repeated int32 x; } } }",
            vec![
                ("list", "l", 1, 2, true),
                ("struct", "bag", 1, 2, false),
                ("list", "x", 2, 3, false),
                ("leaf", "x", 2, 3, false),
            ],
        ),
        // Rule 3 with a MAP annotation: the element is a map.
        (
            "message m { optional group l (LIST) { repeated group m (MAP) {
                repeated group key_value { required int32 key; optional int32 value; } } } }",
            vec![
                ("list", "l", 1, 2, true),
                ("map", "m", 2, 3, false),
                ("leaf", "key", 2, 3, false),
                ("leaf", "value", 2, 4, true),
            ],
        ),
        // A map inside a list.
        (
            "message m { optional group l (LIST) { repeated group list {
                optional group element (MAP) { repeated group key_value {
                    required binary key (STRING); optional int32 value; } } } } }",
            vec![
                ("list", "l", 1, 2, true),
                ("map", "element", 2, 4, true),
                ("leaf", "key", 2, 4, false),
                ("leaf", "value", 2, 5, true),
            ],
        ),
        // A repeated map value is a list that is not nullable.
        (
            "message m { optional group m (MAP) { repeated group key_value {
                required int32 key; repeated int32 value; } } }",
            vec![
                ("map", "m", 1, 2, true),
                ("leaf", "key", 1, 2, false),
                ("list", "value", 2, 3, false),
                ("leaf", "value", 2, 3, false),
            ],
        ),
        // A map of keys only is a list of the keys; an optional key is
        // nullable.
        (
            "message m {
                optional group set (MAP) { repeated group key_value { required int32 key; } }
                required group set2 (MAP) { repeated group key_value { optional int32 key; } }
            }",
            vec![
                ("list", "set", 1, 2, true),
                ("leaf", "key", 1, 2, false),
                ("list", "set2", 1, 1, false),
                ("leaf", "key", 1, 2, true),
            ],
        ),
        // Legacy two-level lists of structs: several fields (rule 2), one
        // in a group named `array` (rule 4), and a required list.
        (
            "message m {
                optional group a (LIST) {
                    repeated group element { required binary str (STRING); optional int32 num; }
                }
                optional group b (LIST) { repeated group array { optional binary str (STRING); } }
                required group c (LIST) { repeated group c_tuple { required int32 x; } }
            }",
            vec![
                ("list", "a", 1, 2, true),
                ("struct", "element", 1, 2, false),
                ("leaf", "str", 1, 2, false),
                ("leaf", "num", 1, 3, true),
                ("list", "b", 1, 2, true),
                ("struct", "array", 1, 2, false),
                ("leaf", "str", 1, 3, true),
                ("list", "c", 1, 1, false),
                ("struct", "c_tuple", 1, 1, false),
                ("leaf", "x", 1, 1, false),
            ],
        ),
        // Repeated fields outside any LIST group: lists that are not
        // nullable, of values that are not, at the top level, in a struct
        // and a repeated group.
        (
            "message m {
                repeated int32 a;
                optional group s { repeated int64 b; }
                repeated group g { optional int32 x; repeated binary y; }
            }",
            vec![
                ("list", "a", 1, 1, false),
                ("leaf", "a", 1, 1, false),
                ("struct", "s", 0, 1, true),
                ("list", "b", 1, 2, false),
                ("leaf", "b", 1, 2, false),
                ("list", "g", 1, 1, false),
                ("struct", "g", 1, 1, false),
                ("leaf", "x", 1, 2, true),
                ("list", "y", 2, 2, false),
                ("leaf", "y", 2, 2, false),
            ],
        ),
    ];
    for (message, expected) in cases {
        let mapping = convert_message(message);
        let expected: Vec<_> = expected
            .into_iter()
            .map(|(kind, name, rep, def, nullable)| (kind, name.to_string(), rep, def, nullable))
            .collect();
        assert_eq!(nodes(&mapping), expected, "{message}");
        // The leaves' levels are those of their columns.
        let schema = descriptor(message);
        for leaf in mapping.leaves() {
            let column = &schema.columns()[leaf];
            let field = mapping.field_for_leaf(leaf).unwrap();
            let node = nodes(&mapping)
                .into_iter()
                .filter(|n| n.0 == "leaf" && &n.1 == field.name())
                .map(|n| (n.2, n.3))
                .collect::<Vec<_>>();
            assert!(
                node.contains(&(column.max_rep_level(), column.max_def_level())),
                "{message}: {}",
                column.path()
            );
        }
    }
}

#[cfg(feature = "ipc")]
/// The number of fields of `fields` and under them.
fn count_fields(fields: &Fields) -> usize {
    fields
        .iter()
        .map(|f| match f.data_type() {
            DataType::Struct(children) => 1 + count_fields(children),
            _ => 1,
        })
        .sum()
}

/// An IPC `Schema` message of one struct field whose `fan_out` children are
/// all the same table, `depth` levels down, and whose fields all share one
/// name of `name_len` bytes.
#[cfg(feature = "ipc")]
fn shared_table_message(fan_out: usize, depth: usize, name_len: usize) -> Vec<u8> {
    use arrow_ipc::{
        Endianness, FieldArgs, Int, IntArgs, Message, MessageArgs, MessageHeader, MetadataVersion,
        SchemaArgs, Struct_, Struct_Args, Type as IpcType,
    };
    let mut fbb = flatbuffers::FlatBufferBuilder::new();
    let name = fbb.create_string(&"n".repeat(name_len));
    let int = Int::create(
        &mut fbb,
        &IntArgs {
            bitWidth: 32,
            is_signed: true,
        },
    );
    let no_children = fbb.create_vector::<flatbuffers::WIPOffset<arrow_ipc::Field<'_>>>(&[]);
    let mut node = arrow_ipc::Field::create(
        &mut fbb,
        &FieldArgs {
            name: Some(name),
            nullable: true,
            type_type: IpcType::Int,
            type_: Some(int.as_union_value()),
            children: Some(no_children),
            ..Default::default()
        },
    );
    for _ in 0..depth {
        let children = fbb.create_vector(&vec![node; fan_out]);
        let struct_type = Struct_::create(&mut fbb, &Struct_Args {});
        node = arrow_ipc::Field::create(
            &mut fbb,
            &FieldArgs {
                name: Some(name),
                nullable: true,
                type_type: IpcType::Struct_,
                type_: Some(struct_type.as_union_value()),
                children: Some(children),
                ..Default::default()
            },
        );
    }
    let fields = fbb.create_vector(&[node]);
    let schema = arrow_ipc::Schema::create(
        &mut fbb,
        &SchemaArgs {
            endianness: Endianness::Little,
            fields: Some(fields),
            ..Default::default()
        },
    );
    let message = Message::create(
        &mut fbb,
        &MessageArgs {
            version: MetadataVersion::V5,
            header_type: MessageHeader::Schema,
            header: Some(schema.as_union_value()),
            ..Default::default()
        },
    );
    fbb.finish(message, None);
    fbb.finished_data().to_vec()
}

/// `message` as the value of `ARROW:schema`.
#[cfg(feature = "ipc")]
fn framed_value(message: &[u8]) -> String {
    let mut framed = vec![0xFF; 4];
    framed.extend_from_slice(&u32::try_from(message.len()).unwrap().to_le_bytes());
    framed.extend_from_slice(message);
    base64_encode(&framed)
}

#[cfg(feature = "ipc")]
#[test]
fn shared_tables_in_the_embedded_schema_are_ignored() {
    // A struct of fan-out 10 and depth 4 whose children are one table: with
    // the verifier's default limits a few kilobytes decode to 11,111
    // fields (with one 4 KiB name, 45.5 MB of names).
    let small = shared_table_message(10, 4, 1);
    let schema = arrow_ipc::root_as_message(&small)
        .unwrap()
        .header_as_schema()
        .unwrap();
    let expanded = arrow_ipc::convert::try_fb_to_schema(schema).unwrap();
    assert_eq!(count_fields(expanded.fields()), 11_111);
    assert!(small.len() < 600, "{}", small.len());

    let parquet = descriptor("message m { optional int32 a; optional binary b (STRING); }");
    let plain = convert(&parquet);
    for message in [small, shared_table_message(10, 4, 4096)] {
        let value = framed_value(&message);
        assert!(value.len() <= 6_000, "{}", value.len());
        // Rejected by the verifier, before any field is built.
        let error = decode_arrow_schema(&value).unwrap_err().to_string();
        assert!(error.contains("not an IPC message"), "{error}");
        let kv = vec![
            KeyValue::new("ARROW:schema".to_string(), value),
            KeyValue::new("k".to_string(), "v".to_string()),
        ];
        let mapping =
            parquet_to_arrow(&parquet, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
        assert_eq!(mapping.schema().fields(), plain.schema().fields());
        assert_eq!(
            mapping.schema().metadata(),
            &HashMap::from([("k".to_string(), "v".to_string())])
        );
        assert_eq!(our_levels(&mapping), our_levels(&plain));
    }
}

#[cfg(feature = "ipc")]
#[test]
fn wide_embedded_schemas_decode() {
    // The shapes with the most tables and verified bytes per byte: many
    // small fields with empty names, dictionaries, lists, metadata.
    use DataType::*;
    let n = 5000;
    let wide = |field: Field| Schema::new(vec![field; n]);
    let metadata = HashMap::from([(String::new(), String::new())]);
    for schema in [
        wide(Field::new("", Null, true)),
        wide(Field::new("", Int32, false)),
        wide(Field::new(
            "",
            Dictionary(Box::new(Int8), Box::new(Utf8)),
            true,
        )),
        wide(Field::new("", List(field("", Null, true)), true)),
        wide(Field::new("", Null, true).with_metadata(metadata)),
        wide(Field::new("", Struct(Fields::empty()), true)),
        Schema::new(vec![Field::new(
            "s",
            Struct(Fields::from(vec![Field::new("", Boolean, true); n])),
            true,
        )]),
        Schema::empty(),
    ] {
        let value = embedded(&schema).pop().unwrap().into_parts().1.unwrap();
        assert_eq!(decode_arrow_schema(&value).unwrap(), schema);
    }
}

#[cfg(feature = "ipc")]
#[test]
fn utc_time_preserves_adjusted_to_utc_metadata_and_round_trips() {
    use DataType::*;

    let parquet = descriptor(
        "message m {
            optional int32 t_ms_utc (TIME(MILLIS,true));
            optional int64 t_us_utc (TIME(MICROS,true));
            optional int64 t_ns_utc (TIME(NANOS,true));
            optional int32 t_ms_naive (TIME(MILLIS,false));
            optional int64 t_us_naive (TIME(MICROS,false));
            optional int64 t_ns_naive (TIME(NANOS,false));
            optional int32 t_legacy_ms (TIME_MILLIS);
            optional int64 t_legacy_us (TIME_MICROS);
            optional group l (LIST) { repeated group list { optional int64 element (TIME(MICROS,true)); } }
        }",
    );
    let mapping = convert(&parquet);
    let key = par1_ir::schema::ADJUSTED_TO_UTC_META_KEY;
    let meta_val = |idx: usize| {
        mapping
            .schema()
            .field(idx)
            .metadata()
            .get(key)
            .map(String::as_str)
    };
    assert_eq!(meta_val(0), Some("true"));
    assert_eq!(meta_val(1), Some("true"));
    assert_eq!(meta_val(2), Some("true"));
    assert_eq!(meta_val(3), None);
    assert_eq!(meta_val(4), None);
    assert_eq!(meta_val(5), None);
    assert_eq!(meta_val(6), Some("true"));
    assert_eq!(meta_val(7), Some("true"));
    let List(elem) = mapping.schema().field(8).data_type() else {
        panic!("expected list");
    };
    assert_eq!(elem.metadata().get(key).map(String::as_str), Some("true"));

    // Roundtrip back to Parquet schema preserves exact is_adjusted_to_utc flags.
    let rewritten = arrow_to_parquet_schema(mapping.schema(), false, None).unwrap();
    let expected = [true, true, true, false, false, false, true, true, true];
    for (i, &want_utc) in expected.iter().enumerate() {
        let Some(LogicalType::Time(t)) = rewritten.column(i).logical_type() else {
            panic!("expected LogicalType::Time on col {i}");
        };
        assert_eq!(t.is_adjusted_to_utc, want_utc, "col {i}");
    }

    // Embedded ARROW:schema hints: preserve truthy `""`, fill missing or
    // incompatible-type hints on UTC TIME (including dictionary-wrapped),
    // strip contradictory truthy hints on naive TIME, and keep absent/falsy
    // hints on naive TIME.
    let hint_pq = descriptor(
        "message h {
            optional int64 keep_empty (TIME(MICROS,true));
            optional int64 fill_missing (TIME(MICROS,true));
            optional int64 dict_utc (TIME(MICROS,true));
            optional int64 bad_type_utc (TIME(MICROS,true));
            optional int64 naive_col (TIME(MICROS,false));
            optional int64 naive_true (TIME(MICROS,false));
            optional int64 naive_empty (TIME(MICROS,false));
            optional int64 naive_false (TIME(MICROS,false));
        }",
    );
    let hint_schema = Schema::new(vec![
        Field::new("keep_empty", Time64(TimeUnit::Microsecond), true)
            .with_metadata(HashMap::from([(key.to_string(), String::new())])),
        Field::new("fill_missing", Time64(TimeUnit::Microsecond), true),
        Field::new(
            "dict_utc",
            Dictionary(Box::new(Int8), Box::new(Time64(TimeUnit::Microsecond))),
            true,
        ),
        Field::new("bad_type_utc", Utf8, true),
        Field::new("naive_col", Time64(TimeUnit::Microsecond), true),
        Field::new("naive_true", Time64(TimeUnit::Microsecond), true)
            .with_metadata(HashMap::from([(key.to_string(), "true".to_string())])),
        Field::new("naive_empty", Time64(TimeUnit::Microsecond), true)
            .with_metadata(HashMap::from([(key.to_string(), String::new())])),
        Field::new("naive_false", Time64(TimeUnit::Microsecond), true)
            .with_metadata(HashMap::from([(key.to_string(), "false".to_string())])),
    ]);
    let hinted = parquet_to_arrow(
        &hint_pq,
        Some(&embedded(&hint_schema)),
        &ArrowSchemaOptions::default(),
    )
    .unwrap();
    let hinted_val = |idx: usize| {
        hinted
            .schema()
            .field(idx)
            .metadata()
            .get(key)
            .map(String::as_str)
    };
    assert_eq!(hinted_val(0), Some(""));
    assert_eq!(hinted_val(1), Some("true"));
    assert_eq!(hinted_val(2), Some("true"));
    assert_eq!(
        hinted.schema().field(3).data_type(),
        &Time64(TimeUnit::Microsecond)
    );
    assert_eq!(hinted_val(3), Some("true"));
    assert_eq!(hinted_val(4), None);
    assert_eq!(hinted_val(5), None);
    assert_eq!(hinted_val(6), None);
    assert_eq!(hinted_val(7), Some("false"));

    // Corrupt/fallback physical + TIME pairings decoded from Thrift
    // SchemaElements fall back to plain physical Arrow types with no
    // adjusted_to_utc metadata.
    let make_elem = |name: &'static str,
                     physical_type: PhysicalType,
                     logical_type: Option<LogicalType>,
                     converted_type: Option<ConvertedType>| {
        par1_format::schema::SchemaElement {
            physical_type: Some(physical_type),
            type_length: None,
            repetition: Some(par1_format::types::Repetition::OPTIONAL),
            name,
            num_children: None,
            converted_type,
            scale: None,
            precision: None,
            field_id: None,
            logical_type,
        }
    };
    let corrupt_root = par1_format::schema::schema_from_elements(vec![
        par1_format::schema::SchemaElement {
            physical_type: None,
            type_length: None,
            repetition: None,
            name: "corrupt",
            num_children: Some(3),
            converted_type: None,
            scale: None,
            precision: None,
            field_id: None,
            logical_type: None,
        },
        make_elem(
            "i32_micros",
            PhysicalType::INT32,
            Some(LogicalType::time(
                true,
                par1_format::types::TimeUnit::MICROS,
            )),
            None,
        ),
        make_elem(
            "i64_millis",
            PhysicalType::INT64,
            Some(LogicalType::time(
                true,
                par1_format::types::TimeUnit::MILLIS,
            )),
            None,
        ),
        make_elem(
            "bin_time_millis",
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::time(
                true,
                par1_format::types::TimeUnit::MILLIS,
            )),
            Some(ConvertedType::TIME_MILLIS),
        ),
    ])
    .unwrap();
    let corrupt_pq = SchemaDescriptor::new(corrupt_root);
    let corrupt_mapped = convert(&corrupt_pq);
    assert_eq!(corrupt_mapped.schema().field(0).data_type(), &Int32);
    assert_eq!(corrupt_mapped.schema().field(1).data_type(), &Int64);
    assert_eq!(corrupt_mapped.schema().field(2).data_type(), &Binary);
    for i in 0..3 {
        assert_eq!(corrupt_mapped.schema().field(i).metadata().get(key), None);
    }
}

#[cfg(feature = "ipc")]
#[test]
fn extension_preservation_across_options_int96_and_partial_projection() {
    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};

    let ext_meta = |name: &str, payload: &str, user_k: &str, user_v: &str| {
        HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), payload.to_owned()),
            (user_k.to_owned(), user_v.to_owned()),
        ])
    };

    let mk_str = |name: &str, id: i32| {
        PrimitiveType::builder(name, PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .with_id(id)
            .build()
            .unwrap()
    };
    let mk_i32 = |name: &str, id: i32| {
        PrimitiveType::builder(name, PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(id)
            .build()
            .unwrap()
    };

    let raw_bin = PrimitiveType::builder("raw_bin", PhysicalType::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(3)
        .build()
        .unwrap();
    let ts96_ms = PrimitiveType::builder("ts96_ms", PhysicalType::INT96)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(4)
        .build()
        .unwrap();
    let ts96_ns = PrimitiveType::builder("ts96_ns", PhysicalType::INT96)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(5)
        .build()
        .unwrap();

    let pt_group = GroupType::builder("pt")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(10)
        .with_fields(vec![mk_i32("x", 11).into(), mk_i32("y", 12).into()])
        .build()
        .unwrap();

    let map_key = PrimitiveType::builder("key", PhysicalType::BYTE_ARRAY)
        .with_repetition(Repetition::REQUIRED)
        .with_logical_type(LogicalType::String)
        .with_id(21)
        .build()
        .unwrap();
    let map_val = GroupType::builder("value")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(22)
        .with_fields(vec![mk_i32("v1", 23).into(), mk_i32("v2", 24).into()])
        .build()
        .unwrap();
    let map_kv = GroupType::builder("key_value")
        .with_repetition(Repetition::REPEATED)
        .with_fields(vec![map_key.into(), map_val.into()])
        .build()
        .unwrap();
    let map_group = GroupType::builder("m")
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::Map)
        .with_id(20)
        .with_fields(vec![map_kv.into()])
        .build()
        .unwrap();

    let root = GroupType::builder("root")
        .with_fields(vec![
            mk_str("s_view", 1).into(),
            mk_str("s_utf8", 2).into(),
            raw_bin.into(),
            ts96_ms.into(),
            ts96_ns.into(),
            pt_group.into(),
            map_group.into(),
        ])
        .build()
        .unwrap();
    let pq_schema = SchemaDescriptor::new(root);

    let embedded_arrow = Schema::new(vec![
        Field::new("s_view", DataType::Utf8View, true)
            .with_metadata(ext_meta("ext.view", "pv", "k", "1")),
        Field::new("s_utf8", DataType::Utf8, true)
            .with_metadata(ext_meta("ext.utf8", "pu", "k", "2")),
        Field::new("raw_bin", DataType::Binary, true)
            .with_metadata(ext_meta("ext.bin", "pb", "k", "3")),
        Field::new(
            "ts96_ms",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            true,
        )
        .with_metadata(ext_meta("ext.ts_ms", "pms", "k", "4")),
        Field::new(
            "ts96_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        )
        .with_metadata(ext_meta("ext.ts_ns", "pns", "k", "5")),
        Field::new(
            "pt",
            DataType::Struct(Fields::from(vec![
                Field::new("x", DataType::Int32, true)
                    .with_metadata(ext_meta("ext.pt_x", "px", "k", "11")),
                Field::new("y", DataType::Int32, true),
            ])),
            true,
        )
        .with_metadata(ext_meta("ext.pt", "ppt", "k", "10")),
        Field::new(
            "m",
            DataType::Map(
                Arc::new(
                    Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("key", DataType::Utf8, false),
                            Field::new(
                                "value",
                                DataType::Struct(Fields::from(vec![
                                    Field::new("v1", DataType::Int32, true),
                                    Field::new("v2", DataType::Int32, true),
                                ])),
                                true,
                            )
                            .with_metadata(ext_meta("ext.val", "pval", "k", "22")),
                        ])),
                        false,
                    )
                    .with_metadata(ext_meta("ext.entries", "pent", "k", "200")),
                ),
                false,
            ),
            true,
        )
        .with_metadata(ext_meta("ext.map", "pmap", "k", "20")),
    ]);
    let mut kv_opt = None;
    embed_arrow_schema(&embedded_arrow, &mut kv_opt);
    let kv = kv_opt.unwrap();

    // 1. Default options preserve all compatible embedded extensions.
    let base = parquet_to_arrow(&pq_schema, Some(&kv), &ArrowSchemaOptions::default()).unwrap();
    assert_eq!(
        base.schema().field(0).extension_type_name(),
        Some("ext.view")
    );
    assert_eq!(
        base.schema().field(1).extension_type_name(),
        Some("ext.utf8")
    );
    assert_eq!(
        base.schema().field(2).extension_type_name(),
        Some("ext.bin")
    );
    assert_eq!(
        base.schema().field(3).extension_type_name(),
        Some("ext.ts_ms")
    );
    assert_eq!(
        base.schema().field(4).extension_type_name(),
        Some("ext.ts_ns")
    );
    assert_eq!(base.schema().field(5).extension_type_name(), Some("ext.pt"));
    assert_eq!(
        base.schema().field(6).extension_type_name(),
        Some("ext.map")
    );

    // 2. Options changing final storage drop incompatible embedded extensions while
    //    preserving extensions whose declared storage still equals the final storage.
    let forced_opts = ArrowSchemaOptions {
        use_embedded_arrow_schema: true,
        force_view_types: true,
        binary_as_string: true,
        int96: Some(Int96Timestamp {
            unit: TimeUnit::Nanosecond,
            timezone: None,
        }),
    };
    let forced = parquet_to_arrow(&pq_schema, Some(&kv), &forced_opts).unwrap();
    assert_eq!(forced.schema().field(0).data_type(), &DataType::Utf8View);
    assert_eq!(
        forced.schema().field(0).extension_type_name(),
        Some("ext.view")
    );
    assert_eq!(
        forced.schema().field(0).extension_type_metadata(),
        Some("pv")
    );

    assert_eq!(forced.schema().field(1).data_type(), &DataType::Utf8View);
    assert_eq!(forced.schema().field(1).extension_type_name(), None);
    assert_eq!(forced.schema().field(1).extension_type_metadata(), None);
    assert_eq!(
        forced
            .schema()
            .field(1)
            .metadata()
            .get("k")
            .map(String::as_str),
        Some("2")
    );

    assert_eq!(forced.schema().field(2).data_type(), &DataType::Utf8View);
    assert_eq!(forced.schema().field(2).extension_type_name(), None);
    assert_eq!(
        forced
            .schema()
            .field(2)
            .metadata()
            .get("k")
            .map(String::as_str),
        Some("3")
    );

    assert_eq!(
        forced.schema().field(3).data_type(),
        &DataType::Timestamp(TimeUnit::Nanosecond, None)
    );
    assert_eq!(forced.schema().field(3).extension_type_name(), None);
    assert_eq!(
        forced
            .schema()
            .field(3)
            .metadata()
            .get("k")
            .map(String::as_str),
        Some("4")
    );

    assert_eq!(
        forced.schema().field(4).data_type(),
        &DataType::Timestamp(TimeUnit::Nanosecond, None)
    );
    assert_eq!(
        forced.schema().field(4).extension_type_name(),
        Some("ext.ts_ns")
    );
    assert_eq!(
        forced.schema().field(4).extension_type_metadata(),
        Some("pns")
    );

    // 3. Partial projection on `base`:
    //    Leaves: 0=s_view, 1=s_utf8, 2=raw_bin, 3=ts96_ms, 4=ts96_ns,
    //            5=pt.x, 6=pt.y, 7=m.key, 8=m.v1, 9=m.v2.
    let proj_pt_part = base.project_leaves(&[5]).unwrap();
    assert_eq!(proj_pt_part.schema().field(0).extension_type_name(), None);
    assert_eq!(
        proj_pt_part
            .schema()
            .field(0)
            .metadata()
            .get("k")
            .map(String::as_str),
        Some("10")
    );
    let DataType::Struct(pt_kids) = proj_pt_part.schema().field(0).data_type() else {
        panic!("expected pt Struct");
    };
    assert_eq!(pt_kids[0].extension_type_name(), Some("ext.pt_x"));
    assert_eq!(pt_kids[0].extension_type_metadata(), Some("px"));

    let proj_map_key_only = base.project_leaves(&[7]).unwrap();
    assert_eq!(
        proj_map_key_only.schema().field(0).extension_type_name(),
        Some("ext.map")
    );
    let DataType::Map(mk_entries, false) = proj_map_key_only.schema().field(0).data_type() else {
        panic!("expected Map");
    };
    assert_eq!(mk_entries.extension_type_name(), Some("ext.entries"));
    let DataType::Struct(mk_kv) = mk_entries.data_type() else {
        panic!("expected entries Struct");
    };
    assert_eq!(mk_kv[1].extension_type_name(), Some("ext.val"));

    let proj_map_val_part = base.project_leaves(&[8]).unwrap();
    let mv_field = proj_map_val_part.schema().field(0);
    assert_eq!(mv_field.extension_type_name(), None);
    assert_eq!(mv_field.metadata().get("k").map(String::as_str), Some("20"));
    let DataType::Map(entries_f, false) = mv_field.data_type() else {
        panic!("expected Map");
    };
    assert_eq!(entries_f.extension_type_name(), None);
    assert_eq!(
        entries_f.metadata().get("k").map(String::as_str),
        Some("200")
    );
    let DataType::Struct(kv_fields) = entries_f.data_type() else {
        panic!("expected entries Struct");
    };
    assert_eq!(kv_fields[1].extension_type_name(), None);
    assert_eq!(
        kv_fields[1].metadata().get("k").map(String::as_str),
        Some("22")
    );
}

#[test]
fn requested_schema_extension_preserved_on_rename_and_stripped_on_partial_projection() {
    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};

    let s_col = PrimitiveType::builder("s_view", PhysicalType::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::String)
        .with_id(1)
        .build()
        .unwrap();
    let x_col = PrimitiveType::builder("x", PhysicalType::INT32)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(11)
        .build()
        .unwrap();
    let y_col = PrimitiveType::builder("y", PhysicalType::INT32)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(12)
        .build()
        .unwrap();
    let pt_group = GroupType::builder("pt")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(10)
        .with_fields(vec![x_col.into(), y_col.into()])
        .build()
        .unwrap();
    let root = GroupType::builder("root")
        .with_fields(vec![s_col.into(), pt_group.into()])
        .build()
        .unwrap();
    let pq_schema = SchemaDescriptor::new(root);

    let req_schema = Schema::new(vec![
        Field::new(
            "renamed_pt",
            DataType::Struct(Fields::from(vec![
                Field::new("rx", DataType::Int32, true).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_owned(), "11".to_owned()),
                    (EXTENSION_TYPE_NAME_KEY.to_owned(), "ext.req_rx".to_owned()),
                ])),
                Field::new("ry", DataType::Int32, true).with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_owned(),
                    "12".to_owned(),
                )])),
            ])),
            true,
        )
        .with_metadata(HashMap::from([
            (PARQUET_FIELD_ID_META_KEY.to_owned(), "10".to_owned()),
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "ext.req_pt".to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "preq".to_owned()),
            ("req.keep".to_owned(), "yes".to_owned()),
        ])),
        Field::new("renamed_s", DataType::Utf8, true).with_metadata(HashMap::from([
            (PARQUET_FIELD_ID_META_KEY.to_owned(), "1".to_owned()),
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "ext.req_s".to_owned()),
        ])),
    ]);
    let req_mapped =
        parquet_to_arrow_requested(&pq_schema, &req_schema, FieldMatching::FieldId).unwrap();
    assert_eq!(req_mapped.schema().field(0).name(), "renamed_pt");
    assert_eq!(
        req_mapped.schema().field(0).extension_type_name(),
        Some("ext.req_pt")
    );
    assert_eq!(req_mapped.schema().field(1).data_type(), &DataType::Utf8);
    assert_eq!(
        req_mapped.schema().field(1).extension_type_name(),
        Some("ext.req_s")
    );

    // Leaf 1 = pt.x: narrows renamed_pt, strips ext.req_pt, keeps req.keep and unchanged child ext.req_rx.
    let req_proj_part = req_mapped.project_leaves(&[1]).unwrap();
    assert_eq!(req_proj_part.schema().field(0).extension_type_name(), None);
    assert_eq!(
        req_proj_part.schema().field(0).extension_type_metadata(),
        None
    );
    assert_eq!(
        req_proj_part
            .schema()
            .field(0)
            .metadata()
            .get("req.keep")
            .map(String::as_str),
        Some("yes")
    );
    let DataType::Struct(req_kids) = req_proj_part.schema().field(0).data_type() else {
        panic!("expected Struct");
    };
    assert_eq!(req_kids[0].extension_type_name(), Some("ext.req_rx"));
}
