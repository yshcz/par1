//! A generic Thrift tree, to re-encode a footer with the quirks of other
//! writers or edit it into a malformed one.

use std::sync::Arc;

use crate::metadata::*;
use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use crate::statistics::{StatValue, Statistics};
use crate::thrift::{Decoder, ElementType, FieldType};
use crate::types::{EncodingMask, LogicalType, PhysicalType, Repetition, TimeUnit};

#[derive(Debug, Clone)]
pub(super) enum V {
    Bool(bool),
    Byte(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    Double(f64),
    Binary(Vec<u8>),
    List(ElementType, Vec<V>),
    Map(ElementType, ElementType, Vec<(V, V)>),
    Struct(Vec<(i16, V)>),
    Uuid([u8; 16]),
}

pub(super) fn parse_struct(r: &mut Decoder<'_>) -> Vec<(i16, V)> {
    let mut fields = Vec::new();
    let mut last = 0;
    while let Some(f) = r.next_field(&mut last).unwrap() {
        let v = match f.ty {
            FieldType::BooleanTrue | FieldType::BooleanFalse => V::Bool(f.bool().unwrap()),
            FieldType::Byte => parse_elem(r, ElementType::Byte),
            FieldType::I16 => parse_elem(r, ElementType::I16),
            FieldType::I32 => parse_elem(r, ElementType::I32),
            FieldType::I64 => parse_elem(r, ElementType::I64),
            FieldType::Double => parse_elem(r, ElementType::Double),
            FieldType::Binary => parse_elem(r, ElementType::Binary),
            FieldType::List => parse_elem(r, ElementType::List),
            FieldType::Struct => parse_elem(r, ElementType::Struct),
            other => panic!("no {other:?} in Parquet metadata"),
        };
        fields.push((f.id, v));
    }
    fields
}

pub(super) fn parse_elem(r: &mut Decoder<'_>, elem: ElementType) -> V {
    match elem {
        ElementType::Bool => V::Bool(r.bool().unwrap()),
        ElementType::Byte => V::Byte(r.i8().unwrap()),
        ElementType::I16 => V::I16(r.i16().unwrap()),
        ElementType::I32 => V::I32(r.i32().unwrap()),
        ElementType::I64 => V::I64(r.i64().unwrap()),
        ElementType::Double => V::Double(r.double().unwrap()),
        ElementType::Binary => V::Binary(r.binary().unwrap().to_vec()),
        ElementType::List => {
            let h = r.list_header().unwrap();
            V::List(h.elem, (0..h.len).map(|_| parse_elem(r, h.elem)).collect())
        }
        ElementType::Struct => V::Struct(parse_struct(r)),
        other => panic!("no {other:?} in Parquet metadata"),
    }
}

pub(super) fn parse(bytes: &[u8]) -> Vec<(i16, V)> {
    let mut r = Decoder::new(bytes);
    let fields = parse_struct(&mut r);
    assert_eq!(r.remaining(), 0);
    fields
}

/// How to re-encode a tree.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Quirks {
    /// Every struct's fields in reverse order.
    pub(super) reverse: bool,
    /// Unknown fields of every type at the end of every struct.
    pub(super) unknown_fields: bool,
    /// Empty lists as a single `0x00`, as fastparquet writes them.
    pub(super) zero_empty_lists: bool,
    /// Every field header in the long form.
    pub(super) long_headers: bool,
    /// `false` list elements as 0.
    pub(super) zero_false: bool,
}

pub(super) fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub(super) fn zigzag(out: &mut Vec<u8>, v: i64) {
    varint(out, ((v << 1) ^ (v >> 63)) as u64);
}

pub(super) fn elem_type(v: &V) -> ElementType {
    match v {
        V::Bool(_) => ElementType::Bool,
        V::Byte(_) => ElementType::Byte,
        V::I16(_) => ElementType::I16,
        V::I32(_) => ElementType::I32,
        V::I64(_) => ElementType::I64,
        V::Double(_) => ElementType::Double,
        V::Binary(_) => ElementType::Binary,
        V::List(..) => ElementType::List,
        V::Map(..) => ElementType::Map,
        V::Struct(_) => ElementType::Struct,
        V::Uuid(_) => ElementType::Uuid,
    }
}

pub(super) fn unknown_fields() -> Vec<(i16, V)> {
    let nested = V::Struct(vec![
        (
            1,
            V::List(ElementType::Binary, vec![V::Binary(b"x".to_vec())]),
        ),
        (2, V::Struct(vec![(1, V::I64(-5)), (2, V::Bool(true))])),
        (
            3,
            V::Map(
                ElementType::I32,
                ElementType::Struct,
                vec![(V::I32(1), V::Struct(vec![(4, V::Double(1.5))]))],
            ),
        ),
        (4, V::Uuid([7; 16])),
        (
            5,
            V::List(
                ElementType::List,
                vec![V::List(ElementType::I16, vec![V::I16(3)])],
            ),
        ),
        (6, V::Map(ElementType::I32, ElementType::I32, Vec::new())),
        (7, V::Byte(-1)),
    ]);
    vec![
        (1000, nested),
        (1001, V::I32(7)),
        (2000, V::Bool(false)),
        (-3, V::Binary(vec![0xff; 3])),
    ]
}

pub(super) fn emit_struct(out: &mut Vec<u8>, fields: &[(i16, V)], q: Quirks) {
    let mut fields = fields.to_vec();
    if q.reverse {
        fields.reverse();
    }
    let mut last = 0;
    emit_fields(out, &fields, q, &mut last);
    if q.unknown_fields {
        let q = Quirks {
            unknown_fields: false,
            ..q
        };
        emit_fields(out, &unknown_fields(), q, &mut last);
    }
    out.push(0);
}

pub(super) fn emit_fields(out: &mut Vec<u8>, fields: &[(i16, V)], q: Quirks, last: &mut i16) {
    for (id, v) in fields {
        let ty = match v {
            V::Bool(true) => 1,
            V::Bool(false) => 2,
            other => elem_type(other) as u8,
        };
        let delta = i32::from(*id) - i32::from(*last);
        if !q.long_headers && (1..=15).contains(&delta) {
            out.push(((delta as u8) << 4) | ty);
        } else {
            out.push(ty);
            zigzag(out, i64::from(*id));
        }
        *last = *id;
        if !matches!(v, V::Bool(_)) {
            emit_value(out, v, q);
        }
    }
}

pub(super) fn emit_value(out: &mut Vec<u8>, v: &V, q: Quirks) {
    match v {
        V::Bool(b) => out.push(match (b, q.zero_false) {
            (true, _) => 1,
            (false, true) => 0,
            (false, false) => 2,
        }),
        V::Byte(b) => out.push(*b as u8),
        V::I16(i) => zigzag(out, i64::from(*i)),
        V::I32(i) => zigzag(out, i64::from(*i)),
        V::I64(i) => zigzag(out, *i),
        V::Double(d) => out.extend_from_slice(&d.to_le_bytes()),
        V::Binary(b) => {
            varint(out, b.len() as u64);
            out.extend_from_slice(b);
        }
        V::List(elem, items) => {
            if items.is_empty() && q.zero_empty_lists {
                out.push(0);
            } else if items.len() < 15 {
                out.push(((items.len() as u8) << 4) | *elem as u8);
            } else {
                out.push(0xf0 | *elem as u8);
                varint(out, items.len() as u64);
            }
            for item in items {
                emit_value(out, item, q);
            }
        }
        V::Map(key, value, pairs) => {
            varint(out, pairs.len() as u64);
            if !pairs.is_empty() {
                out.push(((*key as u8) << 4) | *value as u8);
            }
            for (k, v) in pairs {
                emit_value(out, k, q);
                emit_value(out, v, q);
            }
        }
        V::Struct(fields) => emit_struct(out, fields, q),
        V::Uuid(u) => out.extend_from_slice(u),
    }
}

pub(super) fn emit(fields: &[(i16, V)], q: Quirks) -> Vec<u8> {
    let mut out = Vec::new();
    emit_struct(&mut out, fields, q);
    out
}

pub(super) fn get(fields: &mut [(i16, V)], id: i16) -> &mut V {
    &mut fields.iter_mut().find(|(i, _)| *i == id).unwrap().1
}

pub(super) fn fields_of(v: &mut V) -> &mut Vec<(i16, V)> {
    match v {
        V::Struct(fields) => fields,
        other => panic!("{other:?} is not a struct"),
    }
}

pub(super) fn items_of(v: &mut V) -> &mut Vec<V> {
    match v {
        V::List(_, items) => items,
        other => panic!("{other:?} is not a list"),
    }
}

/// The `ColumnMetaData` of chunk `col` of row group `rg` of a
/// `FileMetaData` tree.
pub(super) fn column_meta_data(tree: &mut [(i16, V)], rg: usize, col: usize) -> &mut Vec<(i16, V)> {
    let row_group = fields_of(&mut items_of(get(tree, 4))[rg]);
    let chunk = fields_of(&mut items_of(get(row_group, 1))[col]);
    fields_of(get(chunk, 3))
}

/// A file of three columns, `a` (string), `b` (timestamp) and `c` (int8),
/// and one row group.
pub(super) fn small_file() -> (FileProperties, Arc<SchemaDescriptor>, Vec<RowGroupMetadata>) {
    let leaf = |name: &str, t, logical| -> SchemaType {
        PrimitiveType::builder(name, t)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(logical)
            .build()
            .unwrap()
            .into()
    };
    let root = GroupType::builder("schema")
        .with_fields(vec![
            leaf("a", PhysicalType::BYTE_ARRAY, LogicalType::String),
            leaf(
                "b",
                PhysicalType::INT64,
                LogicalType::timestamp(true, TimeUnit::MICROS),
            ),
            leaf("c", PhysicalType::INT32, LogicalType::integer(8, true)),
        ])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));
    let chunk = |min: StatValue, max: StatValue| {
        ColumnChunkMetadata::new()
            .with_encodings(EncodingMask::new_from_encodings(
                [Encoding::PLAIN, Encoding::RLE].iter(),
            ))
            .with_num_values(10)
            .with_total_uncompressed_size(100)
            .with_total_compressed_size(80)
            .with_data_page_offset(4)
            .with_statistics(Some(
                Statistics::new(Some(min), Some(max)).with_null_count(Some(1)),
            ))
            .with_encoding_stats(Some(vec![PageEncodingStats::new(
                PageType::DATA_PAGE,
                Encoding::PLAIN,
                1,
            )]))
    };
    let row_group = RowGroupMetadata::from_columns([
        chunk(StatValue::new(b"abc"), StatValue::new(b"xyz")),
        chunk(StatValue::from(-5i64), StatValue::from(7i64)),
        chunk(StatValue::from(-3i32), StatValue::from(9i32)),
    ])
    .with_total_byte_size(300)
    .with_num_rows(10)
    .with_ordinal(Some(0));
    let orders = FileProperties::column_orders_for(&schema);
    let props = FileProperties::new(2, 10, None, None, Some(orders));
    (props, schema, vec![row_group])
}

pub(super) fn small_tree() -> (DecodedFooter, Vec<(i16, V)>) {
    let (props, schema, row_groups) = small_file();
    let mut bytes = Vec::new();
    encode_footer_body(&mut bytes, &props, &schema, &row_groups, true).unwrap();
    let footer = decode_footer_body(&bytes, &MetadataOptions::new()).unwrap();
    (footer, parse(&bytes))
}

pub(super) fn decode_tree(tree: &[(i16, V)]) -> Result<DecodedFooter> {
    decode_footer_body(&emit(tree, Quirks::default()), &MetadataOptions::new())
}
