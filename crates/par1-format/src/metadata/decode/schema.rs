//! The schema of the footer.

use std::sync::Arc;

use super::{DecodeResult, Fields, capacity, footer_error, invalid, physical_type, require};
use crate::errors::{ParquetError, Result};
use crate::metadata::fields::*;
use crate::schema::{ColumnDescriptor, SchemaDescriptor, SchemaElement, schema_from_elements};
use crate::thrift::{Decoder, ElementType, FieldType};
use crate::types::{ConvertedType, EdgeInterpolationAlgorithm, LogicalType, Repetition, TimeUnit};

/// `SchemaElement`: `name` and a stop.
const MIN_SCHEMA_ELEMENT_LEN: usize = 3;

/// The schema descriptor stores the full path of every leaf, so a deep
/// schema with many leaves holds far more than its footer: a schema whose
/// leaf descriptors would take more than
/// `max(MIN_PATH_BUDGET, footer_len * PATH_BUDGET_FACTOR)` bytes is
/// rejected.
///
/// 64 keeps large footers in the order of the rest of the decode, which
/// already takes up to about 40 times its input (a column chunk of 20 bytes
/// decodes to some 400). [`MIN_PATH_BUDGET`] (1 MiB) gives small zero-row
/// footers with deeply nested structs headroom so valid empty files are not
/// rejected merely because they lack row-group `ColumnChunk` metadata to
/// inflate `footer_len`, while still stopping multi-megabyte quadratic path
/// amplification from small inputs.
const PATH_BUDGET_FACTOR: usize = 64;

/// Minimum column-path heap budget in bytes for small footers (1 MiB).
const MIN_PATH_BUDGET: usize = 1024 * 1024;

/// The bytes the allocator takes for a request of `len` bytes: none for 0,
/// else `len` rounded up to the 16 bytes that common allocators hand out at
/// the least.
const fn heap_cost(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.saturating_add(15) & !15
    }
}

/// What a leaf costs the schema descriptor beyond its path: the `Arc` of its
/// [`ColumnDescriptor`] and its slot in the list of leaves, which may have
/// doubled.
const LEAF_COST: usize = heap_cost(size_of::<ColumnDescriptor>() + 2 * size_of::<usize>())
    + 2 * size_of::<Arc<ColumnDescriptor>>();

pub(super) fn read_schema(r: &mut Decoder<'_>, footer_len: usize) -> Result<Arc<SchemaDescriptor>> {
    let len = r
        .list_header()
        .and_then(|h| h.expect(ElementType::Struct))
        .map_err(footer_error)?;
    let mut elements = Vec::with_capacity(capacity(len, r.remaining(), MIN_SCHEMA_ELEMENT_LEN));
    for i in 0..len {
        let element = read_schema_element(r)
            .map_err(|e| e.into_parquet(format_args!("Parquet footer: schema element {i}")))?;
        elements.push(element);
    }
    check_path_budget(&elements, footer_len)?;
    let root = schema_from_elements(elements)?;
    Ok(Arc::new(SchemaDescriptor::try_new(root)?))
}

/// Rejects a schema whose leaf descriptors, which hold the full path of
/// their leaf, would take more than
/// `max(MIN_PATH_BUDGET, footer_len * PATH_BUDGET_FACTOR)` bytes. A leaf at
/// depth `d` costs the allocation of its `Vec` of `d` names, that of each
/// name, and [`LEAF_COST`]. The elements are walked as
/// [`schema_from_elements`] reads them; it reports malformed lists.
fn check_path_budget(elements: &[SchemaElement<'_>], footer_len: usize) -> Result<()> {
    struct Group {
        remaining: usize,
        depth: usize,
        /// The allocations of the names of the path down to this group.
        name_cost: usize,
    }
    let children = |e: &SchemaElement<'_>| e.num_children.map_or(0, |n| n.max(0) as usize);

    let Some((root, rest)) = elements.split_first() else {
        return Ok(());
    };
    let root_children = children(root);
    let budget = footer_len
        .saturating_mul(PATH_BUDGET_FACTOR)
        .max(MIN_PATH_BUDGET);
    let total = if root_children == rest.len() && rest.iter().all(|e| children(e) == 0) {
        let mut total = 0usize;
        let single_name_vec = heap_cost(size_of::<String>());
        for element in rest {
            let leaf = single_name_vec
                .saturating_add(heap_cost(element.name.len()))
                .saturating_add(LEAF_COST);
            total = total.saturating_add(leaf);
        }
        total
    } else {
        let mut stack = vec![Group {
            remaining: root_children,
            depth: 0,
            name_cost: 0,
        }];
        let mut total = 0usize;
        for element in rest {
            while stack.last().is_some_and(|g| g.remaining == 0) {
                stack.pop();
            }
            let Some(parent) = stack.last_mut() else {
                break;
            };
            parent.remaining -= 1;
            let depth = parent.depth + 1;
            let name_cost = parent
                .name_cost
                .saturating_add(heap_cost(element.name.len()));
            match children(element) {
                0 => {
                    let names = heap_cost(depth.saturating_mul(size_of::<String>()));
                    let leaf = names.saturating_add(name_cost).saturating_add(LEAF_COST);
                    total = total.saturating_add(leaf);
                }
                remaining => stack.push(Group {
                    remaining,
                    depth,
                    name_cost,
                }),
            }
        }
        total
    };

    if total > budget {
        return Err(ParquetError::general_fmt(format_args!(
            "Parquet footer: the column paths of a schema of {footer_len} bytes would take {total} bytes (limit {budget} bytes)"
        )));
    }
    Ok(())
}

fn read_schema_element<'a>(r: &mut Decoder<'a>) -> DecodeResult<SchemaElement<'a>> {
    let mut e = SchemaElement {
        physical_type: None,
        type_length: None,
        repetition: None,
        name: "",
        num_children: None,
        converted_type: None,
        scale: None,
        precision: None,
        field_id: None,
        logical_type: None,
    };
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_SE_TYPE, FieldType::I32) => e.physical_type = Some(physical_type(r.i32()?)?),
            (FIELD_SE_TYPE_LENGTH, FieldType::I32) => e.type_length = Some(r.i32()?),
            (FIELD_SE_REPETITION, FieldType::I32) => e.repetition = Some(repetition(r.i32()?)?),
            (FIELD_SE_NAME, FieldType::Binary) => {
                e.name = r.string()?;
                seen |= 1;
            }
            (FIELD_SE_NUM_CHILDREN, FieldType::I32) => e.num_children = Some(r.i32()?),
            (FIELD_SE_CONVERTED_TYPE, FieldType::I32) => {
                e.converted_type = Some(ConvertedType::from(r.i32()?));
            }
            (FIELD_SE_SCALE, FieldType::I32) => e.scale = Some(r.i32()?),
            (FIELD_SE_PRECISION, FieldType::I32) => e.precision = Some(r.i32()?),
            (FIELD_SE_FIELD_ID, FieldType::I32) => e.field_id = Some(r.i32()?),
            (FIELD_SE_LOGICAL_TYPE, FieldType::Struct) => e.logical_type = read_logical_type(r)?,
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &["SchemaElement.name"])?;
    // The builders reject a converted type other than the one the logical
    // type implies. A reader that does not know the logical type reads the
    // converted type, which writers set for such readers.
    match (&e.logical_type, e.converted_type) {
        (Some(LogicalType::_Unknown { .. }), Some(ConvertedType::_Unknown(_))) => {
            e.converted_type = None;
        }
        (Some(LogicalType::_Unknown { .. }), Some(_)) => {
            e.logical_type = None;
        }
        (Some(_), Some(ConvertedType::_Unknown(_))) => e.converted_type = None,
        _ => {}
    }
    Ok(e)
}

#[inline]
fn repetition(code: i32) -> DecodeResult<Repetition> {
    Repetition::from_code(code).ok_or_else(|| invalid("unknown repetition"))
}

/// Reads a `LogicalType` union: the first member counts, an unknown one is
/// [`LogicalType::_Unknown`], an empty union is no logical type.
fn read_logical_type(r: &mut Decoder<'_>) -> DecodeResult<Option<LogicalType>> {
    let mut logical_type = None;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        if logical_type.is_some() {
            r.skip(f.ty)?;
            continue;
        }
        let empty = |r: &mut Decoder<'_>, t: LogicalType| -> DecodeResult<LogicalType> {
            r.skip(FieldType::Struct)?;
            Ok(t)
        };
        let t = match (f.id, f.ty) {
            (FIELD_LT_STRING, FieldType::Struct) => empty(r, LogicalType::String)?,
            (FIELD_LT_MAP, FieldType::Struct) => empty(r, LogicalType::Map)?,
            (FIELD_LT_LIST, FieldType::Struct) => empty(r, LogicalType::List)?,
            (FIELD_LT_ENUM, FieldType::Struct) => empty(r, LogicalType::Enum)?,
            (FIELD_LT_DECIMAL, FieldType::Struct) => read_decimal(r)?,
            (FIELD_LT_DATE, FieldType::Struct) => empty(r, LogicalType::Date)?,
            (id @ (FIELD_LT_TIME | FIELD_LT_TIMESTAMP), FieldType::Struct) => read_time(r, id)?,
            (FIELD_LT_INTEGER, FieldType::Struct) => read_integer(r)?,
            (FIELD_LT_UNKNOWN, FieldType::Struct) => empty(r, LogicalType::Unknown)?,
            (FIELD_LT_JSON, FieldType::Struct) => empty(r, LogicalType::Json)?,
            (FIELD_LT_BSON, FieldType::Struct) => empty(r, LogicalType::Bson)?,
            (FIELD_LT_UUID, FieldType::Struct) => empty(r, LogicalType::Uuid)?,
            (FIELD_LT_FLOAT16, FieldType::Struct) => empty(r, LogicalType::Float16)?,
            (FIELD_LT_VARIANT, FieldType::Struct) => read_variant(r)?,
            (FIELD_LT_GEOMETRY, FieldType::Struct) => read_geometry(r)?,
            (FIELD_LT_GEOGRAPHY, FieldType::Struct) => read_geography(r)?,
            (FIELD_LT_FILE, FieldType::Struct) => empty(r, LogicalType::File)?,
            (field_id, ty) => {
                r.skip(ty)?;
                LogicalType::_Unknown { field_id }
            }
        };
        logical_type = Some(t);
    }
    Ok(logical_type)
}

fn read_decimal(r: &mut Decoder<'_>) -> DecodeResult<LogicalType> {
    let (mut scale, mut precision) = (0, 0);
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_DEC_SCALE, FieldType::I32) => {
                scale = r.i32()?;
                seen |= 1;
            }
            (FIELD_DEC_PRECISION, FieldType::I32) => {
                precision = r.i32()?;
                seen |= 2;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &["DecimalType.scale", "DecimalType.precision"])?;
    Ok(LogicalType::decimal(scale, precision))
}

/// Reads a `TimeType` (member 7) or `TimestampType` (member 8). A unit this
/// crate does not know makes the whole type [`LogicalType::_Unknown`].
fn read_time(r: &mut Decoder<'_>, field_id: i16) -> DecodeResult<LogicalType> {
    let mut is_adjusted_to_utc = false;
    let mut unit = None;
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_TIME_IS_ADJUSTED_TO_UTC, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                is_adjusted_to_utc = f.bool()?;
                seen |= 1;
            }
            (FIELD_TIME_UNIT, FieldType::Struct) => {
                unit = read_time_unit(r)?;
                seen |= 2;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &["TimeType.isAdjustedToUTC", "TimeType.unit"])?;
    Ok(match (unit, field_id) {
        (Some(unit), FIELD_LT_TIME) => LogicalType::time(is_adjusted_to_utc, unit),
        (Some(unit), _) => LogicalType::timestamp(is_adjusted_to_utc, unit),
        (None, _) => LogicalType::_Unknown { field_id },
    })
}

/// Reads a `TimeUnit` union; `None` for an unknown member or an empty union.
fn read_time_unit(r: &mut Decoder<'_>) -> DecodeResult<Option<TimeUnit>> {
    let mut unit = None;
    let mut first = true;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        let member = match (f.id, f.ty) {
            (FIELD_TU_MILLIS, FieldType::Struct) => Some(TimeUnit::MILLIS),
            (FIELD_TU_MICROS, FieldType::Struct) => Some(TimeUnit::MICROS),
            (FIELD_TU_NANOS, FieldType::Struct) => Some(TimeUnit::NANOS),
            _ => None,
        };
        r.skip(f.ty)?;
        if first {
            unit = member;
            first = false;
        }
    }
    Ok(unit)
}

fn read_integer(r: &mut Decoder<'_>) -> DecodeResult<LogicalType> {
    let (mut bit_width, mut is_signed) = (0, false);
    let mut seen = 0;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_INT_BIT_WIDTH, FieldType::Byte) => {
                bit_width = r.i8()?;
                seen |= 1;
            }
            (FIELD_INT_IS_SIGNED, FieldType::BooleanTrue | FieldType::BooleanFalse) => {
                is_signed = f.bool()?;
                seen |= 2;
            }
            _ => r.skip(f.ty)?,
        }
    }
    require(seen, &["IntType.bitWidth", "IntType.isSigned"])?;
    Ok(LogicalType::integer(bit_width, is_signed))
}

fn read_variant(r: &mut Decoder<'_>) -> DecodeResult<LogicalType> {
    let mut version = None;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_VAR_VERSION, FieldType::Byte) => version = Some(r.i8()?),
            _ => r.skip(f.ty)?,
        }
    }
    Ok(LogicalType::variant(version))
}

fn read_geometry(r: &mut Decoder<'_>) -> DecodeResult<LogicalType> {
    let mut crs = None;
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_GEO_CRS, FieldType::Binary) => crs = Some(r.string()?.to_owned()),
            _ => r.skip(f.ty)?,
        }
    }
    Ok(LogicalType::geometry(crs))
}

fn read_geography(r: &mut Decoder<'_>) -> DecodeResult<LogicalType> {
    let (mut crs, mut algorithm) = (None, None);
    let mut fields = Fields::default();
    while let Some(f) = fields.next(r)? {
        match (f.id, f.ty) {
            (FIELD_GEO_CRS, FieldType::Binary) => crs = Some(r.string()?.to_owned()),
            (FIELD_GEO_ALGORITHM, FieldType::I32) => {
                algorithm = Some(EdgeInterpolationAlgorithm::from(r.i32()?));
            }
            _ => r.skip(f.ty)?,
        }
    }
    Ok(LogicalType::geography(crs, algorithm))
}
