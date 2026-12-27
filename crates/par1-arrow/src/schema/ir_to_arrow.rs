//! Translate IR field types and metadata to Arrow.

use std::sync::Arc;

use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_ir::schema::{
    BinaryLayout, DictKey, IntervalUnit, IrField, IrMap, IrSchema, IrType as I, TimeUnit,
};

use super::depth::{MAX_TYPE_DEPTH, next_depth};

/// Translates an IR schema to Arrow without touching any column data.
pub fn schema_to_arrow(schema: &IrSchema) -> Result<arrow_schema::SchemaRef> {
    schema_to_arrow_with_kv(schema, None)
}

/// Translates an IR schema to Arrow, resolving `"projjson:<key>"` geospatial
/// CRS references against `key_value_metadata` when available.
pub(crate) fn schema_to_arrow_with_kv(
    schema: &IrSchema,
    key_value_metadata: Option<&[KeyValue]>,
) -> Result<arrow_schema::SchemaRef> {
    let fields = schema
        .fields()
        .iter()
        .map(|f| field_to_arrow_with_kv(f, key_value_metadata))
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(ArrowSchema::new_with_metadata(
        fields,
        schema
            .metadata()
            .clone()
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>(),
    )))
}

/// Translates an IR field to Arrow iteratively within [`MAX_TYPE_DEPTH`].
pub fn field_to_arrow(field: &IrField) -> Result<arrow_schema::FieldRef> {
    field_to_arrow_with_kv(field, None)
}

/// Translates an IR field to Arrow iteratively within [`MAX_TYPE_DEPTH`],
/// resolving `"projjson:<key>"` geospatial CRS references against
/// `key_value_metadata` when available.
pub(crate) fn field_to_arrow_with_kv(
    field: &IrField,
    key_value_metadata: Option<&[KeyValue]>,
) -> Result<arrow_schema::FieldRef> {
    let (mut fields_out, _) = translate_to_arrow(
        vec![Step::EnterField(field, MAX_TYPE_DEPTH)],
        key_value_metadata,
    )?;
    Ok(fields_out.pop().expect("root field built"))
}

enum Step<'a> {
    EnterField(&'a IrField, usize),
    EnterType(&'a I, usize),
    BuildField(&'a IrField),
    BuildMapEntry(&'a IrMap),
    Struct(usize),
    Wrap(WrapArrow),
    Dict(DictKey),
}

enum WrapArrow {
    List,
    ListView,
    LargeList,
    LargeListView,
    FixedSizeList(i32),
    Map(bool),
}

fn translate_to_arrow(
    mut stack: Vec<Step<'_>>,
    key_value_metadata: Option<&[KeyValue]>,
) -> Result<(Vec<arrow_schema::FieldRef>, Vec<A>)> {
    let mut fields_out: Vec<arrow_schema::FieldRef> = Vec::new();
    let mut types_out: Vec<A> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::EnterField(field, rem) => {
                stack.push(Step::BuildField(field));
                stack.push(Step::EnterType(field.data_type(), rem));
            }
            Step::EnterType(data, rem) => {
                let rem = next_depth(rem)?;
                match data {
                    I::List(field) => {
                        stack.push(Step::Wrap(WrapArrow::List));
                        stack.push(Step::EnterField(field, rem));
                    }
                    I::ListView(field) => {
                        stack.push(Step::Wrap(WrapArrow::ListView));
                        stack.push(Step::EnterField(field, rem));
                    }
                    I::LargeList(field) => {
                        stack.push(Step::Wrap(WrapArrow::LargeList));
                        stack.push(Step::EnterField(field, rem));
                    }
                    I::LargeListView(field) => {
                        stack.push(Step::Wrap(WrapArrow::LargeListView));
                        stack.push(Step::EnterField(field, rem));
                    }
                    I::FixedSizeList(field, size) => {
                        let size = i32::try_from(*size).map_err(|_| {
                            ParquetError::invalid_input("fixed-size list length exceeds i32::MAX")
                        })?;
                        stack.push(Step::Wrap(WrapArrow::FixedSizeList(size)));
                        stack.push(Step::EnterField(field, rem));
                    }
                    I::Map(map) => {
                        let entry_rem = next_depth(rem)?;
                        stack.push(Step::Wrap(WrapArrow::Map(map.sorted)));
                        stack.push(Step::BuildMapEntry(map));
                        stack.push(Step::EnterField(&map.value, entry_rem));
                        stack.push(Step::EnterField(&map.key, entry_rem));
                    }
                    I::Struct(fields) => {
                        stack.push(Step::Struct(fields.len()));
                        for field in fields.iter().rev() {
                            stack.push(Step::EnterField(field, rem));
                        }
                    }
                    I::Dict { key, value, .. } => {
                        let _ = next_depth(rem)?;
                        stack.push(Step::Dict(*key));
                        stack.push(Step::EnterType(value, rem));
                    }
                    scalar => types_out.push(scalar_type_to_arrow(scalar)?),
                }
            }
            Step::BuildField(field) => {
                let data_type = types_out.pop().expect("field type built");
                let mut metadata = field
                    .metadata()
                    .clone()
                    .into_iter()
                    .collect::<std::collections::HashMap<_, _>>();
                if let Some(geo) = field.data_type().geospatial_ref() {
                    super::geoarrow::apply_geoarrow_metadata(
                        &data_type,
                        &mut metadata,
                        geo,
                        key_value_metadata,
                    )?;
                }
                let mut out = ArrowField::new(field.name(), data_type, field.is_nullable())
                    .with_metadata(metadata);
                if let I::Dict { ordered, .. } = field.data_type() {
                    out = out.with_dict_is_ordered(*ordered);
                }
                fields_out.push(Arc::new(out));
            }
            Step::BuildMapEntry(map) => {
                let value = fields_out.pop().expect("map value built");
                let key = fields_out.pop().expect("map key built");
                let entry = ArrowField::new(
                    map.entries_name.as_ref(),
                    A::Struct(vec![key, value].into()),
                    false,
                )
                .with_metadata(
                    map.entries_meta
                        .clone()
                        .into_iter()
                        .collect::<std::collections::HashMap<_, _>>(),
                );
                fields_out.push(Arc::new(entry));
            }
            Step::Struct(count) => {
                let start = fields_out.len() - count;
                let children = fields_out.split_off(start);
                types_out.push(A::Struct(children.into()));
            }
            Step::Wrap(kind) => {
                let child = fields_out.pop().expect("child field built");
                types_out.push(match kind {
                    WrapArrow::List => A::List(child),
                    WrapArrow::ListView => A::ListView(child),
                    WrapArrow::LargeList => A::LargeList(child),
                    WrapArrow::LargeListView => A::LargeListView(child),
                    WrapArrow::FixedSizeList(size) => A::FixedSizeList(child, size),
                    WrapArrow::Map(sorted) => A::Map(child, sorted),
                });
            }
            Step::Dict(key) => {
                let value = Box::new(types_out.pop().expect("dict value built"));
                types_out.push(A::Dictionary(Box::new(dict_key_to_arrow(key)), value));
            }
        }
    }
    Ok((fields_out, types_out))
}

const fn dict_key_to_arrow(key: DictKey) -> A {
    match key {
        DictKey::I8 => A::Int8,
        DictKey::I16 => A::Int16,
        DictKey::I32 => A::Int32,
        DictKey::I64 => A::Int64,
        DictKey::U8 => A::UInt8,
        DictKey::U16 => A::UInt16,
        DictKey::U32 => A::UInt32,
        DictKey::U64 => A::UInt64,
    }
}

fn arrow_time(unit: TimeUnit) -> arrow_schema::TimeUnit {
    use arrow_schema::TimeUnit as A;
    match unit {
        TimeUnit::Second => A::Second,
        TimeUnit::Millisecond => A::Millisecond,
        TimeUnit::Microsecond => A::Microsecond,
        TimeUnit::Nanosecond => A::Nanosecond,
    }
}

/// Translates an IR logical type to Arrow iteratively within [`MAX_TYPE_DEPTH`].
pub fn type_to_arrow(data: &I) -> Result<A> {
    let (_, mut types_out) = translate_to_arrow(vec![Step::EnterType(data, MAX_TYPE_DEPTH)], None)?;
    Ok(types_out.pop().expect("root type built"))
}

#[inline(never)]
fn scalar_type_to_arrow(data: &I) -> Result<A> {
    Ok(match data {
        I::Null => A::Null,
        I::Boolean => A::Boolean,
        I::Int8 => A::Int8,
        I::Int16 => A::Int16,
        I::Int32 => A::Int32,
        I::Int64 => A::Int64,
        I::UInt8 => A::UInt8,
        I::UInt16 => A::UInt16,
        I::UInt32 => A::UInt32,
        I::UInt64 => A::UInt64,
        I::Float16 => A::Float16,
        I::Float32 => A::Float32,
        I::Float64 => A::Float64,
        I::Date32 => A::Date32,
        I::Date64 => A::Date64,
        I::Binary
        | I::Geometry(BinaryLayout::Binary, _)
        | I::Geography(BinaryLayout::Binary, _) => A::Binary,
        I::LargeBinary
        | I::Geometry(BinaryLayout::LargeBinary, _)
        | I::Geography(BinaryLayout::LargeBinary, _) => A::LargeBinary,
        I::BinaryView
        | I::Geometry(BinaryLayout::BinaryView, _)
        | I::Geography(BinaryLayout::BinaryView, _) => A::BinaryView,
        I::Utf8 => A::Utf8,
        I::LargeUtf8 => A::LargeUtf8,
        I::Utf8View => A::Utf8View,
        I::Time32(unit) => A::Time32(arrow_time(*unit)),
        I::Time64(unit) => A::Time64(arrow_time(*unit)),
        I::Duration(unit) => A::Duration(arrow_time(*unit)),
        I::Timestamp(unit, timezone) => A::Timestamp(arrow_time(*unit), timezone.clone()),
        I::Interval(unit) => A::Interval(match unit {
            IntervalUnit::YearMonth => arrow_schema::IntervalUnit::YearMonth,
            IntervalUnit::DayTime => arrow_schema::IntervalUnit::DayTime,
            IntervalUnit::MonthDayNano => arrow_schema::IntervalUnit::MonthDayNano,
        }),
        I::Decimal32(precision, scale) => A::Decimal32(*precision, *scale),
        I::Decimal64(precision, scale) => A::Decimal64(*precision, *scale),
        I::Decimal128(precision, scale) => A::Decimal128(*precision, *scale),
        I::Decimal256(precision, scale) => A::Decimal256(*precision, *scale),
        I::FixedSizeBinary(width) => A::FixedSizeBinary(i32::try_from(*width).map_err(|_| {
            ParquetError::invalid_input("fixed-size binary width exceeds i32::MAX")
        })?),
        I::Uuid => A::FixedSizeBinary(16),
        _ => {
            return Err(ParquetError::nyi("unsupported IR logical type"));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::super::arrow_to_ir::{schema_from_arrow, type_from_arrow_checked};
    use super::*;

    #[test]
    fn translates_field_metadata_and_schema_shape() {
        let native_field = IrField::new("id", I::Int32, false);
        let arrow_field = field_to_arrow(&native_field).unwrap();
        let arrow = ArrowSchema::new_with_metadata(
            vec![arrow_field],
            [("source".to_owned(), "test".to_owned())],
        );
        let native = schema_from_arrow(&arrow).unwrap();
        assert_eq!(schema_to_arrow(&native).unwrap().as_ref(), &arrow);
    }

    #[test]
    fn bounds_all_recursive_type_translations() {
        let mut native = I::Int32;
        let mut arrow = A::Int32;
        for i in 0..MAX_TYPE_DEPTH {
            if i % 2 == 0 {
                native = I::Dict {
                    key: DictKey::I32,
                    value: Box::new(native),
                    ordered: false,
                };
                arrow = A::Dictionary(Box::new(A::Int32), Box::new(arrow));
            } else {
                native = I::List(Box::new(IrField::new("item", native, true)));
                arrow = A::List(Arc::new(ArrowField::new("item", arrow, true)));
            }
        }
        for error in [
            type_to_arrow(&native).unwrap_err(),
            type_from_arrow_checked(&arrow).unwrap_err(),
        ] {
            assert!(error.to_string().contains("nested deeper"), "{error}");
        }
    }
}
