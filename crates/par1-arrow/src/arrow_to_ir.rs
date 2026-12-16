//! Translate Arrow field types and metadata to IR and schema hint trees.

use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::read::{HintField, HintSchema, HintType};
use par1_ir::schema::{DictKey, IntervalUnit, IrField, IrSchema, IrType as I, TimeUnit};

use crate::schema::depth::{MAX_TYPE_DEPTH, next_depth};

#[derive(Clone, Copy)]
enum Policy {
    Strict,
    Hint,
}

/// Translates an Arrow schema to IR without touching any column data.
pub fn schema_from_arrow(schema: &ArrowSchema) -> Result<IrSchema> {
    translate_schema(schema, Policy::Strict)
}

/// Translates a schema hint, leaving unsupported annotations unspecified.
pub fn schema_hint(schema: &ArrowSchema) -> Result<IrSchema> {
    translate_schema(schema, Policy::Hint)
}

/// Translates an embedded Arrow schema into a [`HintSchema`], isolating
/// unsupported Arrow types (such as unions) behind [`HintType::Unsupported`]
/// so sibling hints stay active.
pub fn hint_schema_from_arrow(schema: &ArrowSchema) -> Result<HintSchema> {
    let fields = schema
        .fields()
        .iter()
        .map(|f| translate_hint_field(f))
        .collect::<Result<_>>()?;
    Ok(HintSchema {
        fields,
        metadata: schema.metadata().clone().into_iter().collect(),
    })
}

#[inline(never)]
fn translate_hint_leaf(data: &A) -> HintType {
    match translate_type(data, Policy::Strict, 2) {
        Ok(ir) => HintType::Ir(ir),
        Err(_) => HintType::Unsupported,
    }
}

fn translate_hint_field(root: &ArrowField) -> Result<HintField> {
    enum Frame<'a> {
        Enter(&'a ArrowField, usize),
        Struct(&'a ArrowField, usize),
        Wrap(&'a ArrowField, WrapKind),
        Dict {
            field: Option<&'a ArrowField>,
            key: Option<DictKey>,
        },
        EnterType(&'a A, usize),
    }
    enum WrapKind {
        List,
        LargeList,
        ListView,
        LargeListView,
        FixedSizeList(i32),
        Map(bool),
    }
    let mut stack = vec![Frame::Enter(root, MAX_TYPE_DEPTH)];
    let mut fields_out: Vec<HintField> = Vec::new();
    let mut types_out: Vec<HintType> = Vec::new();

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(field, rem) => {
                let rem = next_depth(rem)?;
                match field.data_type() {
                    A::Struct(children) => {
                        stack.push(Frame::Struct(field, children.len()));
                        for child in children.iter().rev() {
                            stack.push(Frame::Enter(child, rem));
                        }
                    }
                    A::List(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::List));
                        stack.push(Frame::Enter(c, rem));
                    }
                    A::LargeList(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::LargeList));
                        stack.push(Frame::Enter(c, rem));
                    }
                    A::ListView(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::ListView));
                        stack.push(Frame::Enter(c, rem));
                    }
                    A::LargeListView(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::LargeListView));
                        stack.push(Frame::Enter(c, rem));
                    }
                    A::FixedSizeList(c, n) => {
                        stack.push(Frame::Wrap(field, WrapKind::FixedSizeList(*n)));
                        stack.push(Frame::Enter(c, rem));
                    }
                    A::Map(c, sorted) => {
                        stack.push(Frame::Wrap(field, WrapKind::Map(*sorted)));
                        stack.push(Frame::Enter(c, rem));
                    }
                    A::Dictionary(k, v) => {
                        stack.push(Frame::Dict {
                            field: Some(field),
                            key: arrow_dict_key(k),
                        });
                        stack.push(Frame::EnterType(v, rem));
                    }
                    A::Union(..) => fields_out.push(make_hint_field(field, HintType::Unsupported)),
                    other => fields_out.push(make_hint_field(field, translate_hint_leaf(other))),
                }
            }
            Frame::EnterType(data, rem) => {
                let rem = next_depth(rem)?;
                match data {
                    A::Dictionary(k, v) => {
                        stack.push(Frame::Dict {
                            field: None,
                            key: arrow_dict_key(k),
                        });
                        stack.push(Frame::EnterType(v, rem));
                    }
                    A::Union(..) => types_out.push(HintType::Unsupported),
                    other => types_out.push(translate_hint_leaf(other)),
                }
            }
            Frame::Struct(field, count) => {
                let start = fields_out.len() - count;
                let children = fields_out.split_off(start);
                fields_out.push(make_hint_field(field, HintType::Struct(children)));
            }
            Frame::Wrap(field, kind) => {
                let child = Box::new(fields_out.pop().expect("child field built"));
                let dt = match kind {
                    WrapKind::List => HintType::List(child),
                    WrapKind::LargeList => HintType::LargeList(child),
                    WrapKind::ListView => HintType::ListView(child),
                    WrapKind::LargeListView => HintType::LargeListView(child),
                    WrapKind::FixedSizeList(n) => HintType::FixedSizeList(child, n),
                    WrapKind::Map(sorted) => HintType::Map(child, sorted),
                };
                fields_out.push(make_hint_field(field, dt));
            }
            Frame::Dict { field, key } => {
                let value = Box::new(types_out.pop().expect("dict value built"));
                let dt = HintType::Dict { key, value };
                match field {
                    Some(f) => fields_out.push(make_hint_field(f, dt)),
                    None => types_out.push(dt),
                }
            }
        }
    }
    Ok(fields_out.pop().expect("root field built"))
}

fn make_hint_field(field: &ArrowField, data_type: HintType) -> HintField {
    HintField {
        name: field.name().clone(),
        data_type,
        dict_is_ordered: field.dict_is_ordered(),
        metadata: field.metadata().clone().into_iter().collect(),
    }
}

const fn arrow_dict_key(data: &A) -> Option<DictKey> {
    match data {
        A::Int8 => Some(DictKey::I8),
        A::Int16 => Some(DictKey::I16),
        A::Int32 => Some(DictKey::I32),
        A::Int64 => Some(DictKey::I64),
        A::UInt8 => Some(DictKey::U8),
        A::UInt16 => Some(DictKey::U16),
        A::UInt32 => Some(DictKey::U32),
        A::UInt64 => Some(DictKey::U64),
        _ => None,
    }
}

fn translate_schema(schema: &ArrowSchema, policy: Policy) -> Result<IrSchema> {
    let fields = schema
        .fields()
        .iter()
        .map(|f| translate_field(f, policy, MAX_TYPE_DEPTH))
        .collect::<Result<_>>()?;
    Ok(IrSchema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ))
}

/// Translates an Arrow field to IR.
#[cfg(feature = "writer")]
pub fn field_from_arrow(field: &ArrowField) -> Result<IrField> {
    translate_field(field, Policy::Strict, MAX_TYPE_DEPTH)
}

fn translate_field(root: &ArrowField, policy: Policy, max_depth: usize) -> Result<IrField> {
    enum Step<'a> {
        EnterField(&'a ArrowField, usize),
        EnterType(&'a A, usize),
        BuildField(&'a ArrowField),
        Struct(usize),
        Wrap(WrapIr),
        Dict,
        RunEnd,
    }
    enum WrapIr {
        List,
        LargeList,
        ListView,
        LargeListView,
        FixedSizeList(i32),
        Map(bool),
    }
    let mut stack = vec![Step::EnterField(root, max_depth)];
    let mut fields_out: Vec<IrField> = Vec::new();
    let mut types_out: Vec<I> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::EnterField(field, rem) => {
                stack.push(Step::BuildField(field));
                stack.push(Step::EnterType(field.data_type(), rem));
            }
            Step::EnterType(data, rem) => {
                let rem = next_depth(rem)?;
                match data {
                    A::Struct(children) => {
                        stack.push(Step::Struct(children.len()));
                        for child in children.iter().rev() {
                            stack.push(Step::EnterField(child, rem));
                        }
                    }
                    A::List(c) => {
                        stack.push(Step::Wrap(WrapIr::List));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::LargeList(c) => {
                        stack.push(Step::Wrap(WrapIr::LargeList));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::ListView(c) => {
                        stack.push(Step::Wrap(WrapIr::ListView));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::LargeListView(c) => {
                        stack.push(Step::Wrap(WrapIr::LargeListView));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::FixedSizeList(c, n) => {
                        stack.push(Step::Wrap(WrapIr::FixedSizeList(*n)));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::Map(c, sorted) => {
                        stack.push(Step::Wrap(WrapIr::Map(*sorted)));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::Dictionary(k, v) => {
                        stack.push(Step::Dict);
                        stack.push(Step::EnterType(v, rem));
                        stack.push(Step::EnterType(k, rem));
                    }
                    A::RunEndEncoded(ends, values) => {
                        stack.push(Step::RunEnd);
                        stack.push(Step::EnterField(values, rem));
                        stack.push(Step::EnterField(ends, rem));
                    }
                    leaf => types_out.push(translate_type(leaf, policy, 1)?),
                }
            }
            Step::BuildField(field) => {
                let data_type = types_out.pop().expect("field type built");
                fields_out.push(
                    IrField::new(field.name(), data_type, field.is_nullable())
                        .with_metadata(field.metadata().clone())
                        .with_dict_is_ordered(field.dict_is_ordered().unwrap_or_default()),
                );
            }
            Step::Struct(count) => {
                let start = fields_out.len() - count;
                types_out.push(I::Struct(fields_out.split_off(start)));
            }
            Step::Wrap(kind) => {
                let child = Box::new(fields_out.pop().expect("child field built"));
                types_out.push(match kind {
                    WrapIr::List => I::List(child),
                    WrapIr::LargeList => I::LargeList(child),
                    WrapIr::ListView => I::ListView(child),
                    WrapIr::LargeListView => I::LargeListView(child),
                    WrapIr::FixedSizeList(n) => I::FixedSizeList(child, n),
                    WrapIr::Map(sorted) => I::Map(child, sorted),
                });
            }
            Step::Dict => {
                let values = Box::new(types_out.pop().expect("dict value type built"));
                let keys = Box::new(types_out.pop().expect("dict key type built"));
                types_out.push(I::Dictionary(keys, values));
            }
            Step::RunEnd => {
                let values = Box::new(fields_out.pop().expect("run values built"));
                let ends = Box::new(fields_out.pop().expect("run ends built"));
                types_out.push(I::RunEndEncoded(ends, values));
            }
        }
    }
    Ok(fields_out.pop().expect("root field built"))
}

pub(crate) fn ir_time(unit: arrow_schema::TimeUnit) -> TimeUnit {
    match unit {
        arrow_schema::TimeUnit::Second => TimeUnit::Second,
        arrow_schema::TimeUnit::Millisecond => TimeUnit::Millisecond,
        arrow_schema::TimeUnit::Microsecond => TimeUnit::Microsecond,
        arrow_schema::TimeUnit::Nanosecond => TimeUnit::Nanosecond,
    }
}

/// Translates an Arrow logical type to IR.
pub fn type_from_arrow_checked(data: &A) -> Result<I> {
    translate_type(data, Policy::Strict, MAX_TYPE_DEPTH)
}

fn translate_type(data: &A, policy: Policy, remaining: usize) -> Result<I> {
    let remaining = next_depth(remaining)?;
    let child = |field| translate_field(field, policy, remaining).map(Box::new);
    Ok(match data {
        A::Null => I::Null,
        A::Boolean => I::Boolean,
        A::Int8 => I::Int8,
        A::Int16 => I::Int16,
        A::Int32 => I::Int32,
        A::Int64 => I::Int64,
        A::UInt8 => I::UInt8,
        A::UInt16 => I::UInt16,
        A::UInt32 => I::UInt32,
        A::UInt64 => I::UInt64,
        A::Float16 => I::Float16,
        A::Float32 => I::Float32,
        A::Float64 => I::Float64,
        A::Date32 => I::Date32,
        A::Date64 => I::Date64,
        A::Binary => I::Binary,
        A::LargeBinary => I::LargeBinary,
        A::BinaryView => I::BinaryView,
        A::Utf8 => I::Utf8,
        A::LargeUtf8 => I::LargeUtf8,
        A::Utf8View => I::Utf8View,
        A::Time32(unit) => I::Time32(ir_time(*unit)),
        A::Time64(unit) => I::Time64(ir_time(*unit)),
        A::Duration(unit) => I::Duration(ir_time(*unit)),
        A::Timestamp(unit, timezone) => I::Timestamp(ir_time(*unit), timezone.clone()),
        A::Interval(unit) => I::Interval(match unit {
            arrow_schema::IntervalUnit::YearMonth => IntervalUnit::YearMonth,
            arrow_schema::IntervalUnit::DayTime => IntervalUnit::DayTime,
            arrow_schema::IntervalUnit::MonthDayNano => IntervalUnit::MonthDayNano,
        }),
        A::Decimal32(precision, scale) => I::Decimal32(*precision, *scale),
        A::Decimal64(precision, scale) => I::Decimal64(*precision, *scale),
        A::Decimal128(precision, scale) => I::Decimal128(*precision, *scale),
        A::Decimal256(precision, scale) => I::Decimal256(*precision, *scale),
        A::FixedSizeBinary(width) => I::FixedSizeBinary(*width),
        A::List(field) => I::List(child(field)?),
        A::ListView(field) => I::ListView(child(field)?),
        A::LargeList(field) => I::LargeList(child(field)?),
        A::LargeListView(field) => I::LargeListView(child(field)?),
        A::FixedSizeList(field, size) => I::FixedSizeList(child(field)?, *size),
        A::Map(field, sorted) => I::Map(child(field)?, *sorted),
        A::Struct(fields) => I::Struct(
            fields
                .iter()
                .map(|f| translate_field(f, policy, remaining))
                .collect::<Result<_>>()?,
        ),
        A::Dictionary(keys, values) => I::Dictionary(
            Box::new(translate_type(keys, policy, remaining)?),
            Box::new(translate_type(values, policy, remaining)?),
        ),
        A::RunEndEncoded(ends, values) => I::RunEndEncoded(child(ends)?, child(values)?),
        A::Union(..) => match policy {
            Policy::Hint => I::Null,
            Policy::Strict => {
                return Err(ParquetError::nyi(
                    "Arrow union types cannot be translated to IR",
                ));
            }
        },
    })
}
