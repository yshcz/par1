//! Translate Arrow field types and metadata to IR and schema hint trees.

use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::read::{HintField, HintSchema, HintType};
use par1_ir::schema::{DictKey, IntervalUnit, IrField, IrMap, IrSchema, IrType as I, TimeUnit};

use super::depth::{MAX_TYPE_DEPTH, next_depth};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    Strict,
    Write,
}

impl Policy {
    const fn is_write(self) -> bool {
        matches!(self, Self::Write)
    }
}

/// Translates an Arrow schema to IR without touching any column data.
pub fn schema_from_arrow(schema: &ArrowSchema) -> Result<IrSchema> {
    translate_schema(schema, Policy::Strict)
}

/// Translates an Arrow schema to an [`IrSchema`] for writing Parquet files.
///
/// Unlike [`schema_from_arrow`], this enforces writer schema rules: it checks
/// nesting depth limits, unwraps `RunEndEncoded` wrappers while hoisting inner
/// value nullability and dictionary ordering onto the enclosing [`IrField`],
/// validates that map entries are two-field structs with non-nullable valid
/// map keys, and rejects union fields.
#[cfg(feature = "writer")]
pub fn write_schema_from_arrow(schema: &ArrowSchema) -> Result<IrSchema> {
    write_schema_inner(schema)
}

pub(crate) fn write_schema_inner(schema: &ArrowSchema) -> Result<IrSchema> {
    super::depth::check_depth(schema.fields().iter().map(|f| f.data_type()))?;
    let ir = translate_schema(schema, Policy::Write)?;
    for field in ir.fields() {
        par1_ir::schema::validate_map_key_type(field.data_type())?;
    }
    Ok(ir)
}

/// Translates a single Arrow field to an [`IrField`] for writing Parquet
/// files.
///
/// Checks nesting depth limits, unwraps `RunEndEncoded` wrappers while
/// hoisting inner value nullability and dictionary ordering onto the returned
/// [`IrField`], validates map entry structure and map key types, and rejects
/// union fields.
#[cfg(feature = "writer")]
pub fn write_field_from_arrow(field: &ArrowField) -> Result<IrField> {
    super::depth::check_depth([field.data_type()])?;
    let ir = translate_field(field, Policy::Write, MAX_TYPE_DEPTH)?;
    par1_ir::schema::validate_map_key_type(ir.data_type())?;
    Ok(ir)
}

/// Translates an Arrow [`DataType`](arrow_schema::DataType) to an
/// [`IrType`](par1_ir::schema::IrType) for writing Parquet files.
///
/// Unlike [`type_from_arrow_checked`], this checks nesting depth limits,
/// unwraps `RunEndEncoded` wrappers to their value type, validates map entry
/// structure and map key types, and rejects union types.
#[cfg(feature = "writer")]
pub fn write_type_from_arrow(data: &A) -> Result<I> {
    super::depth::check_depth([data])?;
    let ir = translate_type(data, Policy::Write, MAX_TYPE_DEPTH)?;
    par1_ir::schema::validate_map_key_type(&ir)?;
    Ok(ir)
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
    match translate_scalar_type(data, Policy::Strict, "") {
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
                    A::Union(..) | A::RunEndEncoded(..) => {
                        fields_out.push(make_hint_field(field, HintType::Unsupported));
                    }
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
                    A::Union(..) | A::RunEndEncoded(..) => types_out.push(HintType::Unsupported),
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

pub(crate) const fn arrow_dict_key(data: &A) -> Option<DictKey> {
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
    let mut fields = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        fields.push(translate_field(f, policy, MAX_TYPE_DEPTH)?);
    }
    Ok(IrSchema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ))
}

enum Step<'a> {
    EnterField(&'a ArrowField, usize),
    EnterType(&'a A, usize),
    BuildField {
        field: &'a ArrowField,
        nullable: bool,
        dict_is_ordered: bool,
    },
    Struct(usize),
    Wrap(WrapIr),
    Dict(DictKey),
}

enum WrapIr {
    List,
    LargeList,
    ListView,
    LargeListView,
    FixedSizeList(u32),
    Map(bool),
}

fn unwrap_write_field(
    field: &ArrowField,
    policy: Policy,
    mut rem: usize,
) -> Result<(&A, bool, Option<bool>, usize)> {
    let mut current_type = field.data_type();
    let mut nullable = field.is_nullable();
    let mut dict_is_ordered = field.dict_is_ordered();
    if policy.is_write() {
        while let A::RunEndEncoded(_, values) = current_type {
            rem = next_depth(rem)?;
            nullable |= values.is_nullable();
            if let Some(ordered) = values.dict_is_ordered() {
                dict_is_ordered = Some(ordered);
            }
            current_type = values.data_type();
        }
        let mut scan = current_type;
        let mut scan_rem = rem;
        loop {
            match scan {
                A::Dictionary(_, value) => {
                    scan_rem = next_depth(scan_rem)?;
                    scan = value;
                }
                A::RunEndEncoded(_, values) => {
                    scan_rem = next_depth(scan_rem)?;
                    nullable |= values.is_nullable();
                    scan = values.data_type();
                }
                _ => break,
            }
        }
    }
    Ok((current_type, nullable, dict_is_ordered, rem))
}

fn unwrap_write_type(mut data: &A, policy: Policy, mut rem: usize) -> Result<(&A, usize)> {
    if policy.is_write() {
        while let A::RunEndEncoded(_, values) = data {
            rem = next_depth(rem)?;
            data = values.data_type();
        }
    }
    Ok((data, rem))
}

fn enclosing_field_name<'a>(stack: &[Step<'a>]) -> &'a str {
    stack
        .iter()
        .rev()
        .find_map(|step| match step {
            Step::BuildField { field, .. } => Some(field.name().as_str()),
            _ => None,
        })
        .unwrap_or("")
}

fn run_steps(mut stack: Vec<Step<'_>>, policy: Policy) -> Result<(Vec<IrField>, Vec<I>)> {
    let mut fields_out: Vec<IrField> = Vec::new();
    let mut types_out: Vec<I> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::EnterField(field, rem) => {
                let (current_type, nullable, dict_is_ordered, rem) =
                    unwrap_write_field(field, policy, rem)?;
                stack.push(Step::BuildField {
                    field,
                    nullable,
                    dict_is_ordered: dict_is_ordered.unwrap_or(false),
                });
                stack.push(Step::EnterType(current_type, rem));
            }
            Step::EnterType(data, rem) => {
                let (data, rem) = unwrap_write_type(data, policy, rem)?;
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
                        let Ok(size) = u32::try_from(*n) else {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "fixed-size list length must be non-negative, got {n}"
                            )));
                        };
                        stack.push(Step::Wrap(WrapIr::FixedSizeList(size)));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::Map(c, sorted) => {
                        if policy.is_write() {
                            let A::Struct(entries) = c.data_type() else {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map should contain a struct field child",
                                ));
                            };
                            if entries.len() != 2 {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map entries must contain two fields",
                                ));
                            }
                        }
                        stack.push(Step::Wrap(WrapIr::Map(*sorted)));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::Dictionary(k, v) => {
                        let Some(key) = arrow_dict_key(k) else {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "dictionary key type must be an integer, got {k}"
                            )));
                        };
                        let _ = next_depth(rem)?;
                        stack.push(Step::Dict(key));
                        stack.push(Step::EnterType(v, rem));
                    }
                    A::RunEndEncoded(..) => match policy {
                        Policy::Strict => {
                            return Err(ParquetError::nyi(
                                "Arrow run-end encoded types cannot be translated to IR",
                            ));
                        }
                        Policy::Write => unreachable!("run-end wrappers unwrapped above"),
                    },
                    leaf => {
                        let field_name = if matches!(leaf, A::Union(..)) {
                            enclosing_field_name(&stack)
                        } else {
                            ""
                        };
                        types_out.push(translate_scalar_type(leaf, policy, field_name)?);
                    }
                }
            }
            Step::BuildField {
                field,
                nullable,
                dict_is_ordered,
            } => {
                let mut data_type = types_out.pop().expect("field type built");
                if let I::Dict { ordered, .. } = &mut data_type {
                    *ordered = dict_is_ordered;
                }
                fields_out.push(
                    IrField::new(field.name(), data_type, nullable)
                        .with_metadata(field.metadata().clone()),
                );
            }
            Step::Struct(count) => {
                let start = fields_out.len() - count;
                types_out.push(I::Struct(fields_out.split_off(start).into_boxed_slice()));
            }
            Step::Wrap(kind) => {
                let child = fields_out.pop().expect("child field built");
                let ty = match kind {
                    WrapIr::List => I::List(Box::new(child)),
                    WrapIr::LargeList => I::LargeList(Box::new(child)),
                    WrapIr::ListView => I::ListView(Box::new(child)),
                    WrapIr::LargeListView => I::LargeListView(Box::new(child)),
                    WrapIr::FixedSizeList(n) => I::FixedSizeList(Box::new(child), n),
                    WrapIr::Map(sorted) => {
                        let entries_name = child.name().to_owned();
                        let entries_meta = child.metadata().clone();
                        match child.data_type() {
                            I::Struct(entries) if entries.len() == 2 => I::Map(Box::new(
                                IrMap::new(
                                    entries_name,
                                    entries[0].clone(),
                                    entries[1].clone(),
                                    sorted,
                                )
                                .with_entries_meta(entries_meta),
                            )),
                            I::Struct(_) => {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map entries must contain two fields",
                                ));
                            }
                            _ => {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map should contain a struct field child",
                                ));
                            }
                        }
                    }
                };
                types_out.push(ty);
            }
            Step::Dict(key) => {
                let value = Box::new(types_out.pop().expect("dict value type built"));
                types_out.push(I::Dict {
                    key,
                    value,
                    ordered: false,
                });
            }
        }
    }
    Ok((fields_out, types_out))
}

fn translate_field(root: &ArrowField, policy: Policy, max_depth: usize) -> Result<IrField> {
    let (mut fields_out, _) = run_steps(vec![Step::EnterField(root, max_depth)], policy)?;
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

fn translate_type(data: &A, policy: Policy, max_depth: usize) -> Result<I> {
    let (_, mut types_out) = run_steps(vec![Step::EnterType(data, max_depth)], policy)?;
    Ok(types_out.pop().expect("root type built"))
}

fn translate_scalar_type(data: &A, policy: Policy, field_name: &str) -> Result<I> {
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
        A::FixedSizeBinary(width) => {
            let Ok(width) = u32::try_from(*width) else {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "fixed-size binary width must be non-negative, got {width}"
                )));
            };
            I::FixedSizeBinary(width)
        }
        A::Union(..) => match policy {
            Policy::Write => {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Parquet does not support writing the union field '{field_name}' (ARROW-8817)"
                )));
            }
            Policy::Strict => {
                return Err(ParquetError::nyi(
                    "Arrow union types cannot be translated to IR",
                ));
            }
        },
        _ => {
            return Err(ParquetError::nyi(
                "Arrow type cannot be translated to a scalar IR type",
            ));
        }
    })
}
