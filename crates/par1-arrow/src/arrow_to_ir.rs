//! Translate Arrow field types and metadata to IR.

use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::{IntervalUnit, IrField, IrSchema, IrType as I, TimeUnit};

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

fn translate_field(field: &ArrowField, policy: Policy, remaining: usize) -> Result<IrField> {
    Ok(IrField::new(
        field.name(),
        translate_type(field.data_type(), policy, remaining)?,
        field.is_nullable(),
    )
    .with_metadata(field.metadata().clone())
    .with_dict_is_ordered(field.dict_is_ordered().unwrap_or_default()))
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
