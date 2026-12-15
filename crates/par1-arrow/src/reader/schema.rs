//! Translate IR field types and metadata to Arrow.

use std::sync::Arc;

use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::{IntervalUnit, IrField, IrSchema, IrType as I, TimeUnit};

use crate::schema::depth::{MAX_TYPE_DEPTH, next_depth};

/// Translates an IR schema to Arrow without touching any column data.
pub fn schema_to_arrow(schema: &IrSchema) -> Result<arrow_schema::SchemaRef> {
    let fields = schema
        .fields()
        .iter()
        .map(field_to_arrow)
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

/// Translates an IR field to Arrow.
pub fn field_to_arrow(field: &IrField) -> Result<arrow_schema::FieldRef> {
    field_to_arrow_at(field, MAX_TYPE_DEPTH)
}

fn field_to_arrow_at(field: &IrField, remaining: usize) -> Result<arrow_schema::FieldRef> {
    Ok(Arc::new(
        ArrowField::new(
            field.name(),
            type_to_arrow_at(field.data_type(), remaining)?,
            field.is_nullable(),
        )
        .with_metadata(
            field
                .metadata()
                .clone()
                .into_iter()
                .collect::<std::collections::HashMap<_, _>>(),
        )
        .with_dict_is_ordered(field.dict_is_ordered().unwrap_or_default()),
    ))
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

/// Translates an IR logical type to Arrow.
pub fn type_to_arrow(data: &I) -> Result<A> {
    type_to_arrow_at(data, MAX_TYPE_DEPTH)
}

fn type_to_arrow_at(data: &I, remaining: usize) -> Result<A> {
    let remaining = next_depth(remaining)?;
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
        I::Binary => A::Binary,
        I::LargeBinary => A::LargeBinary,
        I::BinaryView => A::BinaryView,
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
        I::FixedSizeBinary(width) => A::FixedSizeBinary(*width),
        I::Uuid => A::FixedSizeBinary(16),
        I::List(field) => A::List(field_to_arrow_at(field, remaining)?),
        I::ListView(field) => A::ListView(field_to_arrow_at(field, remaining)?),
        I::LargeList(field) => A::LargeList(field_to_arrow_at(field, remaining)?),
        I::LargeListView(field) => A::LargeListView(field_to_arrow_at(field, remaining)?),
        I::FixedSizeList(field, size) => {
            A::FixedSizeList(field_to_arrow_at(field, remaining)?, *size)
        }
        I::Map(field, sorted) => A::Map(field_to_arrow_at(field, remaining)?, *sorted),
        I::Struct(fields) => A::Struct(
            fields
                .iter()
                .map(|f| field_to_arrow_at(f, remaining))
                .collect::<Result<Vec<_>>>()?
                .into(),
        ),
        I::Dictionary(keys, values) => A::Dictionary(
            Box::new(type_to_arrow_at(keys, remaining)?),
            Box::new(type_to_arrow_at(values, remaining)?),
        ),
        I::RunEndEncoded(ends, values) => A::RunEndEncoded(
            field_to_arrow_at(ends, remaining)?,
            field_to_arrow_at(values, remaining)?,
        ),
        _ => {
            return Err(ParquetError::nyi("unsupported IR logical type"));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow_to_ir::type_from_arrow_checked;

    #[test]
    fn translates_field_metadata_and_schema_shape() {
        let native_field = IrField::new("id", I::Int32, false);
        let arrow_field = field_to_arrow(&native_field).unwrap();
        let arrow = ArrowSchema::new_with_metadata(
            vec![arrow_field],
            [("source".to_owned(), "test".to_owned())],
        );
        let native = crate::arrow_to_ir::schema_from_arrow(&arrow).unwrap();
        assert_eq!(schema_to_arrow(&native).unwrap().as_ref(), &arrow);
    }

    #[test]
    fn bounds_all_recursive_type_translations() {
        let mut native = I::Int32;
        let mut arrow = A::Int32;
        for i in 0..MAX_TYPE_DEPTH {
            match i % 3 {
                0 => {
                    native = I::Dictionary(Box::new(I::Int32), Box::new(native));
                    arrow = A::Dictionary(Box::new(A::Int32), Box::new(arrow));
                }
                1 => {
                    native = I::List(Box::new(IrField::new("item", native, true)));
                    arrow = A::List(Arc::new(ArrowField::new("item", arrow, true)));
                }
                _ => {
                    native = I::RunEndEncoded(
                        Box::new(IrField::new("ends", I::Int32, false)),
                        Box::new(IrField::new("values", native, true)),
                    );
                    arrow = A::RunEndEncoded(
                        Arc::new(ArrowField::new("ends", A::Int32, false)),
                        Arc::new(ArrowField::new("values", arrow, true)),
                    );
                }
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
