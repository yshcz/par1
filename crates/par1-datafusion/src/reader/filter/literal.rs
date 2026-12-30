//! Literal values for reader predicates. The target column gives a literal
//! its meaning. For example, a `Date64` literal counts milliseconds even when
//! the Parquet column stores days.

use std::sync::Arc;

use arrow_buffer::i256;
use arrow_schema::{DataType, IntervalUnit};
use bytes::Bytes;
use datafusion_common::ScalarValue as DfScalarValue;
use datafusion_physical_expr::expressions::Literal;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
pub(super) use par1_arrow::reader::ScalarValue as PredicateLiteral;

use crate::reader::schema::unwrap_dictionary_type;

/// Converts a non-null DataFusion [`DfScalarValue`] to a [`PredicateLiteral`] aligned
/// with `target_type`.
///
/// Returns `None` for SQL `NULL`, unsupported scalar types, or values whose
/// scale/unit/timezone cannot be represented losslessly against `target_type`.
/// Callers must handle SQL three-valued `NULL` logic explicitly before calling
/// this function.
pub(super) fn to_predicate_literal(
    scalar: &DfScalarValue,
    target_type: &DataType,
) -> Option<PredicateLiteral> {
    let target_type = unwrap_dictionary_type(target_type);
    match scalar {
        DfScalarValue::Dictionary(_, inner) => to_predicate_literal(inner, target_type),

        DfScalarValue::Boolean(Some(b)) if matches!(target_type, DataType::Boolean) => {
            Some(PredicateLiteral::Bool(*b))
        }

        DfScalarValue::Int8(Some(v)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int32(i32::from(*v)))
        }
        DfScalarValue::Int16(Some(v)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int32(i32::from(*v)))
        }
        DfScalarValue::Int32(Some(v)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int32(*v))
        }
        DfScalarValue::Int64(Some(v)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int64(*v))
        }
        DfScalarValue::UInt8(Some(v)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int32(i32::from(*v)))
        }
        DfScalarValue::UInt16(Some(v)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int32(i32::from(*v)))
        }
        DfScalarValue::UInt32(Some(v)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int64(i64::from(*v)))
        }
        DfScalarValue::UInt64(Some(u)) if is_int_target(target_type) => {
            Some(PredicateLiteral::Int128(i128::from(*u)))
        }

        DfScalarValue::Float16(Some(v)) if matches!(target_type, DataType::Float16) => Some(
            PredicateLiteral::Bytes(Bytes::copy_from_slice(&v.to_le_bytes())),
        ),
        DfScalarValue::Float32(Some(v)) if matches!(target_type, DataType::Float32) => {
            Some(PredicateLiteral::Float32(*v))
        }
        DfScalarValue::Float32(Some(v))
            if matches!(target_type, DataType::Float16) && !v.is_nan() =>
        {
            Some(PredicateLiteral::Float32(*v))
        }
        DfScalarValue::Float64(Some(v)) if matches!(target_type, DataType::Float64) => {
            Some(PredicateLiteral::Float64(*v))
        }
        DfScalarValue::Float64(Some(v))
            if matches!(target_type, DataType::Float16 | DataType::Float32) && !v.is_nan() =>
        {
            Some(PredicateLiteral::Float64(*v))
        }

        DfScalarValue::Date32(Some(days)) if matches!(target_type, DataType::Date32) => {
            Some(PredicateLiteral::Int32(*days))
        }
        DfScalarValue::Date64(Some(ms)) if matches!(target_type, DataType::Date64) => {
            Some(PredicateLiteral::Int64(*ms))
        }
        DfScalarValue::IntervalYearMonth(Some(v))
            if matches!(target_type, DataType::Interval(IntervalUnit::YearMonth)) =>
        {
            Some(PredicateLiteral::Int32(*v))
        }

        DfScalarValue::DurationSecond(Some(v))
        | DfScalarValue::DurationMillisecond(Some(v))
        | DfScalarValue::DurationMicrosecond(Some(v))
        | DfScalarValue::DurationNanosecond(Some(v))
            if scalar.data_type() == *target_type =>
        {
            Some(PredicateLiteral::Int64(*v))
        }

        DfScalarValue::Time32Second(Some(v))
            if matches!(target_type, DataType::Time32(_) | DataType::Time64(_)) =>
        {
            i64::from(*v)
                .checked_mul(1_000_000_000)
                .map(PredicateLiteral::TimeNanos)
        }
        DfScalarValue::Time32Millisecond(Some(v))
            if matches!(target_type, DataType::Time32(_) | DataType::Time64(_)) =>
        {
            i64::from(*v)
                .checked_mul(1_000_000)
                .map(PredicateLiteral::TimeNanos)
        }
        DfScalarValue::Time64Microsecond(Some(v))
            if matches!(target_type, DataType::Time32(_) | DataType::Time64(_)) =>
        {
            v.checked_mul(1_000).map(PredicateLiteral::TimeNanos)
        }
        DfScalarValue::Time64Nanosecond(Some(v))
            if matches!(target_type, DataType::Time32(_) | DataType::Time64(_)) =>
        {
            Some(PredicateLiteral::TimeNanos(*v))
        }

        DfScalarValue::TimestampSecond(Some(v), tz) => {
            timestamp_literal(*v, 1_000_000_000, tz.as_deref(), target_type)
        }
        DfScalarValue::TimestampMillisecond(Some(v), tz) => {
            timestamp_literal(*v, 1_000_000, tz.as_deref(), target_type)
        }
        DfScalarValue::TimestampMicrosecond(Some(v), tz) => {
            timestamp_literal(*v, 1_000, tz.as_deref(), target_type)
        }
        DfScalarValue::TimestampNanosecond(Some(v), tz) => {
            timestamp_literal(*v, 1, tz.as_deref(), target_type)
        }

        DfScalarValue::Decimal32(Some(v), _, s) => {
            decimal_i128_literal(i128::from(*v), *s, target_type)
        }
        DfScalarValue::Decimal64(Some(v), _, s) => {
            decimal_i128_literal(i128::from(*v), *s, target_type)
        }
        DfScalarValue::Decimal128(Some(v), _, s) => decimal_i128_literal(*v, *s, target_type),
        DfScalarValue::Decimal256(Some(v), _, s) => decimal_i256_literal(*v, *s, target_type),

        DfScalarValue::Utf8(Some(s))
        | DfScalarValue::LargeUtf8(Some(s))
        | DfScalarValue::Utf8View(Some(s))
            if is_string_target(target_type) =>
        {
            Some(PredicateLiteral::Bytes(Bytes::copy_from_slice(
                s.as_bytes(),
            )))
        }

        DfScalarValue::Binary(Some(b))
        | DfScalarValue::LargeBinary(Some(b))
        | DfScalarValue::BinaryView(Some(b))
        | DfScalarValue::FixedSizeBinary(_, Some(b))
            if is_binary_target(target_type) =>
        {
            Some(PredicateLiteral::Bytes(Bytes::copy_from_slice(b)))
        }

        _ => None,
    }
}

fn is_int_target(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    )
}

fn is_string_target(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

fn is_binary_target(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

fn timestamp_literal(
    value: i64,
    scale_nanos: i128,
    tz: Option<&str>,
    target_type: &DataType,
) -> Option<PredicateLiteral> {
    let DataType::Timestamp(_, col_tz) = target_type else {
        return None;
    };

    let lit_utc = tz.is_some_and(|s| !s.is_empty());
    let col_utc = col_tz.as_deref().is_some_and(|s| !s.is_empty());
    if lit_utc != col_utc {
        return None;
    }

    let nanos = i128::from(value).checked_mul(scale_nanos)?;
    Some(PredicateLiteral::TimestampNanos {
        nanos,
        utc: lit_utc,
    })
}

fn target_decimal_scale(target_type: &DataType) -> Option<i8> {
    match target_type {
        DataType::Decimal32(_, s)
        | DataType::Decimal64(_, s)
        | DataType::Decimal128(_, s)
        | DataType::Decimal256(_, s) => Some(*s),
        _ => None,
    }
}

fn decimal_i128_literal(
    value: i128,
    lit_scale: i8,
    target_type: &DataType,
) -> Option<PredicateLiteral> {
    let col_scale = target_decimal_scale(target_type)?;
    let rescaled = rescale_i128_exact(value, lit_scale, col_scale)?;
    match target_type {
        DataType::Decimal32(_, _) => i32::try_from(rescaled)
            .ok()
            .map(PredicateLiteral::Int32)
            .or(Some(PredicateLiteral::Int128(rescaled))),
        DataType::Decimal64(_, _) => i64::try_from(rescaled)
            .ok()
            .map(PredicateLiteral::Int64)
            .or(Some(PredicateLiteral::Int128(rescaled))),
        DataType::Decimal128(_, _) => Some(PredicateLiteral::Int128(rescaled)),
        DataType::Decimal256(_, _) => {
            let wide = i256::from_i128(rescaled);
            Some(PredicateLiteral::Bytes(Bytes::copy_from_slice(
                &wide.to_be_bytes(),
            )))
        }
        _ => None,
    }
}

fn decimal_i256_literal(
    value: i256,
    lit_scale: i8,
    target_type: &DataType,
) -> Option<PredicateLiteral> {
    let col_scale = target_decimal_scale(target_type)?;
    let rescaled = rescale_i256_exact(value, lit_scale, col_scale)?;
    match target_type {
        DataType::Decimal256(_, _) => Some(PredicateLiteral::Bytes(Bytes::copy_from_slice(
            &rescaled.to_be_bytes(),
        ))),
        DataType::Decimal32(_, _) | DataType::Decimal64(_, _) | DataType::Decimal128(_, _) => {
            let narrow = rescaled.to_i128()?;
            Some(PredicateLiteral::Int128(narrow))
        }
        _ => None,
    }
}

/// Rescales `value` from `lit_scale` to `col_scale` only when the conversion
/// is exact and does not overflow `i128`.
fn rescale_i128_exact(value: i128, lit_scale: i8, col_scale: i8) -> Option<i128> {
    let diff = i16::from(col_scale) - i16::from(lit_scale);
    if diff == 0 {
        return Some(value);
    }

    if diff > 0 {
        let factor = 10_i128.checked_pow(u32::try_from(diff).ok()?)?;
        value.checked_mul(factor)
    } else {
        let factor = 10_i128.checked_pow(u32::try_from(-diff).ok()?)?;
        (value % factor == 0).then(|| value / factor)
    }
}

/// Rescales `value` from `lit_scale` to `col_scale` only when the conversion
/// is exact and does not overflow `i256`.
fn rescale_i256_exact(value: i256, lit_scale: i8, col_scale: i8) -> Option<i256> {
    let diff = i16::from(col_scale) - i16::from(lit_scale);
    if diff == 0 {
        return Some(value);
    }

    let ten = i256::from_i128(10);
    let mut acc = value;
    if diff > 0 {
        for _ in 0..diff {
            acc = acc.checked_mul(ten)?;
        }
    } else {
        for _ in 0..(-diff) {
            if acc.checked_rem(ten)? != i256::ZERO {
                return None;
            }

            acc = acc.checked_div(ten)?;
        }
    }

    Some(acc)
}

/// The non-NULL literal items of an `IN` list converted to `target_type`, and
/// whether any item is NULL; `None` if an item is not a convertible literal.
pub(super) fn in_list_literals(
    items: &[Arc<dyn PhysicalExpr>],
    target_type: &DataType,
) -> Option<(Vec<PredicateLiteral>, bool)> {
    let mut has_null = false;
    let mut vals = Vec::with_capacity(items.len());
    for item in items {
        let lit = item.downcast_ref::<Literal>()?.value();
        if lit.is_null() {
            has_null = true;
        } else {
            vals.push(to_predicate_literal(lit, target_type)?);
        }
    }
    Some((vals, has_null))
}

pub(super) fn extract_utf8_scalar(scalar: &DfScalarValue) -> Option<&str> {
    match scalar {
        DfScalarValue::Utf8(Some(s))
        | DfScalarValue::LargeUtf8(Some(s))
        | DfScalarValue::Utf8View(Some(s)) => Some(s.as_str()),
        DfScalarValue::Dictionary(_, inner) => extract_utf8_scalar(inner),
        _ => None,
    }
}
