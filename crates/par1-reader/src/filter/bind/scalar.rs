//! `ScalarValue` domain binding and NULL-aware constant folding for non-float
//! column types (booleans, integers, dates, decimals, and byte arrays).

use std::cmp::Ordering;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::{LogicalType, PhysicalType, TimeUnit as FormatTimeUnit};
use par1_ir::column::Int256;
use par1_ir::geospatial::{GeospatialRef, validate_query_bbox};
use par1_ir::schema::{IntervalUnit, IrType, TimeUnit};

use super::bound::{bbox_pred_invalid, bind_bound, string_pred_invalid};
use super::float::{bind_float16, bind_float32, bind_float64};
use crate::filter::pattern::{CompiledContains, LoweredLike, compile_like};
use crate::filter::predicate::{
    BytesPredicate, Comparison, MS_PER_DAY, OrdPredicate, PhysicalPredicateKind, TypedPredicate,
    fixed_byte_width, unwrap_dictionary_value,
};
use crate::filter::{ScalarValue, ValuePredicate};
use crate::settings::{Collation, PredicateSemantics};

impl PhysicalPredicateKind {
    /// Compiles `pred` directly against a materialized column's [`IrType`]
    /// using default [`PredicateSemantics`].
    #[cfg(test)]
    pub(crate) fn compile_ir(
        data_type: &IrType,
        pred: &ValuePredicate,
        null_allowed: bool,
    ) -> Result<Self> {
        Self::compile_ir_with_semantics(data_type, pred, null_allowed, PredicateSemantics::new())
    }

    /// Compiles `pred` directly against a materialized column's [`IrType`],
    /// unwrapping dictionary wrappers and binding values against native IR
    /// storage layouts.
    pub(crate) fn compile_ir_with_semantics(
        data_type: &IrType,
        pred: &ValuePredicate,
        null_allowed: bool,
        semantics: PredicateSemantics,
    ) -> Result<Self> {
        bind_predicate(
            unwrap_dictionary_value(data_type),
            None,
            None,
            pred,
            null_allowed,
            semantics,
        )
    }
}

/// Binds a [`ValuePredicate`] to `val_ty` (with optional Parquet `physical` and
/// `logical_type` metadata for `INT32 DATE -> Date64` narrowing and geospatial
/// columns), performing `IsNull` / `IsNotNull` folding and NULL-aware constant
/// folding.
pub(crate) fn bind_predicate(
    val_ty: &IrType,
    physical: Option<PhysicalType>,
    logical_type: Option<&LogicalType>,
    predicate: &ValuePredicate,
    null_allowed: bool,
    semantics: PredicateSemantics,
) -> Result<PhysicalPredicateKind> {
    match predicate {
        ValuePredicate::IsNull => {
            return Ok(if matches!(val_ty, IrType::Null) {
                PhysicalPredicateKind::AlwaysTrue
            } else {
                PhysicalPredicateKind::IsNull
            });
        }
        ValuePredicate::IsNotNull => {
            return Ok(if null_allowed {
                PhysicalPredicateKind::AlwaysTrue
            } else if matches!(val_ty, IrType::Null) {
                PhysicalPredicateKind::AlwaysFalse
            } else {
                PhysicalPredicateKind::IsNotNull
            });
        }
        ValuePredicate::BboxIntersects(bbox) => {
            if physical.is_some_and(|p| p != PhysicalType::BYTE_ARRAY)
                || val_ty.binary_layout().is_none()
            {
                return Err(bbox_pred_invalid());
            }
            let Some(kind) = logical_type
                .and_then(GeospatialRef::from_logical_type)
                .or_else(|| val_ty.geospatial_ref())
                .map(GeospatialRef::kind)
            else {
                return Err(bbox_pred_invalid());
            };
            validate_query_bbox(bbox)?;
            return Ok(PhysicalPredicateKind::Value {
                pred: TypedPredicate::Bytes(BytesPredicate::BboxIntersects { bbox: *bbox, kind }),
                null_allowed,
            });
        }
        _ => {}
    }
    match val_ty {
        IrType::Null => Ok(if null_allowed {
            PhysicalPredicateKind::AlwaysTrue
        } else {
            PhysicalPredicateKind::AlwaysFalse
        }),
        IrType::Boolean => bind_unscaled_domain(
            predicate,
            null_allowed,
            Int256::from_i128(0),
            Int256::from_i128(1),
            &|s| {
                Ok(DecimalScalar::InRange(Int256::from_i128(i128::from(
                    scalar_as_bool(s)?,
                ))))
            },
            |p| TypedPredicate::Bool(p.map(|v| v.low != 0)),
        ),
        IrType::Int8 => bind_int(
            predicate,
            null_allowed,
            i128::from(i8::MIN),
            i128::from(i8::MAX),
            |p| TypedPredicate::Int8(p.map(|v| v.low as i8)),
        ),
        IrType::Int16 => bind_int(
            predicate,
            null_allowed,
            i128::from(i16::MIN),
            i128::from(i16::MAX),
            |p| TypedPredicate::Int16(p.map(|v| v.low as i16)),
        ),
        IrType::Int32 | IrType::Date32 | IrType::Interval(IntervalUnit::YearMonth) => bind_int(
            predicate,
            null_allowed,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            |p| TypedPredicate::Int32(p.map(|v| v.low as i32)),
        ),
        IrType::Time32(unit) => {
            let scale = time_unit_nanos(*unit);
            bind_scaled_int_domain(
                predicate,
                null_allowed,
                i128::from(i32::MIN),
                i128::from(i32::MAX),
                &|s| scalar_as_time_scaled(s, scale),
                |p| TypedPredicate::Int32(p.map(|v| v.low as i32)),
            )
        }
        IrType::Int64 | IrType::Duration(_) => bind_int(
            predicate,
            null_allowed,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            |p| TypedPredicate::Int64(p.map(|v| v.low as i64)),
        ),
        IrType::Time64(unit) => {
            let scale = time_unit_nanos(*unit);
            bind_scaled_int_domain(
                predicate,
                null_allowed,
                i128::from(i64::MIN),
                i128::from(i64::MAX),
                &|s| scalar_as_time_scaled(s, scale),
                |p| TypedPredicate::Int64(p.map(|v| v.low as i64)),
            )
        }
        IrType::Timestamp(unit, tz) => {
            let scale = time_unit_nanos(*unit);
            let col_utc = tz.as_deref().is_some_and(|s| !s.is_empty());
            bind_scaled_int_domain(
                predicate,
                null_allowed,
                i128::from(i64::MIN),
                i128::from(i64::MAX),
                &|s| scalar_as_timestamp_scaled(s, scale, col_utc),
                |p| TypedPredicate::Int64(p.map(|v| v.low as i64)),
            )
        }
        IrType::Date64 => {
            if physical == Some(PhysicalType::INT32) {
                bind_date64_from_days(predicate, null_allowed)
            } else {
                // Materialized IR or INT64-backed Date64 stores milliseconds directly.
                bind_int(
                    predicate,
                    null_allowed,
                    i128::from(i64::MIN),
                    i128::from(i64::MAX),
                    |p| TypedPredicate::Int64(p.map(|v| v.low as i64)),
                )
            }
        }
        IrType::UInt8 => bind_int(predicate, null_allowed, 0, i128::from(u8::MAX), |p| {
            TypedPredicate::UInt8(p.map(|v| v.low as u8))
        }),
        IrType::UInt16 => bind_int(predicate, null_allowed, 0, i128::from(u16::MAX), |p| {
            TypedPredicate::UInt16(p.map(|v| v.low as u16))
        }),
        IrType::UInt32 => bind_int(predicate, null_allowed, 0, i128::from(u32::MAX), |p| {
            TypedPredicate::UInt32(p.map(|v| v.low as u32))
        }),
        IrType::UInt64 => bind_int(predicate, null_allowed, 0, i128::from(u64::MAX), |p| {
            TypedPredicate::UInt64(p.map(|v| v.low as u64))
        }),
        IrType::Float16 => bind_float16(
            predicate,
            null_allowed,
            semantics.float_comparison().try_into()?,
        ),
        IrType::Float32 => bind_float32(
            predicate,
            null_allowed,
            semantics.float_comparison().try_into()?,
        ),
        IrType::Float64 => bind_float64(
            predicate,
            null_allowed,
            semantics.float_comparison().try_into()?,
        ),
        IrType::Decimal32(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::from_i128(i128::from(i32::MIN)),
            Int256::from_i128(i128::from(i32::MAX)),
            |p| TypedPredicate::Int32(p.map(|v| v.low as i32)),
        ),
        IrType::Decimal64(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::from_i128(i128::from(i64::MIN)),
            Int256::from_i128(i128::from(i64::MAX)),
            |p| TypedPredicate::Int64(p.map(|v| v.low as i64)),
        ),
        IrType::Decimal128(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::from_i128(i128::MIN),
            Int256::from_i128(i128::MAX),
            |p| TypedPredicate::Decimal128(p.map(|v| v.low.cast_signed())),
        ),
        IrType::Decimal256(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::MIN,
            Int256::MAX,
            TypedPredicate::Decimal256,
        ),
        IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View => {
            bind_bytes(predicate, null_allowed, None, Some(semantics.collation()))
        }
        IrType::Binary
        | IrType::LargeBinary
        | IrType::BinaryView
        | IrType::Geometry(..)
        | IrType::Geography(..) => bind_bytes(predicate, null_allowed, None, None),
        IrType::FixedSizeBinary(_) | IrType::Uuid => {
            bind_bytes(predicate, null_allowed, fixed_byte_width(val_ty), None)
        }
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Predicate is not supported for column type {other:?}"
        ))),
    }
}

fn scalar_as_bool(s: &ScalarValue) -> Result<bool> {
    match s {
        ScalarValue::Bool(b) => Ok(*b),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare Boolean column against scalar {other:?}"
        ))),
    }
}

/// Extracts an exact `i128` value from an integer [`ScalarValue`], or `None`
/// for non-integer variants.
#[inline]
pub(crate) fn try_scalar_as_i128(s: &ScalarValue) -> Option<i128> {
    match *s {
        ScalarValue::Int32(v) => Some(i128::from(v)),
        ScalarValue::Int64(v) => Some(i128::from(v)),
        ScalarValue::Int128(v) => Some(v),
        _ => None,
    }
}

fn scalar_as_i128(s: &ScalarValue) -> Result<i128> {
    try_scalar_as_i128(s).ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare integer/temporal column against scalar {s:?}"
        ))
    })
}

enum BoundOrd {
    Folded(PhysicalPredicateKind),
    Pred(OrdPredicate<Int256>),
}

fn time_unit_nanos(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

/// Nanoseconds per tick of a Parquet schema [`FormatTimeUnit`].
pub(crate) fn format_time_unit_nanos(unit: FormatTimeUnit) -> i128 {
    time_unit_nanos(match unit {
        FormatTimeUnit::MILLIS => TimeUnit::Millisecond,
        FormatTimeUnit::MICROS => TimeUnit::Microsecond,
        FormatTimeUnit::NANOS => TimeUnit::Nanosecond,
    })
}

/// Places a leap second at a half-nanosecond strictly between
/// `after_sec.999_999_999` and `(after_sec + 1).000_000_000`, matching
/// `scale * 2` as denominator.
#[inline]
fn leap_second_half_nanos(after_sec: i64) -> i128 {
    (i128::from(after_sec) + 1) * 2_000_000_000 - 1
}

fn check_timestamp_utc(scalar_utc: bool, col_utc: bool, s: &ScalarValue) -> Result<()> {
    if scalar_utc != col_utc {
        let expected = if col_utc {
            "UTC-adjusted timestamp"
        } else {
            "timezone-naive timestamp"
        };
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare {expected} column against scalar {s:?}"
        )));
    }
    Ok(())
}

/// Interprets `s` against a `Time` column whose tick duration is `scale`
/// nanoseconds, returning `(numerator, divisor)`.
pub(crate) fn scalar_as_time_scaled(s: &ScalarValue, scale: i128) -> Result<(i128, i128)> {
    match s {
        ScalarValue::TimeNanos(ns) => Ok((i128::from(*ns), scale)),
        ScalarValue::TimeLeapSecond { after_sec } => {
            Ok((leap_second_half_nanos(*after_sec), scale * 2))
        }
        _ => Ok((scalar_as_i128(s)?, 1)),
    }
}

/// Interprets `s` against a `Timestamp` column whose tick duration is `scale`
/// nanoseconds and UTC-adjustment flag is `col_utc`, returning `(numerator, divisor)`.
pub(crate) fn scalar_as_timestamp_scaled(
    s: &ScalarValue,
    scale: i128,
    col_utc: bool,
) -> Result<(i128, i128)> {
    match s {
        ScalarValue::TimestampNanos { nanos, utc } => {
            check_timestamp_utc(*utc, col_utc, s)?;
            Ok((*nanos, scale))
        }
        ScalarValue::TimestampLeapSecond { after_sec, utc } => {
            check_timestamp_utc(*utc, col_utc, s)?;
            Ok((leap_second_half_nanos(*after_sec), scale * 2))
        }
        _ => Ok((scalar_as_i128(s)?, 1)),
    }
}

fn finish_bound(
    bound: Result<BoundOrd>,
    null_allowed: bool,
    wrap: fn(OrdPredicate<Int256>) -> TypedPredicate,
) -> Result<PhysicalPredicateKind> {
    match bound? {
        BoundOrd::Folded(kind) => Ok(kind),
        BoundOrd::Pred(p) => Ok(PhysicalPredicateKind::Value {
            pred: wrap(p),
            null_allowed,
        }),
    }
}

/// Binds a predicate against a discrete inclusive `Int256` domain
/// `dom_min..=dom_max`, normalizing exclusive bounds to inclusive ticks and
/// folding empty or full-domain predicates with NULL awareness.
#[inline(never)]
fn bind_discrete_domain(
    predicate: &ValuePredicate,
    null_allowed: bool,
    dom_min: Int256,
    dom_max: Int256,
    exact: &dyn Fn(&ScalarValue) -> Result<Option<Int256>>,
    lower_inc: &dyn Fn(&ScalarValue, bool) -> Result<Option<Int256>>,
    upper_inc: &dyn Fn(&ScalarValue, bool) -> Result<Option<Int256>>,
) -> Result<BoundOrd> {
    match predicate {
        ValuePredicate::Eq(s) => Ok(match exact(s)? {
            Some(v) => BoundOrd::Pred(OrdPredicate::Eq(v)),
            None => BoundOrd::Folded(PhysicalPredicateKind::fold_empty(null_allowed)),
        }),
        ValuePredicate::NotEq(s) => Ok(match exact(s)? {
            Some(v) => BoundOrd::Pred(OrdPredicate::NotEq(v)),
            None => BoundOrd::Folded(PhysicalPredicateKind::fold_non_null_tautology(null_allowed)),
        }),
        ValuePredicate::Range { lower, upper } => {
            let lower_bound = lower
                .as_ref()
                .map(|(s, inc)| lower_inc(s, *inc))
                .transpose()?;
            let upper_bound = upper
                .as_ref()
                .map(|(s, inc)| upper_inc(s, *inc))
                .transpose()?;
            let lo = match lower_bound {
                None => dom_min,
                Some(Some(v)) => v,
                Some(None) => {
                    return Ok(BoundOrd::Folded(PhysicalPredicateKind::fold_empty(
                        null_allowed,
                    )));
                }
            };
            let hi = match upper_bound {
                None => dom_max,
                Some(Some(v)) => v,
                Some(None) => {
                    return Ok(BoundOrd::Folded(PhysicalPredicateKind::fold_empty(
                        null_allowed,
                    )));
                }
            };
            if lo > hi {
                Ok(BoundOrd::Folded(PhysicalPredicateKind::fold_empty(
                    null_allowed,
                )))
            } else if lo == dom_min && hi == dom_max {
                Ok(BoundOrd::Folded(
                    PhysicalPredicateKind::fold_non_null_tautology(null_allowed),
                ))
            } else if lo == hi {
                Ok(BoundOrd::Pred(OrdPredicate::Eq(lo)))
            } else {
                Ok(BoundOrd::Pred(OrdPredicate::Range {
                    lower: (lo > dom_min).then_some(lo),
                    upper: (hi < dom_max).then_some(hi),
                }))
            }
        }
        ValuePredicate::In(vs) | ValuePredicate::NotIn(vs) => {
            let negated = matches!(predicate, ValuePredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let Some(v) = exact(s)? {
                    vals.push(v);
                }
            }
            par1_ir::sort::sort(&mut vals);
            vals.dedup();
            // Fold full two-element discrete domains such as Boolean `[0, 1]`.
            if dom_min.checked_next() == Some(dom_max) && vals.len() == 2 {
                return Ok(BoundOrd::Folded(PhysicalPredicateKind::fold_no_points(
                    !negated,
                    null_allowed,
                )));
            }
            Ok(OrdPredicate::of_set(vals, negated).map_or_else(
                || BoundOrd::Folded(PhysicalPredicateKind::fold_no_points(negated, null_allowed)),
                BoundOrd::Pred,
            ))
        }
        ValuePredicate::StartsWith(_)
        | ValuePredicate::EndsWith(_)
        | ValuePredicate::Contains(_)
        | ValuePredicate::NotContains(_)
        | ValuePredicate::Like { .. } => Err(string_pred_invalid()),
        ValuePredicate::IsNull | ValuePredicate::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("Predicate variant {predicate:?}")),
    }
}

fn bind_unscaled_domain(
    predicate: &ValuePredicate,
    null_allowed: bool,
    dom_min: Int256,
    dom_max: Int256,
    read: &dyn Fn(&ScalarValue) -> Result<DecimalScalar>,
    wrap: fn(OrdPredicate<Int256>) -> TypedPredicate,
) -> Result<PhysicalPredicateKind> {
    finish_bound(
        bind_discrete_domain(
            predicate,
            null_allowed,
            dom_min,
            dom_max,
            &|s| {
                Ok(match read(s)? {
                    DecimalScalar::InRange(v) if v >= dom_min && v <= dom_max => Some(v),
                    _ => None,
                })
            },
            &|s, inc| {
                Ok(match read(s)? {
                    DecimalScalar::BelowMin => Some(dom_min),
                    DecimalScalar::AboveMax => None,
                    DecimalScalar::InRange(v) if inc => (v <= dom_max).then(|| v.max(dom_min)),
                    DecimalScalar::InRange(v) => {
                        (v < dom_max).then(|| v.checked_next().unwrap_or(Int256::MAX).max(dom_min))
                    }
                })
            },
            &|s, inc| {
                Ok(match read(s)? {
                    DecimalScalar::AboveMax => Some(dom_max),
                    DecimalScalar::BelowMin => None,
                    DecimalScalar::InRange(v) if inc => (v >= dom_min).then(|| v.min(dom_max)),
                    DecimalScalar::InRange(v) => {
                        (v > dom_min).then(|| v.checked_prev().unwrap_or(Int256::MIN).min(dom_max))
                    }
                })
            },
        ),
        null_allowed,
        wrap,
    )
}

fn bind_int(
    predicate: &ValuePredicate,
    null_allowed: bool,
    dom_min: i128,
    dom_max: i128,
    wrap: fn(OrdPredicate<Int256>) -> TypedPredicate,
) -> Result<PhysicalPredicateKind> {
    bind_unscaled_domain(
        predicate,
        null_allowed,
        Int256::from_i128(dom_min),
        Int256::from_i128(dom_max),
        &|s| {
            Ok(DecimalScalar::InRange(Int256::from_i128(scalar_as_i128(
                s,
            )?)))
        },
        wrap,
    )
}

fn bind_dec(
    predicate: &ValuePredicate,
    null_allowed: bool,
    dom_min: Int256,
    dom_max: Int256,
    wrap: fn(OrdPredicate<Int256>) -> TypedPredicate,
) -> Result<PhysicalPredicateKind> {
    bind_unscaled_domain(
        predicate,
        null_allowed,
        dom_min,
        dom_max,
        &scalar_as_decimal,
        wrap,
    )
}

/// Converts a rational literal `num / scale` (`scale >= 1`) into an integer
/// tick within `dom_min..=dom_max` only when `scale` divides `num` evenly.
pub(crate) fn exact_scaled_tick(
    num: i128,
    scale: i128,
    dom_min: i128,
    dom_max: i128,
) -> Option<i128> {
    if num.rem_euclid(scale) != 0 {
        return None;
    }
    let tick = num.div_euclid(scale);
    (tick >= dom_min && tick <= dom_max).then_some(tick)
}

/// Binds a predicate whose literals map via `extract` to `(numerator, scale)`
/// pairs (`scale >= 1`) against an integer column domain `dom_min..=dom_max`,
/// using Euclidean floor/ceiling tightening for exact semantics on sub-unit
/// literals and negative values.
fn bind_scaled_int_domain(
    predicate: &ValuePredicate,
    null_allowed: bool,
    dom_min: i128,
    dom_max: i128,
    extract: &dyn Fn(&ScalarValue) -> Result<(i128, i128)>,
    wrap: fn(OrdPredicate<Int256>) -> TypedPredicate,
) -> Result<PhysicalPredicateKind> {
    finish_bound(
        bind_discrete_domain(
            predicate,
            null_allowed,
            Int256::from_i128(dom_min),
            Int256::from_i128(dom_max),
            &|s| {
                let (num, scale) = extract(s)?;
                Ok(exact_scaled_tick(num, scale, dom_min, dom_max).map(Int256::from_i128))
            },
            // Smallest tick `d` with `d * scale >= num` (or `> num`).
            &|s, inclusive| {
                let (num, scale) = extract(s)?;
                let q = num.div_euclid(scale);
                let r = num.rem_euclid(scale);
                let lo = if !inclusive || r != 0 {
                    if q >= dom_max {
                        return Ok(None);
                    }
                    q.saturating_add(1).max(dom_min)
                } else {
                    if q > dom_max {
                        return Ok(None);
                    }
                    q.max(dom_min)
                };
                Ok(Some(Int256::from_i128(lo)))
            },
            // Largest tick `d` with `d * scale <= num` (or `< num`).
            &|s, inclusive| {
                let (num, scale) = extract(s)?;
                let q = num.div_euclid(scale);
                let r = num.rem_euclid(scale);
                let hi = if !inclusive && r == 0 {
                    if q <= dom_min {
                        return Ok(None);
                    }
                    q.saturating_sub(1).min(dom_max)
                } else {
                    if q < dom_min {
                        return Ok(None);
                    }
                    q.min(dom_max)
                };
                Ok(Some(Int256::from_i128(hi)))
            },
        ),
        null_allowed,
        wrap,
    )
}

fn bind_date64_from_days(
    predicate: &ValuePredicate,
    null_allowed: bool,
) -> Result<PhysicalPredicateKind> {
    bind_scaled_int_domain(
        predicate,
        null_allowed,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        &|s| Ok((scalar_as_i128(s)?, MS_PER_DAY)),
        |p| TypedPredicate::Date64FromDays(p.map(|v| v.low as i32)),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecimalScalar {
    BelowMin,
    InRange(Int256),
    AboveMax,
}

/// [`Int256::from_be_signed`], telling on which side a value overflows.
fn parse_be_signed_decimal(bytes: &[u8]) -> DecimalScalar {
    match Int256::from_be_signed(bytes) {
        Some(value) => DecimalScalar::InRange(value),
        // Only a value of more than 32 bytes overflows: it has a sign byte.
        None if bytes[0] & 0x80 != 0 => DecimalScalar::BelowMin,
        None => DecimalScalar::AboveMax,
    }
}

fn scalar_as_decimal(s: &ScalarValue) -> Result<DecimalScalar> {
    if let Some(v) = try_scalar_as_i128(s) {
        return Ok(DecimalScalar::InRange(Int256::from_i128(v)));
    }
    match s {
        ScalarValue::Bytes(b) => Ok(parse_be_signed_decimal(b)),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare Decimal column against scalar {other:?}"
        ))),
    }
}

fn scalar_as_bytes(s: &ScalarValue) -> Result<Bytes> {
    match s {
        ScalarValue::Bytes(b) => Ok(b.clone()),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare string/binary column against scalar {other:?}"
        ))),
    }
}

fn bind_bytes(
    predicate: &ValuePredicate,
    null_allowed: bool,
    fixed_width: Option<usize>,
    string_mode: Option<Collation>,
) -> Result<PhysicalPredicateKind> {
    // Apply the same ordering before folding bounds and sorting IN lists
    // that the decoder uses to search them. LIKE keeps its pattern semantics.
    let utf8 = string_mode.is_some();
    let fold_ascii = match string_mode {
        Some(Collation::AsciiCaseInsensitive) => true,
        Some(Collation::Binary) | None => false,
        Some(mode) => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Unsupported string comparison mode {mode:?}"
            )));
        }
    };
    let literal = |s: &ScalarValue| -> Result<Bytes> {
        let value = scalar_as_bytes(s)?;
        Ok(if fold_ascii {
            Bytes::from(value.to_ascii_lowercase())
        } else {
            value
        })
    };
    let comparison = |cmp| {
        if fold_ascii {
            BytesPredicate::AsciiCaseInsensitive(cmp)
        } else {
            BytesPredicate::Cmp(cmp)
        }
    };

    let wrap = |bp: BytesPredicate| PhysicalPredicateKind::Value {
        pred: TypedPredicate::Bytes(bp),
        null_allowed,
    };
    fn check_width(
        impossible: bool,
        negated: bool,
        null_allowed: bool,
        build: impl FnOnce() -> BytesPredicate,
    ) -> PhysicalPredicateKind {
        if impossible {
            PhysicalPredicateKind::fold_no_points(negated, null_allowed)
        } else {
            PhysicalPredicateKind::Value {
                pred: TypedPredicate::Bytes(build()),
                null_allowed,
            }
        }
    }
    match predicate {
        ValuePredicate::Eq(s) => {
            let b = literal(s)?;
            Ok(check_width(
                fixed_width.is_some_and(|w| b.len() != w),
                false,
                null_allowed,
                || comparison(Comparison::Eq(b)),
            ))
        }
        ValuePredicate::NotEq(s) => {
            let b = literal(s)?;
            Ok(check_width(
                fixed_width.is_some_and(|w| b.len() != w),
                true,
                null_allowed,
                || comparison(Comparison::NotEq(b)),
            ))
        }
        ValuePredicate::Range { lower, upper } => {
            let lo = bind_bound(lower.as_ref(), literal)?;
            let hi = bind_bound(upper.as_ref(), literal)?;
            // `< b""` is always empty for unsigned byte slices.
            if let Some((ref h, false)) = hi
                && h.is_empty()
            {
                return Ok(PhysicalPredicateKind::fold_empty(null_allowed));
            }
            if let (Some((l, l_inc)), Some((h, h_inc))) = (&lo, &hi) {
                match l.as_ref().cmp(h.as_ref()) {
                    Ordering::Greater => {
                        return Ok(PhysicalPredicateKind::fold_empty(null_allowed));
                    }
                    Ordering::Equal if !l_inc || !h_inc => {
                        return Ok(PhysicalPredicateKind::fold_empty(null_allowed));
                    }
                    Ordering::Equal => {
                        if fixed_width.is_some_and(|w| l.len() != w) {
                            return Ok(PhysicalPredicateKind::fold_empty(null_allowed));
                        }
                        return Ok(wrap(comparison(Comparison::Eq(l.clone()))));
                    }
                    Ordering::Less => {}
                }
            }
            let lo = lo.filter(|(b, inc)| !(b.is_empty() && *inc));
            if lo.is_none() && hi.is_none() {
                return Ok(PhysicalPredicateKind::fold_non_null_tautology(null_allowed));
            }
            Ok(wrap(comparison(Comparison::Range {
                lower: lo,
                upper: hi,
            })))
        }
        ValuePredicate::In(vs) | ValuePredicate::NotIn(vs) => {
            let negated = matches!(predicate, ValuePredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let b = literal(s)?;
                if fixed_width.is_none_or(|w| b.len() == w) {
                    vals.push(b);
                }
            }
            par1_ir::sort::sort(&mut vals);
            vals.dedup();
            Ok(Comparison::of_set(vals, negated).map_or_else(
                || PhysicalPredicateKind::fold_no_points(negated, null_allowed),
                |cmp| wrap(comparison(cmp)),
            ))
        }
        ValuePredicate::StartsWith(prefix) => {
            if prefix.is_empty() {
                Ok(PhysicalPredicateKind::fold_non_null_tautology(null_allowed))
            } else {
                Ok(check_width(
                    fixed_width.is_some_and(|w| prefix.len() > w),
                    false,
                    null_allowed,
                    || BytesPredicate::StartsWith(prefix.clone()),
                ))
            }
        }
        ValuePredicate::EndsWith(suffix) => {
            if suffix.is_empty() {
                Ok(PhysicalPredicateKind::fold_non_null_tautology(null_allowed))
            } else {
                Ok(check_width(
                    fixed_width.is_some_and(|w| suffix.len() > w),
                    false,
                    null_allowed,
                    || BytesPredicate::EndsWith(suffix.clone()),
                ))
            }
        }
        ValuePredicate::Contains(needle) | ValuePredicate::NotContains(needle) => {
            let negated = matches!(predicate, ValuePredicate::NotContains(_));
            if needle.is_empty() {
                Ok(PhysicalPredicateKind::fold_no_points(
                    !negated,
                    null_allowed,
                ))
            } else {
                Ok(check_width(
                    fixed_width.is_some_and(|w| needle.len() > w),
                    negated,
                    null_allowed,
                    || {
                        let compiled = CompiledContains::new(needle.clone());
                        if negated {
                            BytesPredicate::NotContains(compiled)
                        } else {
                            BytesPredicate::Contains(compiled)
                        }
                    },
                ))
            }
        }
        ValuePredicate::Like {
            pattern,
            escape,
            negated,
        } => {
            let negated = *negated;
            Ok(match compile_like(pattern, *escape, negated, utf8)? {
                LoweredLike::MatchAll => {
                    PhysicalPredicateKind::fold_no_points(!negated, null_allowed)
                }
                LoweredLike::Exact(b) => check_width(
                    fixed_width.is_some_and(|w| b.len() != w),
                    negated,
                    null_allowed,
                    || {
                        BytesPredicate::Cmp(if negated {
                            Comparison::NotEq(b)
                        } else {
                            Comparison::Eq(b)
                        })
                    },
                ),
                LoweredLike::Prefix(prefix) => {
                    debug_assert!(!negated && !prefix.is_empty());
                    check_width(
                        fixed_width.is_some_and(|w| prefix.len() > w),
                        false,
                        null_allowed,
                        || BytesPredicate::StartsWith(prefix),
                    )
                }
                LoweredLike::Suffix(suffix) => {
                    debug_assert!(!negated && !suffix.is_empty());
                    check_width(
                        fixed_width.is_some_and(|w| suffix.len() > w),
                        false,
                        null_allowed,
                        || BytesPredicate::EndsWith(suffix),
                    )
                }
                LoweredLike::Substring(compiled) => check_width(
                    fixed_width.is_some_and(|w| compiled.needle.len() > w),
                    negated,
                    null_allowed,
                    || {
                        if negated {
                            BytesPredicate::NotContains(compiled)
                        } else {
                            BytesPredicate::Contains(compiled)
                        }
                    },
                ),
                LoweredLike::General(compiled) => check_width(
                    fixed_width.is_some_and(|w| !compiled.can_match_fixed_width(w)),
                    negated,
                    null_allowed,
                    || BytesPredicate::Like(Arc::new(compiled)),
                ),
            })
        }
        ValuePredicate::IsNull | ValuePredicate::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("Predicate variant {predicate:?}")),
    }
}
