//! `ScalarValue` domain binding and NULL-aware constant folding for non-float
//! column types (booleans, integers, dates, decimals, and byte arrays).

use std::cmp::Ordering;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::PhysicalType;
use par1_ir::column::Int256;
use par1_ir::schema::{IntervalUnit, IrType, TimeUnit};

use super::super::pattern::{CompiledContains, LoweredLike, compile_like};
use super::super::{ColumnPred, ScalarValue};
use super::bind_float::{bind_float16, bind_float32, bind_float64};
use super::{BytesPred, MS_PER_DAY, OrdPred, TypedPred};

#[inline]
pub(super) fn null_fold_empty(null_allowed: bool) -> TypedPred {
    if null_allowed {
        TypedPred::IsNull
    } else {
        TypedPred::AlwaysFalse
    }
}

#[inline]
pub(super) fn null_fold_non_null_tautology(null_allowed: bool) -> TypedPred {
    if null_allowed {
        TypedPred::AlwaysTrue
    } else {
        TypedPred::IsNotNull
    }
}

/// The fold of an `IN`, or of a `NOT IN` when `negated`, none of whose values
/// the column can hold: no non-NULL row passes the first, and all pass the
/// second.
#[inline]
pub(super) fn null_fold_no_points(negated: bool, null_allowed: bool) -> TypedPred {
    if negated {
        null_fold_non_null_tautology(null_allowed)
    } else {
        null_fold_empty(null_allowed)
    }
}

#[cold]
#[inline(never)]
pub(super) fn string_pred_invalid() -> ParquetError {
    ParquetError::invalid_input(
        "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns",
    )
}

/// A bound of a [`ColumnPred::Range`] with its scalar read by `scalar`.
pub(super) fn bind_bound<T>(
    bound: Option<&(ScalarValue, bool)>,
    scalar: impl Fn(&ScalarValue) -> Result<T>,
) -> Result<Option<(T, bool)>> {
    bound
        .map(|(value, inclusive)| Ok((scalar(value)?, *inclusive)))
        .transpose()
}

/// Binds a non-`IsNull`/non-`IsNotNull` [`ColumnPred`] to `val_ty` and
/// `physical`.
pub(super) fn bind_predicate(
    val_ty: &IrType,
    physical: PhysicalType,
    predicate: &ColumnPred,
    null_allowed: bool,
) -> Result<TypedPred> {
    match val_ty {
        IrType::Null => Ok(if null_allowed {
            TypedPred::AlwaysTrue
        } else {
            TypedPred::AlwaysFalse
        }),
        IrType::Boolean => bind_bool(predicate, null_allowed),
        IrType::Int8 => bind_int(
            predicate,
            null_allowed,
            i128::from(i8::MIN),
            i128::from(i8::MAX),
            |p| TypedPred::Int8(p.map(|v| v.low as i8)),
        ),
        IrType::Int16 => bind_int(
            predicate,
            null_allowed,
            i128::from(i16::MIN),
            i128::from(i16::MAX),
            |p| TypedPred::Int16(p.map(|v| v.low as i16)),
        ),
        IrType::Int32 | IrType::Date32 | IrType::Interval(IntervalUnit::YearMonth) => bind_int(
            predicate,
            null_allowed,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            |p| TypedPred::Int32(p.map(|v| v.low as i32)),
        ),
        IrType::Time32(unit) => {
            let scale = time_unit_nanos(*unit);
            bind_scaled_int_domain(
                predicate,
                null_allowed,
                i128::from(i32::MIN),
                i128::from(i32::MAX),
                &|s| scalar_as_time_scaled(s, scale),
                |p| TypedPred::Int32(p.map(|v| v.low as i32)),
            )
        }
        IrType::Int64 | IrType::Duration(_) => bind_int(
            predicate,
            null_allowed,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            |p| TypedPred::Int64(p.map(|v| v.low as i64)),
        ),
        IrType::Time64(unit) => {
            let scale = time_unit_nanos(*unit);
            bind_scaled_int_domain(
                predicate,
                null_allowed,
                i128::from(i64::MIN),
                i128::from(i64::MAX),
                &|s| scalar_as_time_scaled(s, scale),
                |p| TypedPred::Int64(p.map(|v| v.low as i64)),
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
                |p| TypedPred::Int64(p.map(|v| v.low as i64)),
            )
        }
        IrType::Date64 => {
            if physical == PhysicalType::INT32 {
                bind_date64_from_days(predicate, null_allowed)
            } else {
                // INT64 -> Date64 is an identity mapping in milliseconds.
                bind_int(
                    predicate,
                    null_allowed,
                    i128::from(i64::MIN),
                    i128::from(i64::MAX),
                    |p| TypedPred::Int64(p.map(|v| v.low as i64)),
                )
            }
        }
        IrType::UInt8 => bind_int(predicate, null_allowed, 0, i128::from(u8::MAX), |p| {
            TypedPred::UInt8(p.map(|v| v.low as u8))
        }),
        IrType::UInt16 => bind_int(predicate, null_allowed, 0, i128::from(u16::MAX), |p| {
            TypedPred::UInt16(p.map(|v| v.low as u16))
        }),
        IrType::UInt32 => bind_int(predicate, null_allowed, 0, i128::from(u32::MAX), |p| {
            TypedPred::UInt32(p.map(|v| v.low as u32))
        }),
        IrType::UInt64 => bind_int(predicate, null_allowed, 0, i128::from(u64::MAX), |p| {
            TypedPred::UInt64(p.map(|v| v.low as u64))
        }),
        IrType::Float16 => bind_float16(predicate, null_allowed),
        IrType::Float32 => bind_float32(predicate, null_allowed),
        IrType::Float64 => bind_float64(predicate, null_allowed),
        IrType::Decimal32(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::from_i128(i128::from(i32::MIN)),
            Int256::from_i128(i128::from(i32::MAX)),
            |p| TypedPred::Decimal32(p.map(|v| v.low as i32)),
        ),
        IrType::Decimal64(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::from_i128(i128::from(i64::MIN)),
            Int256::from_i128(i128::from(i64::MAX)),
            |p| TypedPred::Decimal64(p.map(|v| v.low as i64)),
        ),
        IrType::Decimal128(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::from_i128(i128::MIN),
            Int256::from_i128(i128::MAX),
            |p| TypedPred::Decimal128(p.map(|v| v.low.cast_signed())),
        ),
        IrType::Decimal256(_, _) => bind_dec(
            predicate,
            null_allowed,
            Int256::MIN,
            Int256::MAX,
            TypedPred::Decimal256,
        ),
        IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View => {
            bind_bytes(predicate, null_allowed, None, true)
        }
        IrType::Binary | IrType::LargeBinary | IrType::BinaryView => {
            bind_bytes(predicate, null_allowed, None, false)
        }
        IrType::FixedSizeBinary(width) => {
            bind_bytes(predicate, null_allowed, usize::try_from(*width).ok(), false)
        }
        IrType::Uuid => bind_bytes(predicate, null_allowed, Some(16), false),
        IrType::Interval(IntervalUnit::DayTime) => {
            bind_bytes(predicate, null_allowed, Some(8), false)
        }
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "ColumnPred is not supported for column type {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Bool binding

fn scalar_as_bool(s: &ScalarValue) -> Result<bool> {
    match s {
        ScalarValue::Bool(b) => Ok(*b),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare Boolean column against scalar {other:?}"
        ))),
    }
}

fn bind_bool(predicate: &ColumnPred, null_allowed: bool) -> Result<TypedPred> {
    match predicate {
        ColumnPred::Eq(s) => Ok(TypedPred::Bool(OrdPred::Eq(scalar_as_bool(s)?))),
        ColumnPred::NotEq(s) => Ok(TypedPred::Bool(OrdPred::NotEq(scalar_as_bool(s)?))),
        ColumnPred::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), scalar_as_bool)?;
            let upper_bound = bind_bound(upper.as_ref(), scalar_as_bool)?;
            let lo = match lower_bound {
                None => false,
                Some((v, true)) => v,
                Some((true, false)) => return Ok(null_fold_empty(null_allowed)),
                Some((false, false)) => true,
            };
            let hi = match upper_bound {
                None => true,
                Some((v, true)) => v,
                Some((false, false)) => return Ok(null_fold_empty(null_allowed)),
                Some((true, false)) => false,
            };
            if lo && !hi {
                Ok(null_fold_empty(null_allowed))
            } else if !lo && hi {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(TypedPred::Bool(OrdPred::Eq(lo)))
            }
        }
        ColumnPred::In(vs) | ColumnPred::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPred::NotIn(_));
            let (mut has_false, mut has_true) = (false, false);
            for s in vs.iter() {
                if scalar_as_bool(s)? {
                    has_true = true;
                } else {
                    has_false = true;
                }
            }
            match (has_false, has_true, negated) {
                (false, false, false) | (true, true, true) => Ok(null_fold_empty(null_allowed)),
                (false, false, true) | (true, true, false) => {
                    Ok(null_fold_non_null_tautology(null_allowed))
                }
                (true, false, false) => Ok(TypedPred::Bool(OrdPred::Eq(false))),
                (false, true, false) => Ok(TypedPred::Bool(OrdPred::Eq(true))),
                (true, false, true) => Ok(TypedPred::Bool(OrdPred::NotEq(false))),
                (false, true, true) => Ok(TypedPred::Bool(OrdPred::NotEq(true))),
            }
        }
        ColumnPred::StartsWith(_)
        | ColumnPred::EndsWith(_)
        | ColumnPred::Contains(_)
        | ColumnPred::NotContains(_)
        | ColumnPred::Like { .. } => Err(string_pred_invalid()),
        ColumnPred::IsNull | ColumnPred::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("ColumnPred variant {predicate:?}")),
    }
}

// ---------------------------------------------------------------------------
// Integer & temporal domain binding

fn scalar_as_i128(s: &ScalarValue) -> Result<i128> {
    match s {
        ScalarValue::Int32(v) => Ok(i128::from(*v)),
        ScalarValue::Int64(v) => Ok(i128::from(*v)),
        ScalarValue::Int128(v) => Ok(*v),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare integer/temporal column against scalar {other:?}"
        ))),
    }
}

enum BoundOrd {
    Folded(TypedPred),
    Pred(OrdPred<Int256>),
}

fn time_unit_nanos(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

fn scalar_as_time_scaled(s: &ScalarValue, scale: i128) -> Result<(i128, i128)> {
    match s {
        ScalarValue::TimeNanos(ns) => Ok((i128::from(*ns), scale)),
        _ => Ok((scalar_as_i128(s)?, 1)),
    }
}

fn scalar_as_timestamp_scaled(s: &ScalarValue, scale: i128, col_utc: bool) -> Result<(i128, i128)> {
    match s {
        ScalarValue::TimestampNanos { nanos, utc } => {
            if *utc != col_utc {
                let expected = if col_utc {
                    "UTC-adjusted timestamp"
                } else {
                    "timezone-naive timestamp"
                };
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Cannot compare {expected} column against scalar {s:?}"
                )));
            }
            Ok((*nanos, scale))
        }
        _ => Ok((scalar_as_i128(s)?, 1)),
    }
}

fn bind_int(
    predicate: &ColumnPred,
    null_allowed: bool,
    dom_min: i128,
    dom_max: i128,
    wrap: fn(OrdPred<Int256>) -> TypedPred,
) -> Result<TypedPred> {
    match bind_ord_int256(
        predicate,
        null_allowed,
        Int256::from_i128(dom_min),
        Int256::from_i128(dom_max),
        false,
    )? {
        BoundOrd::Folded(t) => Ok(t),
        BoundOrd::Pred(p) => Ok(wrap(p)),
    }
}

fn bind_dec(
    predicate: &ColumnPred,
    null_allowed: bool,
    dom_min: Int256,
    dom_max: Int256,
    wrap: fn(OrdPred<Int256>) -> TypedPred,
) -> Result<TypedPred> {
    match bind_ord_int256(predicate, null_allowed, dom_min, dom_max, true)? {
        BoundOrd::Folded(t) => Ok(t),
        BoundOrd::Pred(p) => Ok(wrap(p)),
    }
}

/// Converts a rational literal `num / scale` (`scale >= 1`) into an integer
/// tick within `dom_min..=dom_max` only when `scale` divides `num` evenly.
fn exact_scaled_tick(num: i128, scale: i128, dom_min: i128, dom_max: i128) -> Option<i128> {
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
#[inline(never)]
fn bind_scaled_int_domain(
    predicate: &ColumnPred,
    null_allowed: bool,
    dom_min: i128,
    dom_max: i128,
    extract: &dyn Fn(&ScalarValue) -> Result<(i128, i128)>,
    wrap: fn(OrdPred<Int256>) -> TypedPred,
) -> Result<TypedPred> {
    match predicate {
        ColumnPred::Eq(s) => {
            let (num, scale) = extract(s)?;
            match exact_scaled_tick(num, scale, dom_min, dom_max) {
                Some(v) => Ok(wrap(OrdPred::Eq(Int256::from_i128(v)))),
                None => Ok(null_fold_empty(null_allowed)),
            }
        }
        ColumnPred::NotEq(s) => {
            let (num, scale) = extract(s)?;
            match exact_scaled_tick(num, scale, dom_min, dom_max) {
                Some(v) => Ok(wrap(OrdPred::NotEq(Int256::from_i128(v)))),
                None => Ok(null_fold_non_null_tautology(null_allowed)),
            }
        }
        ColumnPred::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), extract)?;
            let upper_bound = bind_bound(upper.as_ref(), extract)?;
            // Smallest tick `d` with `d * scale >= num` (or `> num`).
            let lo = match lower_bound {
                None => dom_min,
                Some(((num, scale), inclusive)) => {
                    let q = num.div_euclid(scale);
                    let r = num.rem_euclid(scale);
                    if !inclusive || r != 0 {
                        if q >= dom_max {
                            return Ok(null_fold_empty(null_allowed));
                        }
                        q.saturating_add(1).max(dom_min)
                    } else {
                        q.max(dom_min)
                    }
                }
            };
            // Largest tick `d` with `d * scale <= num` (or `< num`).
            let hi = match upper_bound {
                None => dom_max,
                Some(((num, scale), inclusive)) => {
                    let q = num.div_euclid(scale);
                    let r = num.rem_euclid(scale);
                    if !inclusive && r == 0 {
                        if q <= dom_min {
                            return Ok(null_fold_empty(null_allowed));
                        }
                        q.saturating_sub(1).min(dom_max)
                    } else {
                        q.min(dom_max)
                    }
                }
            };
            if lo > hi {
                Ok(null_fold_empty(null_allowed))
            } else if lo == dom_min && hi == dom_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if lo == hi {
                Ok(wrap(OrdPred::Eq(Int256::from_i128(lo))))
            } else {
                Ok(wrap(OrdPred::Range {
                    lower: (lo > dom_min).then(|| Int256::from_i128(lo)),
                    upper: (hi < dom_max).then(|| Int256::from_i128(hi)),
                }))
            }
        }
        ColumnPred::In(vs) | ColumnPred::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPred::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let (num, scale) = extract(s)?;
                if let Some(v) = exact_scaled_tick(num, scale, dom_min, dom_max) {
                    vals.push(Int256::from_i128(v));
                }
            }
            par1_ir::sort::sort(&mut vals);
            vals.dedup();
            Ok(OrdPred::of_set(vals, negated)
                .map_or_else(|| null_fold_no_points(negated, null_allowed), wrap))
        }
        ColumnPred::StartsWith(_)
        | ColumnPred::EndsWith(_)
        | ColumnPred::Contains(_)
        | ColumnPred::NotContains(_)
        | ColumnPred::Like { .. } => Err(string_pred_invalid()),
        ColumnPred::IsNull | ColumnPred::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("ColumnPred variant {predicate:?}")),
    }
}

fn bind_date64_from_days(predicate: &ColumnPred, null_allowed: bool) -> Result<TypedPred> {
    bind_scaled_int_domain(
        predicate,
        null_allowed,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        &|s| Ok((scalar_as_i128(s)?, MS_PER_DAY)),
        |p| TypedPred::Date64FromDays(p.map(|v| v.low as i32)),
    )
}

// ---------------------------------------------------------------------------
// Decimal32 / 64 / 128 / 256 binding (Int32/64/128 + signed BE Bytes, b"" == 0)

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
    match s {
        ScalarValue::Int32(v) => Ok(DecimalScalar::InRange(Int256::from_i128(i128::from(*v)))),
        ScalarValue::Int64(v) => Ok(DecimalScalar::InRange(Int256::from_i128(i128::from(*v)))),
        ScalarValue::Int128(v) => Ok(DecimalScalar::InRange(Int256::from_i128(*v))),
        ScalarValue::Bytes(b) => Ok(parse_be_signed_decimal(b)),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare Decimal column against scalar {other:?}"
        ))),
    }
}

#[inline(never)]
fn bind_ord_int256(
    predicate: &ColumnPred,
    null_allowed: bool,
    dom_min: Int256,
    dom_max: Int256,
    is_decimal: bool,
) -> Result<BoundOrd> {
    let read_scalar = |s: &ScalarValue| -> Result<DecimalScalar> {
        if is_decimal {
            scalar_as_decimal(s)
        } else {
            Ok(DecimalScalar::InRange(Int256::from_i128(scalar_as_i128(
                s,
            )?)))
        }
    };
    match predicate {
        ColumnPred::Eq(s) => match read_scalar(s)? {
            DecimalScalar::InRange(v) if v >= dom_min && v <= dom_max => {
                Ok(BoundOrd::Pred(OrdPred::Eq(v)))
            }
            _ => Ok(BoundOrd::Folded(null_fold_empty(null_allowed))),
        },
        ColumnPred::NotEq(s) => match read_scalar(s)? {
            DecimalScalar::InRange(v) if v >= dom_min && v <= dom_max => {
                Ok(BoundOrd::Pred(OrdPred::NotEq(v)))
            }
            _ => Ok(BoundOrd::Folded(null_fold_non_null_tautology(null_allowed))),
        },
        ColumnPred::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), read_scalar)?;
            let upper_bound = bind_bound(upper.as_ref(), read_scalar)?;
            let lo = match lower_bound {
                None => dom_min,
                Some((scalar, inc)) => match scalar {
                    DecimalScalar::BelowMin => dom_min,
                    DecimalScalar::AboveMax => {
                        return Ok(BoundOrd::Folded(null_fold_empty(null_allowed)));
                    }
                    DecimalScalar::InRange(v) => {
                        if inc {
                            if v > dom_max {
                                return Ok(BoundOrd::Folded(null_fold_empty(null_allowed)));
                            }
                            v.max(dom_min)
                        } else {
                            if v >= dom_max {
                                return Ok(BoundOrd::Folded(null_fold_empty(null_allowed)));
                            }
                            v.checked_next().unwrap_or(Int256::MAX).max(dom_min)
                        }
                    }
                },
            };
            let hi = match upper_bound {
                None => dom_max,
                Some((scalar, inc)) => match scalar {
                    DecimalScalar::AboveMax => dom_max,
                    DecimalScalar::BelowMin => {
                        return Ok(BoundOrd::Folded(null_fold_empty(null_allowed)));
                    }
                    DecimalScalar::InRange(v) => {
                        if inc {
                            if v < dom_min {
                                return Ok(BoundOrd::Folded(null_fold_empty(null_allowed)));
                            }
                            v.min(dom_max)
                        } else {
                            if v <= dom_min {
                                return Ok(BoundOrd::Folded(null_fold_empty(null_allowed)));
                            }
                            v.checked_prev().unwrap_or(Int256::MIN).min(dom_max)
                        }
                    }
                },
            };
            if lo > hi {
                Ok(BoundOrd::Folded(null_fold_empty(null_allowed)))
            } else if lo == dom_min && hi == dom_max {
                Ok(BoundOrd::Folded(null_fold_non_null_tautology(null_allowed)))
            } else if lo == hi {
                Ok(BoundOrd::Pred(OrdPred::Eq(lo)))
            } else {
                Ok(BoundOrd::Pred(OrdPred::Range {
                    lower: (lo > dom_min).then_some(lo),
                    upper: (hi < dom_max).then_some(hi),
                }))
            }
        }
        ColumnPred::In(vs) | ColumnPred::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPred::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let DecimalScalar::InRange(v) = read_scalar(s)?
                    && v >= dom_min
                    && v <= dom_max
                {
                    vals.push(v);
                }
            }
            par1_ir::sort::sort(&mut vals);
            vals.dedup();
            Ok(OrdPred::of_set(vals, negated).map_or_else(
                || BoundOrd::Folded(null_fold_no_points(negated, null_allowed)),
                BoundOrd::Pred,
            ))
        }
        ColumnPred::StartsWith(_)
        | ColumnPred::EndsWith(_)
        | ColumnPred::Contains(_)
        | ColumnPred::NotContains(_)
        | ColumnPred::Like { .. } => Err(string_pred_invalid()),
        ColumnPred::IsNull | ColumnPred::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("ColumnPred variant {predicate:?}")),
    }
}

// ---------------------------------------------------------------------------
// Bytes / Utf8 / View / FixedSizeBinary binding

fn scalar_as_bytes(s: &ScalarValue) -> Result<Bytes> {
    match s {
        ScalarValue::Bytes(b) => Ok(b.clone()),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "Cannot compare string/binary column against scalar {other:?}"
        ))),
    }
}

fn bind_bytes(
    predicate: &ColumnPred,
    null_allowed: bool,
    fixed_width: Option<usize>,
    utf8: bool,
) -> Result<TypedPred> {
    match predicate {
        ColumnPred::Eq(s) => {
            let b = scalar_as_bytes(s)?;
            if fixed_width.is_some_and(|w| b.len() != w) {
                return Ok(null_fold_empty(null_allowed));
            }
            Ok(TypedPred::Bytes(BytesPred::Eq(b)))
        }
        ColumnPred::NotEq(s) => {
            let b = scalar_as_bytes(s)?;
            if fixed_width.is_some_and(|w| b.len() != w) {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            Ok(TypedPred::Bytes(BytesPred::NotEq(b)))
        }
        ColumnPred::Range { lower, upper } => {
            let lo = bind_bound(lower.as_ref(), scalar_as_bytes)?;
            let hi = bind_bound(upper.as_ref(), scalar_as_bytes)?;
            // `< b""` is always empty for unsigned byte slices.
            if let Some((ref h, false)) = hi
                && h.is_empty()
            {
                return Ok(null_fold_empty(null_allowed));
            }
            if let (Some((l, l_inc)), Some((h, h_inc))) = (&lo, &hi) {
                match l.as_ref().cmp(h.as_ref()) {
                    Ordering::Greater => return Ok(null_fold_empty(null_allowed)),
                    Ordering::Equal if !l_inc || !h_inc => {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    Ordering::Equal => {
                        if fixed_width.is_some_and(|w| l.len() != w) {
                            return Ok(null_fold_empty(null_allowed));
                        }
                        return Ok(TypedPred::Bytes(BytesPred::Eq(l.clone())));
                    }
                    Ordering::Less => {}
                }
            }
            let lo = lo.filter(|(b, inc)| !(b.is_empty() && *inc));
            if lo.is_none() && hi.is_none() {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            Ok(TypedPred::Bytes(BytesPred::Range {
                lower: lo,
                upper: hi,
            }))
        }
        ColumnPred::In(vs) | ColumnPred::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPred::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let b = scalar_as_bytes(s)?;
                if fixed_width.is_none_or(|w| b.len() == w) {
                    vals.push(b);
                }
            }
            par1_ir::sort::sort(&mut vals);
            vals.dedup();
            Ok(BytesPred::of_set(vals, negated).map_or_else(
                || null_fold_no_points(negated, null_allowed),
                TypedPred::Bytes,
            ))
        }
        ColumnPred::StartsWith(prefix) => {
            if prefix.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| prefix.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPred::Bytes(BytesPred::StartsWith(prefix.clone())))
            }
        }
        ColumnPred::EndsWith(suffix) => {
            if suffix.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| suffix.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPred::Bytes(BytesPred::EndsWith(suffix.clone())))
            }
        }
        ColumnPred::Contains(needle) => {
            if needle.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| needle.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPred::Bytes(BytesPred::Contains(
                    CompiledContains::new(needle.clone()),
                )))
            }
        }
        ColumnPred::NotContains(needle) => {
            if needle.is_empty() {
                Ok(null_fold_empty(null_allowed))
            } else if fixed_width.is_some_and(|w| needle.len() > w) {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(TypedPred::Bytes(BytesPred::NotContains(
                    CompiledContains::new(needle.clone()),
                )))
            }
        }
        ColumnPred::Like {
            pattern,
            escape,
            negated,
        } => {
            let negated = *negated;
            match compile_like(pattern, *escape, negated, utf8)? {
                LoweredLike::MatchAll => Ok(if negated {
                    null_fold_empty(null_allowed)
                } else {
                    null_fold_non_null_tautology(null_allowed)
                }),
                LoweredLike::Exact(b) => {
                    if fixed_width.is_some_and(|w| b.len() != w) {
                        Ok(if negated {
                            null_fold_non_null_tautology(null_allowed)
                        } else {
                            null_fold_empty(null_allowed)
                        })
                    } else if negated {
                        Ok(TypedPred::Bytes(BytesPred::NotEq(b)))
                    } else {
                        Ok(TypedPred::Bytes(BytesPred::Eq(b)))
                    }
                }
                LoweredLike::Prefix(prefix) => {
                    debug_assert!(!negated && !prefix.is_empty());
                    if fixed_width.is_some_and(|w| prefix.len() > w) {
                        Ok(null_fold_empty(null_allowed))
                    } else {
                        Ok(TypedPred::Bytes(BytesPred::StartsWith(prefix)))
                    }
                }
                LoweredLike::Suffix(suffix) => {
                    debug_assert!(!negated && !suffix.is_empty());
                    if fixed_width.is_some_and(|w| suffix.len() > w) {
                        Ok(null_fold_empty(null_allowed))
                    } else {
                        Ok(TypedPred::Bytes(BytesPred::EndsWith(suffix)))
                    }
                }
                LoweredLike::Substring(compiled) => {
                    if fixed_width.is_some_and(|w| compiled.needle.len() > w) {
                        Ok(if negated {
                            null_fold_non_null_tautology(null_allowed)
                        } else {
                            null_fold_empty(null_allowed)
                        })
                    } else if negated {
                        Ok(TypedPred::Bytes(BytesPred::NotContains(compiled)))
                    } else {
                        Ok(TypedPred::Bytes(BytesPred::Contains(compiled)))
                    }
                }
                LoweredLike::General(compiled) => {
                    if fixed_width.is_some_and(|w| !compiled.can_match_fixed_width(w)) {
                        Ok(if negated {
                            null_fold_non_null_tautology(null_allowed)
                        } else {
                            null_fold_empty(null_allowed)
                        })
                    } else {
                        Ok(TypedPred::Bytes(BytesPred::Like(Arc::new(compiled))))
                    }
                }
            }
        }
        ColumnPred::IsNull | ColumnPred::IsNotNull => unreachable!(),
        _ => crate::nyi(format_args!("ColumnPred variant {predicate:?}")),
    }
}
