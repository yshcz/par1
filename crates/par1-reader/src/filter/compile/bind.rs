//! `ScalarValue` domain binding and NULL-aware constant folding for non-float
//! column types (booleans, integers, dates, decimals, and byte arrays).

use std::cmp::Ordering;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Type as PhysicalType;
use par1_ir::column::Int256;
use par1_ir::schema::{DataType, IntervalUnit};

use super::super::pattern::{CompiledContains, LoweredLike, compile_like};
use super::super::{ColumnPredicate, ScalarValue};
use super::bind_float::{bind_float16, bind_float32, bind_float64};
use super::{BytesPred, MS_PER_DAY, OrdPred, TypedPredicate};

#[inline]
pub(super) fn null_fold_empty(null_allowed: bool) -> TypedPredicate {
    if null_allowed {
        TypedPredicate::IsNull
    } else {
        TypedPredicate::AlwaysFalse
    }
}

#[inline]
pub(super) fn null_fold_non_null_tautology(null_allowed: bool) -> TypedPredicate {
    if null_allowed {
        TypedPredicate::AlwaysTrue
    } else {
        TypedPredicate::IsNotNull
    }
}

/// The fold of an `IN`, or of a `NOT IN` when `negated`, none of whose values
/// the column can hold: no non-NULL row passes the first, and all pass the
/// second.
#[inline]
pub(super) fn null_fold_no_points(negated: bool, null_allowed: bool) -> TypedPredicate {
    if negated {
        null_fold_non_null_tautology(null_allowed)
    } else {
        null_fold_empty(null_allowed)
    }
}

/// A bound of a [`ColumnPredicate::Range`] with its scalar read by `scalar`.
pub(super) fn bind_bound<T>(
    bound: Option<&(ScalarValue, bool)>,
    scalar: impl Fn(&ScalarValue) -> Result<T>,
) -> Result<Option<(T, bool)>> {
    bound
        .map(|(value, inclusive)| Ok((scalar(value)?, *inclusive)))
        .transpose()
}

/// Binds a non-`IsNull`/non-`IsNotNull` [`ColumnPredicate`] to `val_ty` and
/// `physical`.
pub(super) fn bind_predicate(
    val_ty: &DataType,
    physical: PhysicalType,
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<TypedPredicate> {
    match val_ty {
        DataType::Null => Ok(if null_allowed {
            TypedPredicate::AlwaysTrue
        } else {
            TypedPredicate::AlwaysFalse
        }),
        DataType::Boolean => bind_bool(predicate, null_allowed),
        DataType::Int8 => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i8::MIN),
            i128::from(i8::MAX),
            |v| v as i8,
            TypedPredicate::Int8,
        ),
        DataType::Int16 => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i16::MIN),
            i128::from(i16::MAX),
            |v| v as i16,
            TypedPredicate::Int16,
        ),
        DataType::Int32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Interval(IntervalUnit::YearMonth) => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            |v| v as i32,
            TypedPredicate::Int32,
        ),
        DataType::Int64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_) => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            |v| v as i64,
            TypedPredicate::Int64,
        ),
        DataType::Date64 => {
            if physical == PhysicalType::INT32 {
                bind_date64_from_days(predicate, null_allowed)
            } else {
                // INT64 -> Date64 is an identity mapping in milliseconds.
                bind_int_domain(
                    predicate,
                    null_allowed,
                    i128::from(i64::MIN),
                    i128::from(i64::MAX),
                    |v| v as i64,
                    TypedPredicate::Int64,
                )
            }
        }
        DataType::UInt8 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u8::MAX),
            |v| v as u8,
            TypedPredicate::UInt8,
        ),
        DataType::UInt16 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u16::MAX),
            |v| v as u16,
            TypedPredicate::UInt16,
        ),
        DataType::UInt32 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u32::MAX),
            |v| v as u32,
            TypedPredicate::UInt32,
        ),
        DataType::UInt64 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u64::MAX),
            |v| v as u64,
            TypedPredicate::UInt64,
        ),
        DataType::Float16 => bind_float16(predicate, null_allowed),
        DataType::Float32 => bind_float32(predicate, null_allowed),
        DataType::Float64 => bind_float64(predicate, null_allowed),
        DataType::Decimal32(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            Int256::from_i128(i128::from(i32::MIN)),
            Int256::from_i128(i128::from(i32::MAX)),
            |v| v.to_i128().unwrap() as i32,
            TypedPredicate::Decimal32,
        ),
        DataType::Decimal64(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            Int256::from_i128(i128::from(i64::MIN)),
            Int256::from_i128(i128::from(i64::MAX)),
            |v| v.to_i128().unwrap() as i64,
            TypedPredicate::Decimal64,
        ),
        DataType::Decimal128(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            Int256::from_i128(i128::MIN),
            Int256::from_i128(i128::MAX),
            |v| v.to_i128().unwrap(),
            TypedPredicate::Decimal128,
        ),
        DataType::Decimal256(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            Int256::MIN,
            Int256::MAX,
            |v| v,
            TypedPredicate::Decimal256,
        ),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            bind_bytes(predicate, null_allowed, None, true)
        }
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            bind_bytes(predicate, null_allowed, None, false)
        }
        DataType::FixedSizeBinary(width) => {
            bind_bytes(predicate, null_allowed, usize::try_from(*width).ok(), false)
        }
        DataType::Interval(IntervalUnit::DayTime) => {
            bind_bytes(predicate, null_allowed, Some(8), false)
        }
        other => Err(ParquetError::InvalidInput(format!(
            "ColumnPredicate is not supported for column type {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Bool binding

fn scalar_as_bool(s: &ScalarValue) -> Result<bool> {
    match s {
        ScalarValue::Bool(b) => Ok(*b),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare Boolean column against scalar {other:?}"
        ))),
    }
}

fn bind_bool(predicate: &ColumnPredicate, null_allowed: bool) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => Ok(TypedPredicate::Bool(OrdPred::Eq(scalar_as_bool(s)?))),
        ColumnPredicate::NotEq(s) => Ok(TypedPredicate::Bool(OrdPred::NotEq(scalar_as_bool(s)?))),
        ColumnPredicate::Range { lower, upper } => {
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
                Ok(TypedPredicate::Bool(OrdPred::Eq(lo)))
            }
        }
        ColumnPredicate::In(vs) => {
            let mut vals: Vec<bool> = vs.iter().map(scalar_as_bool).collect::<Result<_>>()?;
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [v] => Ok(TypedPredicate::Bool(OrdPred::Eq(*v))),
                [false, true] => Ok(null_fold_non_null_tautology(null_allowed)),
                _ => unreachable!(),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals: Vec<bool> = vs.iter().map(scalar_as_bool).collect::<Result<_>>()?;
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [v] => Ok(TypedPredicate::Bool(OrdPred::NotEq(*v))),
                [false, true] => Ok(null_fold_empty(null_allowed)),
                _ => unreachable!(),
            }
        }
        ColumnPredicate::StartsWith(_)
        | ColumnPredicate::EndsWith(_)
        | ColumnPredicate::Contains(_)
        | ColumnPredicate::NotContains(_)
        | ColumnPredicate::Like { .. } => Err(ParquetError::InvalidInput(
            "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns"
                .to_string(),
        )),
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Integer & temporal domain binding

fn scalar_as_i128(s: &ScalarValue) -> Result<i128> {
    match s {
        ScalarValue::Int32(v) => Ok(i128::from(*v)),
        ScalarValue::Int64(v) => Ok(i128::from(*v)),
        ScalarValue::Int128(v) => Ok(*v),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare integer/temporal column against scalar {other:?}"
        ))),
    }
}

fn bind_int_domain<T: Ord + Copy>(
    predicate: &ColumnPredicate,
    null_allowed: bool,
    dom_min: i128,
    dom_max: i128,
    cast: fn(i128) -> T,
    wrap: fn(OrdPred<T>) -> TypedPredicate,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let v = scalar_as_i128(s)?;
            if v < dom_min || v > dom_max {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(wrap(OrdPred::Eq(cast(v))))
            }
        }
        ColumnPredicate::NotEq(s) => {
            let v = scalar_as_i128(s)?;
            if v < dom_min || v > dom_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(wrap(OrdPred::NotEq(cast(v))))
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), scalar_as_i128)?;
            let upper_bound = bind_bound(upper.as_ref(), scalar_as_i128)?;
            let lo = match lower_bound {
                None => dom_min,
                Some((v, true)) => v.max(dom_min),
                Some((v, false)) => {
                    if v >= dom_max {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    v.saturating_add(1).max(dom_min)
                }
            };
            let hi = match upper_bound {
                None => dom_max,
                Some((v, true)) => v.min(dom_max),
                Some((v, false)) => {
                    if v <= dom_min {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    v.saturating_sub(1).min(dom_max)
                }
            };
            if lo > hi {
                Ok(null_fold_empty(null_allowed))
            } else if lo == dom_min && hi == dom_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if lo == hi {
                Ok(wrap(OrdPred::Eq(cast(lo))))
            } else {
                Ok(wrap(OrdPred::Range {
                    lower: (lo > dom_min).then(|| cast(lo)),
                    upper: (hi < dom_max).then(|| cast(hi)),
                }))
            }
        }
        ColumnPredicate::In(vs) | ColumnPredicate::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let v = scalar_as_i128(s)?;
                if v >= dom_min && v <= dom_max {
                    vals.push(cast(v));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            Ok(OrdPred::of_set(vals, negated)
                .map_or_else(|| null_fold_no_points(negated, null_allowed), wrap))
        }
        ColumnPredicate::StartsWith(_)
        | ColumnPredicate::EndsWith(_)
        | ColumnPredicate::Contains(_)
        | ColumnPredicate::NotContains(_)
        | ColumnPredicate::Like { .. } => Err(ParquetError::InvalidInput(
            "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns"
                .to_string(),
        )),
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// INT32 DATE -> Date64 binding (exact Euclidean day-ms rounding)

/// Converts a millisecond literal into an exact `i32` day if it is a multiple
/// of [`MS_PER_DAY`] within `i32::MIN..=i32::MAX`.
fn ms_to_exact_day(ms: i128) -> Option<i32> {
    if ms.rem_euclid(MS_PER_DAY) != 0 {
        return None;
    }
    i32::try_from(ms.div_euclid(MS_PER_DAY)).ok()
}

fn bind_date64_from_days(
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<TypedPredicate> {
    let day_min = i128::from(i32::MIN);
    let day_max = i128::from(i32::MAX);

    match predicate {
        ColumnPredicate::Eq(s) => {
            let ms = scalar_as_i128(s)?;
            match ms_to_exact_day(ms) {
                Some(d) => Ok(TypedPredicate::Date64FromDays(OrdPred::Eq(d))),
                None => Ok(null_fold_empty(null_allowed)),
            }
        }
        ColumnPredicate::NotEq(s) => {
            let ms = scalar_as_i128(s)?;
            match ms_to_exact_day(ms) {
                Some(d) => Ok(TypedPredicate::Date64FromDays(OrdPred::NotEq(d))),
                None => Ok(null_fold_non_null_tautology(null_allowed)),
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            // Smallest integer day `d` with `d * MS_PER_DAY >= ms` (or `> ms`).
            let lo = match lower {
                None => day_min,
                Some((s, true)) => {
                    let ms = scalar_as_i128(s)?;
                    let q = ms.div_euclid(MS_PER_DAY);
                    let r = ms.rem_euclid(MS_PER_DAY);
                    let ceil_day = if r == 0 { q } else { q + 1 };
                    ceil_day.max(day_min)
                }
                Some((s, false)) => {
                    let ms = scalar_as_i128(s)?;
                    let strict_day = ms.div_euclid(MS_PER_DAY) + 1;
                    strict_day.max(day_min)
                }
            };
            // Largest integer day `d` with `d * MS_PER_DAY <= ms` (or `< ms`).
            let hi = match upper {
                None => day_max,
                Some((s, true)) => {
                    let ms = scalar_as_i128(s)?;
                    ms.div_euclid(MS_PER_DAY).min(day_max)
                }
                Some((s, false)) => {
                    let ms = scalar_as_i128(s)?;
                    let q = ms.div_euclid(MS_PER_DAY);
                    let r = ms.rem_euclid(MS_PER_DAY);
                    let strict_day = if r == 0 { q - 1 } else { q };
                    strict_day.min(day_max)
                }
            };
            if lo > hi {
                Ok(null_fold_empty(null_allowed))
            } else if lo == day_min && hi == day_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if lo == hi {
                Ok(TypedPredicate::Date64FromDays(OrdPred::Eq(lo as i32)))
            } else {
                Ok(TypedPredicate::Date64FromDays(OrdPred::Range {
                    lower: (lo > day_min).then_some(lo as i32),
                    upper: (hi < day_max).then_some(hi as i32),
                }))
            }
        }
        ColumnPredicate::In(vs) | ColumnPredicate::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPredicate::NotIn(_));
            let mut days = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let Some(d) = ms_to_exact_day(scalar_as_i128(s)?) {
                    days.push(d);
                }
            }
            days.sort_unstable();
            days.dedup();
            Ok(OrdPred::of_set(days, negated).map_or_else(
                || null_fold_no_points(negated, null_allowed),
                TypedPredicate::Date64FromDays,
            ))
        }
        ColumnPredicate::StartsWith(_)
        | ColumnPredicate::EndsWith(_)
        | ColumnPredicate::Contains(_)
        | ColumnPredicate::NotContains(_)
        | ColumnPredicate::Like { .. } => Err(ParquetError::InvalidInput(
            "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns"
                .to_string(),
        )),
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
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
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare Decimal column against scalar {other:?}"
        ))),
    }
}

fn bind_decimal_domain<T: Ord + Copy>(
    predicate: &ColumnPredicate,
    null_allowed: bool,
    dom_min: Int256,
    dom_max: Int256,
    cast: fn(Int256) -> T,
    wrap: fn(OrdPred<T>) -> TypedPredicate,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => match scalar_as_decimal(s)? {
            DecimalScalar::InRange(v) if v >= dom_min && v <= dom_max => {
                Ok(wrap(OrdPred::Eq(cast(v))))
            }
            _ => Ok(null_fold_empty(null_allowed)),
        },
        ColumnPredicate::NotEq(s) => match scalar_as_decimal(s)? {
            DecimalScalar::InRange(v) if v >= dom_min && v <= dom_max => {
                Ok(wrap(OrdPred::NotEq(cast(v))))
            }
            _ => Ok(null_fold_non_null_tautology(null_allowed)),
        },
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = bind_bound(lower.as_ref(), scalar_as_decimal)?;
            let upper_bound = bind_bound(upper.as_ref(), scalar_as_decimal)?;
            let lo = match lower_bound {
                None => dom_min,
                Some((scalar, inc)) => match scalar {
                    DecimalScalar::BelowMin => dom_min,
                    DecimalScalar::AboveMax => return Ok(null_fold_empty(null_allowed)),
                    DecimalScalar::InRange(v) => {
                        if inc {
                            if v > dom_max {
                                return Ok(null_fold_empty(null_allowed));
                            }
                            v.max(dom_min)
                        } else {
                            if v >= dom_max {
                                return Ok(null_fold_empty(null_allowed));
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
                    DecimalScalar::BelowMin => return Ok(null_fold_empty(null_allowed)),
                    DecimalScalar::InRange(v) => {
                        if inc {
                            if v < dom_min {
                                return Ok(null_fold_empty(null_allowed));
                            }
                            v.min(dom_max)
                        } else {
                            if v <= dom_min {
                                return Ok(null_fold_empty(null_allowed));
                            }
                            v.checked_prev().unwrap_or(Int256::MIN).min(dom_max)
                        }
                    }
                },
            };
            if lo > hi {
                Ok(null_fold_empty(null_allowed))
            } else if lo == dom_min && hi == dom_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if lo == hi {
                Ok(wrap(OrdPred::Eq(cast(lo))))
            } else {
                Ok(wrap(OrdPred::Range {
                    lower: (lo > dom_min).then(|| cast(lo)),
                    upper: (hi < dom_max).then(|| cast(hi)),
                }))
            }
        }
        ColumnPredicate::In(vs) | ColumnPredicate::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let DecimalScalar::InRange(v) = scalar_as_decimal(s)?
                    && v >= dom_min
                    && v <= dom_max
                {
                    vals.push(cast(v));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            Ok(OrdPred::of_set(vals, negated)
                .map_or_else(|| null_fold_no_points(negated, null_allowed), wrap))
        }
        ColumnPredicate::StartsWith(_)
        | ColumnPredicate::EndsWith(_)
        | ColumnPredicate::Contains(_)
        | ColumnPredicate::NotContains(_)
        | ColumnPredicate::Like { .. } => Err(ParquetError::InvalidInput(
            "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns"
                .to_string(),
        )),
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Bytes / Utf8 / View / FixedSizeBinary binding

fn scalar_as_bytes(s: &ScalarValue) -> Result<Bytes> {
    match s {
        ScalarValue::Bytes(b) => Ok(b.clone()),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare string/binary column against scalar {other:?}"
        ))),
    }
}

fn bind_bytes(
    predicate: &ColumnPredicate,
    null_allowed: bool,
    fixed_width: Option<usize>,
    utf8: bool,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let b = scalar_as_bytes(s)?;
            if fixed_width.is_some_and(|w| b.len() != w) {
                return Ok(null_fold_empty(null_allowed));
            }
            Ok(TypedPredicate::Bytes(BytesPred::Eq(b)))
        }
        ColumnPredicate::NotEq(s) => {
            let b = scalar_as_bytes(s)?;
            if fixed_width.is_some_and(|w| b.len() != w) {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            Ok(TypedPredicate::Bytes(BytesPred::NotEq(b)))
        }
        ColumnPredicate::Range { lower, upper } => {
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
                        return Ok(TypedPredicate::Bytes(BytesPred::Eq(l.clone())));
                    }
                    Ordering::Less => {}
                }
            }
            let lo = lo.filter(|(b, inc)| !(b.is_empty() && *inc));
            if lo.is_none() && hi.is_none() {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            Ok(TypedPredicate::Bytes(BytesPred::Range {
                lower: lo,
                upper: hi,
            }))
        }
        ColumnPredicate::In(vs) | ColumnPredicate::NotIn(vs) => {
            let negated = matches!(predicate, ColumnPredicate::NotIn(_));
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let b = scalar_as_bytes(s)?;
                if fixed_width.is_none_or(|w| b.len() == w) {
                    vals.push(b);
                }
            }
            vals.sort_unstable();
            vals.dedup();
            Ok(BytesPred::of_set(vals, negated).map_or_else(
                || null_fold_no_points(negated, null_allowed),
                TypedPredicate::Bytes,
            ))
        }
        ColumnPredicate::StartsWith(prefix) => {
            if prefix.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| prefix.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPredicate::Bytes(BytesPred::StartsWith(prefix.clone())))
            }
        }
        ColumnPredicate::EndsWith(suffix) => {
            if suffix.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| suffix.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPredicate::Bytes(BytesPred::EndsWith(suffix.clone())))
            }
        }
        ColumnPredicate::Contains(needle) => {
            if needle.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| needle.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPredicate::Bytes(BytesPred::Contains(
                    CompiledContains::new(needle.clone()),
                )))
            }
        }
        ColumnPredicate::NotContains(needle) => {
            if needle.is_empty() {
                Ok(null_fold_empty(null_allowed))
            } else if fixed_width.is_some_and(|w| needle.len() > w) {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(TypedPredicate::Bytes(BytesPred::NotContains(
                    CompiledContains::new(needle.clone()),
                )))
            }
        }
        ColumnPredicate::Like {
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
                        Ok(TypedPredicate::Bytes(BytesPred::NotEq(b)))
                    } else {
                        Ok(TypedPredicate::Bytes(BytesPred::Eq(b)))
                    }
                }
                LoweredLike::Prefix(prefix) => {
                    debug_assert!(!negated && !prefix.is_empty());
                    if fixed_width.is_some_and(|w| prefix.len() > w) {
                        Ok(null_fold_empty(null_allowed))
                    } else {
                        Ok(TypedPredicate::Bytes(BytesPred::StartsWith(prefix)))
                    }
                }
                LoweredLike::Suffix(suffix) => {
                    debug_assert!(!negated && !suffix.is_empty());
                    if fixed_width.is_some_and(|w| suffix.len() > w) {
                        Ok(null_fold_empty(null_allowed))
                    } else {
                        Ok(TypedPredicate::Bytes(BytesPred::EndsWith(suffix)))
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
                        Ok(TypedPredicate::Bytes(BytesPred::NotContains(compiled)))
                    } else {
                        Ok(TypedPredicate::Bytes(BytesPred::Contains(compiled)))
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
                        Ok(TypedPredicate::Bytes(BytesPred::Like(Arc::new(compiled))))
                    }
                }
            }
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}
