//! Residual row-filter evaluators implementing `par1`'s SQL semantics.
//!
//! **Float semantics**: intentionally does **not** use `arrow_ord::cmp` (whose
//! total order treats `-0.0 < +0.0` and `NaN == NaN`). Instead:
//! - `-0.0 == +0.0` in comparisons, while decoded output arrays keep their
//!   original sign bits.
//! - `NaN` fails `Eq`, `Range`, `In`, and `IsNull`, and passes `NotEq`,
//!   `NotIn`, and `IsNotNull`.
//!
//! **Struct ancestor NULL synthesis**: all single-column evaluators accept
//! `ancestor_nulls: Option<&NullBuffer>` so a required child inside a NULL
//! optional struct (`optional struct s { required int x; }` with `s = NULL`
//! and child slot `0`) is treated as logically NULL without modifying the
//! original parent or child Arrow buffers.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "residual filter evaluators; wired into RowGroupDecoder in a follow-up commit"
    )
)]

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::*;
use arrow_buffer::{ArrowNativeType, BooleanBuffer, BooleanBufferBuilder, NullBuffer};
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use par1_format::errors::{ParquetError, Result};

use super::compile::{
    BytesPred, CompiledColumnPredicate, CompiledFilter, F16, FloatPred, MS_PER_DAY_I64, OrdPred,
    TypedPredicate,
};
use super::{ArrayEvaluator, BatchEvaluator, ColumnPredicate};

/// Walks `struct_path` down a top-level Arrow `StructArray`, returning the
/// target leaf array and the combined `NullBuffer` of all enclosing `Struct`
/// ancestors (without mutating any array buffers).
pub(crate) fn extract_struct_leaf_and_nulls(
    root: &ArrayRef,
    struct_path: &[usize],
) -> Result<(ArrayRef, Option<NullBuffer>)> {
    let mut current = Arc::clone(root);
    let mut ancestor_nulls: Option<NullBuffer> = None;
    for &child_idx in struct_path {
        let struct_arr = current
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| {
                ParquetError::General(format!(
                    "Expected StructArray along struct_path, found {:?}",
                    current.data_type()
                ))
            })?;
        ancestor_nulls = NullBuffer::union(ancestor_nulls.as_ref(), struct_arr.nulls());
        let child = struct_arr.columns().get(child_idx).ok_or_else(|| {
            ParquetError::General(format!(
                "Struct child index {child_idx} out of bounds (struct has {} children)",
                struct_arr.num_columns()
            ))
        })?;
        current = Arc::clone(child);
    }
    Ok((current, ancestor_nulls))
}

/// Evaluates a compiled single-column structured predicate on `array` with
/// optional enclosing `Struct` `ancestor_nulls`.
pub(crate) fn eval_column_predicate(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    compiled: &CompiledColumnPredicate,
) -> Result<BooleanBuffer> {
    let len = array.len();
    let null_allowed = compiled.null_allowed;

    // Terminal / NULL-only predicates work uniformly on every Arrow type.
    match &compiled.predicate {
        TypedPredicate::AlwaysTrue => return Ok(BooleanBuffer::new_set(len)),
        TypedPredicate::AlwaysFalse => return Ok(BooleanBuffer::new_unset(len)),
        TypedPredicate::IsNull => {
            return Ok(eval_is_null(array, ancestor_nulls));
        }
        TypedPredicate::IsNotNull => {
            if null_allowed {
                return Ok(BooleanBuffer::new_set(len));
            }
            return Ok(!&eval_is_null(array, ancestor_nulls));
        }
        _ => {}
    }

    // Dictionary arrays: evaluate once on dictionary values, then map keys.
    if let DataType::Dictionary(key_type, _) = array.data_type() {
        return match key_type.as_ref() {
            DataType::Int8 => eval_dict::<Int8Type>(array, ancestor_nulls, compiled),
            DataType::Int16 => eval_dict::<Int16Type>(array, ancestor_nulls, compiled),
            DataType::Int32 => eval_dict::<Int32Type>(array, ancestor_nulls, compiled),
            DataType::Int64 => eval_dict::<Int64Type>(array, ancestor_nulls, compiled),
            DataType::UInt8 => eval_dict::<UInt8Type>(array, ancestor_nulls, compiled),
            DataType::UInt16 => eval_dict::<UInt16Type>(array, ancestor_nulls, compiled),
            DataType::UInt32 => eval_dict::<UInt32Type>(array, ancestor_nulls, compiled),
            DataType::UInt64 => eval_dict::<UInt64Type>(array, ancestor_nulls, compiled),
            other => Err(ParquetError::InvalidInput(format!(
                "Unsupported Dictionary key type {other:?}"
            ))),
        };
    }

    match (&compiled.predicate, array.data_type()) {
        (TypedPredicate::Bool(pred), DataType::Boolean) => {
            let a = array.as_any().downcast_ref::<BooleanArray>().unwrap();
            Ok(eval_ord_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i),
            ))
        }
        (TypedPredicate::Int8(pred), DataType::Int8) => {
            eval_ord_prim::<Int8Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int16(pred), DataType::Int16) => {
            eval_ord_prim::<Int16Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int32(pred), DataType::Int32) => {
            eval_ord_prim::<Int32Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int32(pred), DataType::Date32) => {
            eval_ord_prim::<Date32Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int32(pred), DataType::Time32(TimeUnit::Second)) => {
            eval_ord_prim::<Time32SecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int32(pred), DataType::Time32(TimeUnit::Millisecond)) => {
            eval_ord_prim::<Time32MillisecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int32(pred), DataType::Interval(IntervalUnit::YearMonth)) => {
            eval_ord_prim::<IntervalYearMonthType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Int64) => {
            eval_ord_prim::<Int64Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Date64) => {
            eval_ord_prim::<Date64Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Date64FromDays(pred), DataType::Date64) => {
            let scaled = scale_ord_pred_days_to_ms(pred);
            eval_ord_prim::<Date64Type>(array, ancestor_nulls, null_allowed, &scaled)
        }
        (TypedPredicate::Int64(pred), DataType::Time64(TimeUnit::Microsecond)) => {
            eval_ord_prim::<Time64MicrosecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Time64(TimeUnit::Nanosecond)) => {
            eval_ord_prim::<Time64NanosecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Timestamp(TimeUnit::Second, _)) => {
            eval_ord_prim::<TimestampSecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Timestamp(TimeUnit::Millisecond, _)) => {
            eval_ord_prim::<TimestampMillisecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Timestamp(TimeUnit::Microsecond, _)) => {
            eval_ord_prim::<TimestampMicrosecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Timestamp(TimeUnit::Nanosecond, _)) => {
            eval_ord_prim::<TimestampNanosecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Duration(TimeUnit::Second)) => {
            eval_ord_prim::<DurationSecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Duration(TimeUnit::Millisecond)) => {
            eval_ord_prim::<DurationMillisecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Duration(TimeUnit::Microsecond)) => {
            eval_ord_prim::<DurationMicrosecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Int64(pred), DataType::Duration(TimeUnit::Nanosecond)) => {
            eval_ord_prim::<DurationNanosecondType>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::UInt8(pred), DataType::UInt8) => {
            eval_ord_prim::<UInt8Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::UInt16(pred), DataType::UInt16) => {
            eval_ord_prim::<UInt16Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::UInt32(pred), DataType::UInt32) => {
            eval_ord_prim::<UInt32Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::UInt64(pred), DataType::UInt64) => {
            eval_ord_prim::<UInt64Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Float16(pred), DataType::Float16) => {
            let a = array.as_any().downcast_ref::<Float16Array>().unwrap();
            Ok(eval_float16_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                a.values(),
            ))
        }
        (TypedPredicate::Float32(pred), DataType::Float32) => {
            let a = array.as_any().downcast_ref::<Float32Array>().unwrap();
            Ok(eval_float32_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                a.values(),
            ))
        }
        (TypedPredicate::Float64(pred), DataType::Float64) => {
            let a = array.as_any().downcast_ref::<Float64Array>().unwrap();
            Ok(eval_float64_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                a.values(),
            ))
        }
        (TypedPredicate::Decimal32(pred), DataType::Decimal32(_, _)) => {
            eval_ord_prim::<Decimal32Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Decimal64(pred), DataType::Decimal64(_, _)) => {
            eval_ord_prim::<Decimal64Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Decimal128(pred), DataType::Decimal128(_, _)) => {
            eval_ord_prim::<Decimal128Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Decimal256(pred), DataType::Decimal256(_, _)) => {
            eval_ord_prim::<Decimal256Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Bytes(pred), DataType::Utf8) => {
            let a = array.as_any().downcast_ref::<StringArray>().unwrap();
            Ok(eval_bytes_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i).as_bytes(),
            ))
        }
        (TypedPredicate::Bytes(pred), DataType::LargeUtf8) => {
            let a = array.as_any().downcast_ref::<LargeStringArray>().unwrap();
            Ok(eval_bytes_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i).as_bytes(),
            ))
        }
        (TypedPredicate::Bytes(pred), DataType::Utf8View) => {
            let a = array.as_any().downcast_ref::<StringViewArray>().unwrap();
            Ok(eval_bytes_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i).as_bytes(),
            ))
        }
        (TypedPredicate::Bytes(pred), DataType::Binary) => {
            let a = array.as_any().downcast_ref::<BinaryArray>().unwrap();
            Ok(eval_bytes_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i),
            ))
        }
        (TypedPredicate::Bytes(pred), DataType::LargeBinary) => {
            let a = array.as_any().downcast_ref::<LargeBinaryArray>().unwrap();
            Ok(eval_bytes_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i),
            ))
        }
        (TypedPredicate::Bytes(pred), DataType::BinaryView) => {
            let a = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
            Ok(eval_bytes_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i),
            ))
        }
        (TypedPredicate::Bytes(pred), DataType::FixedSizeBinary(_)) => {
            let a = array
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap();
            Ok(eval_bytes_slice(
                len,
                a.nulls(),
                ancestor_nulls,
                null_allowed,
                pred,
                |i| a.value(i),
            ))
        }
        (TypedPredicate::Bytes(pred), DataType::Interval(IntervalUnit::DayTime)) => {
            let a = array
                .as_any()
                .downcast_ref::<IntervalDayTimeArray>()
                .unwrap();
            let nulls = NullBuffer::union(a.nulls(), ancestor_nulls);
            let mut b = BooleanBufferBuilder::new(len);
            for i in 0..len {
                if nulls.as_ref().is_some_and(|n| n.is_null(i)) {
                    b.append(null_allowed);
                } else {
                    let v = a.value(i);
                    let mut raw = [0u8; 8];
                    raw[..4].copy_from_slice(&v.days.to_le_bytes());
                    raw[4..].copy_from_slice(&v.milliseconds.to_le_bytes());
                    b.append(eval_bytes_pred(&raw, pred));
                }
            }
            Ok(b.finish())
        }
        (pred, dt) => Err(ParquetError::General(format!(
            "Compiled predicate {pred:?} does not match decoded array type {dt:?}"
        ))),
    }
}

/// Evaluates a snapped `Option<&ColumnPredicate>` for a
/// [`CompiledFilter::DynamicColumn`] without caching static permanence.
pub(crate) fn eval_dynamic_snapshot(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    filter: &CompiledFilter,
    predicate: Option<&ColumnPredicate>,
) -> Result<BooleanBuffer> {
    let Some(compiled) = filter.compile_dynamic_snapshot(predicate)? else {
        return Ok(BooleanBuffer::new_set(array.len()));
    };
    eval_column_predicate(array, ancestor_nulls, &compiled)
}

/// Evaluates an opaque single-column [`ArrayEvaluator`], synthesizing
/// `ancestor_nulls` (without mutating `array`), enforcing returned mask length,
/// treating NULL mask entries as `false`, and applying
/// [`ArrayEvaluator::null_matches`] to all logically NULL rows.
pub(crate) fn eval_array_evaluator(
    array: &ArrayRef,
    ancestor_nulls: Option<&NullBuffer>,
    evaluator: &dyn ArrayEvaluator,
) -> Result<BooleanBuffer> {
    let len = array.len();
    let effective = apply_ancestor_nulls(array, ancestor_nulls);
    let mask = evaluator.evaluate(effective.as_ref())?;
    if mask.len() != len {
        return Err(ParquetError::InvalidInput(format!(
            "ArrayEvaluator returned {} rows, expected {len}",
            mask.len()
        )));
    }
    let null_matches = evaluator.null_matches();
    let is_null = eval_is_null(array.as_ref(), ancestor_nulls);
    let evaluated = boolean_array_to_buffer(&mask);

    // Combine: where `is_null`, use `null_matches`; else use `evaluated`.
    let mut b = BooleanBufferBuilder::new(len);
    for i in 0..len {
        if is_null.value(i) {
            b.append(null_matches);
        } else {
            b.append(evaluated.value(i));
        }
    }
    Ok(b.finish())
}

/// Evaluates an opaque multi-column [`BatchEvaluator`], verifying that the
/// returned mask has `batch.num_rows()` entries and converting NULL entries to
/// `false`.
pub(crate) fn eval_batch_evaluator(
    batch: &RecordBatch,
    evaluator: &dyn BatchEvaluator,
) -> Result<BooleanBuffer> {
    let mask = evaluator.evaluate(batch)?;
    if mask.len() != batch.num_rows() {
        return Err(ParquetError::InvalidInput(format!(
            "BatchEvaluator returned {} rows, expected {}",
            mask.len(),
            batch.num_rows()
        )));
    }
    Ok(boolean_array_to_buffer(&mask))
}

/// Converts a [`BooleanArray`] into a [`BooleanBuffer`], treating NULL entries
/// as `false`.
pub(crate) fn boolean_array_to_buffer(mask: &BooleanArray) -> BooleanBuffer {
    match mask.nulls() {
        None => mask.values().clone(),
        Some(nulls) => mask.values() & nulls.inner(),
    }
}

// ---------------------------------------------------------------------------
// Internal helpers

/// Returns a [`BooleanBuffer`] where bit `i` is `true` iff slot `i` is
/// logically NULL (accounting for `DataType::Null`, `ancestor_nulls`, own
/// `nulls`, and `DictionaryArray` null keys OR null dictionary values).
fn eval_is_null(array: &dyn Array, ancestor_nulls: Option<&NullBuffer>) -> BooleanBuffer {
    let len = array.len();
    if matches!(array.data_type(), DataType::Null) {
        return BooleanBuffer::new_set(len);
    }
    if let DataType::Dictionary(key_type, _) = array.data_type() {
        return match key_type.as_ref() {
            DataType::Int8 => dict_is_null::<Int8Type>(array, ancestor_nulls),
            DataType::Int16 => dict_is_null::<Int16Type>(array, ancestor_nulls),
            DataType::Int32 => dict_is_null::<Int32Type>(array, ancestor_nulls),
            DataType::Int64 => dict_is_null::<Int64Type>(array, ancestor_nulls),
            DataType::UInt8 => dict_is_null::<UInt8Type>(array, ancestor_nulls),
            DataType::UInt16 => dict_is_null::<UInt16Type>(array, ancestor_nulls),
            DataType::UInt32 => dict_is_null::<UInt32Type>(array, ancestor_nulls),
            DataType::UInt64 => dict_is_null::<UInt64Type>(array, ancestor_nulls),
            _ => BooleanBuffer::new_unset(len),
        };
    }
    match NullBuffer::union(array.nulls(), ancestor_nulls) {
        None => BooleanBuffer::new_unset(len),
        Some(valid) => !valid.inner(),
    }
}

fn dict_is_null<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
) -> BooleanBuffer {
    let dict = array
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .expect("dictionary downcast");
    let val_is_null = eval_is_null(dict.values().as_ref(), None);
    let key_valid = NullBuffer::union(dict.nulls(), ancestor_nulls);
    let len = dict.len();
    let mut b = BooleanBufferBuilder::new(len);
    for i in 0..len {
        if key_valid.as_ref().is_some_and(|n| n.is_null(i)) {
            b.append(true);
        } else {
            let k = dict.keys().value(i).as_usize();
            b.append(val_is_null.value(k));
        }
    }
    b.finish()
}

/// Evaluates `compiled` once on dictionary values and maps through keys.
fn eval_dict<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    compiled: &CompiledColumnPredicate,
) -> Result<BooleanBuffer> {
    let dict = array
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .expect("dictionary downcast");
    let val_mask = eval_column_predicate(dict.values().as_ref(), None, compiled)?;
    let key_valid = NullBuffer::union(dict.nulls(), ancestor_nulls);
    let null_allowed = compiled.null_allowed;
    let len = dict.len();
    let keys = dict.keys().values();
    let mut b = BooleanBufferBuilder::new(len);
    match key_valid {
        None => {
            for &raw_key in keys {
                let k = raw_key.as_usize();
                if k >= val_mask.len() {
                    return Err(ParquetError::General(format!(
                        "Dictionary key {k} out of bounds for dictionary of length {}",
                        val_mask.len()
                    )));
                }
                b.append(val_mask.value(k));
            }
        }
        Some(valid) => {
            for (i, &raw_key) in keys.iter().enumerate() {
                if valid.is_null(i) {
                    b.append(null_allowed);
                } else {
                    let k = raw_key.as_usize();
                    if k >= val_mask.len() {
                        return Err(ParquetError::General(format!(
                            "Dictionary key {k} out of bounds for dictionary of length {}",
                            val_mask.len()
                        )));
                    }
                    b.append(val_mask.value(k));
                }
            }
        }
    }
    Ok(b.finish())
}

/// Produces a shallow view of `array` incorporating `ancestor_nulls` without
/// mutating original buffers.
fn apply_ancestor_nulls(array: &ArrayRef, ancestor_nulls: Option<&NullBuffer>) -> ArrayRef {
    let Some(ancestor) = ancestor_nulls else {
        return Arc::clone(array);
    };
    if matches!(array.data_type(), DataType::Null) {
        return Arc::clone(array);
    }
    let combined = NullBuffer::union(array.nulls(), Some(ancestor));
    let data = array
        .to_data()
        .into_builder()
        .nulls(combined)
        .build()
        .expect("applying ancestor nulls produces valid ArrayData");
    make_array(data)
}

fn scale_ord_pred_days_to_ms(pred: &OrdPred<i32>) -> OrdPred<i64> {
    let scale = |d: i32| i64::from(d) * MS_PER_DAY_I64;
    match pred {
        OrdPred::Eq(d) => OrdPred::Eq(scale(*d)),
        OrdPred::NotEq(d) => OrdPred::NotEq(scale(*d)),
        OrdPred::Range { lower, upper } => OrdPred::Range {
            lower: lower.map(scale),
            upper: upper.map(scale),
        },
        OrdPred::In(ds) => OrdPred::In(ds.iter().copied().map(scale).collect()),
        OrdPred::NotIn(ds) => OrdPred::NotIn(ds.iter().copied().map(scale).collect()),
    }
}

fn eval_ord_prim<T>(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &OrdPred<T::Native>,
) -> Result<BooleanBuffer>
where
    T: ArrowPrimitiveType,
    T::Native: Ord + Copy,
{
    let a = array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("primitive downcast");
    let values = a.values();
    Ok(eval_ord_slice(
        a.len(),
        a.nulls(),
        ancestor_nulls,
        null_allowed,
        pred,
        |i| values[i],
    ))
}

#[inline]
fn match_ord<T: Ord>(v: T, pred: &OrdPred<T>) -> bool {
    match pred {
        OrdPred::Eq(rhs) => v == *rhs,
        OrdPred::NotEq(rhs) => v != *rhs,
        OrdPred::Range { lower, upper } => {
            lower.as_ref().is_none_or(|lo| v >= *lo) && upper.as_ref().is_none_or(|hi| v <= *hi)
        }
        OrdPred::In(set) => set.binary_search(&v).is_ok(),
        OrdPred::NotIn(set) => set.binary_search(&v).is_err(),
    }
}

fn eval_ord_slice<T: Ord>(
    len: usize,
    own_nulls: Option<&NullBuffer>,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &OrdPred<T>,
    get: impl Fn(usize) -> T,
) -> BooleanBuffer {
    let mut b = BooleanBufferBuilder::new(len);
    match NullBuffer::union(own_nulls, ancestor_nulls) {
        None => {
            for i in 0..len {
                b.append(match_ord(get(i), pred));
            }
        }
        Some(valid) => {
            for i in 0..len {
                if valid.is_null(i) {
                    b.append(null_allowed);
                } else {
                    b.append(match_ord(get(i), pred));
                }
            }
        }
    }
    b.finish()
}

// ---------------------------------------------------------------------------
// SQL float evaluators (IEEE 754 operators directly — NEVER arrow_ord::cmp!)

#[inline]
fn match_f16(v: F16, pred: &FloatPred<F16>) -> bool {
    match pred {
        FloatPred::Eq(rhs) => v == *rhs,
        FloatPred::NotEq(rhs) => v != *rhs,
        FloatPred::Range { lower, upper } => {
            if v.is_nan() {
                return false;
            }
            let lo_ok = match lower {
                None => true,
                Some((lo, true)) => v >= *lo,
                Some((lo, false)) => v > *lo,
            };
            let hi_ok = match upper {
                None => true,
                Some((hi, true)) => v <= *hi,
                Some((hi, false)) => v < *hi,
            };
            lo_ok && hi_ok
        }
        FloatPred::In(set) => set.contains(&v),
        FloatPred::NotIn(set) => !set.contains(&v),
    }
}

#[inline]
fn match_f32(v: f32, pred: &FloatPred<f32>) -> bool {
    match pred {
        FloatPred::Eq(rhs) => v == *rhs,
        FloatPred::NotEq(rhs) => v != *rhs,
        FloatPred::Range { lower, upper } => {
            if v.is_nan() {
                return false;
            }
            let lo_ok = match lower {
                None => true,
                Some((lo, true)) => v >= *lo,
                Some((lo, false)) => v > *lo,
            };
            let hi_ok = match upper {
                None => true,
                Some((hi, true)) => v <= *hi,
                Some((hi, false)) => v < *hi,
            };
            lo_ok && hi_ok
        }
        FloatPred::In(set) => set.contains(&v),
        FloatPred::NotIn(set) => !set.contains(&v),
    }
}

#[inline]
fn match_f64(v: f64, pred: &FloatPred<f64>) -> bool {
    match pred {
        FloatPred::Eq(rhs) => v == *rhs,
        FloatPred::NotEq(rhs) => v != *rhs,
        FloatPred::Range { lower, upper } => {
            if v.is_nan() {
                return false;
            }
            let lo_ok = match lower {
                None => true,
                Some((lo, true)) => v >= *lo,
                Some((lo, false)) => v > *lo,
            };
            let hi_ok = match upper {
                None => true,
                Some((hi, true)) => v <= *hi,
                Some((hi, false)) => v < *hi,
            };
            lo_ok && hi_ok
        }
        FloatPred::In(set) => set.contains(&v),
        FloatPred::NotIn(set) => !set.contains(&v),
    }
}

fn eval_float16_slice(
    len: usize,
    own_nulls: Option<&NullBuffer>,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &FloatPred<F16>,
    values: &[F16],
) -> BooleanBuffer {
    let mut b = BooleanBufferBuilder::new(len);
    match NullBuffer::union(own_nulls, ancestor_nulls) {
        None => {
            for &v in &values[..len] {
                b.append(match_f16(v, pred));
            }
        }
        Some(valid) => {
            for (i, &v) in values[..len].iter().enumerate() {
                if valid.is_null(i) {
                    b.append(null_allowed);
                } else {
                    b.append(match_f16(v, pred));
                }
            }
        }
    }
    b.finish()
}

fn eval_float32_slice(
    len: usize,
    own_nulls: Option<&NullBuffer>,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &FloatPred<f32>,
    values: &[f32],
) -> BooleanBuffer {
    let mut b = BooleanBufferBuilder::new(len);
    match NullBuffer::union(own_nulls, ancestor_nulls) {
        None => {
            for &v in &values[..len] {
                b.append(match_f32(v, pred));
            }
        }
        Some(valid) => {
            for (i, &v) in values[..len].iter().enumerate() {
                if valid.is_null(i) {
                    b.append(null_allowed);
                } else {
                    b.append(match_f32(v, pred));
                }
            }
        }
    }
    b.finish()
}

fn eval_float64_slice(
    len: usize,
    own_nulls: Option<&NullBuffer>,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &FloatPred<f64>,
    values: &[f64],
) -> BooleanBuffer {
    let mut b = BooleanBufferBuilder::new(len);
    match NullBuffer::union(own_nulls, ancestor_nulls) {
        None => {
            for &v in &values[..len] {
                b.append(match_f64(v, pred));
            }
        }
        Some(valid) => {
            for (i, &v) in values[..len].iter().enumerate() {
                if valid.is_null(i) {
                    b.append(null_allowed);
                } else {
                    b.append(match_f64(v, pred));
                }
            }
        }
    }
    b.finish()
}

// ---------------------------------------------------------------------------
// Bytes / Utf8 evaluator

#[inline]
fn eval_bytes_pred(val: &[u8], pred: &BytesPred) -> bool {
    match pred {
        BytesPred::Eq(rhs) => val == rhs.as_ref(),
        BytesPred::NotEq(rhs) => val != rhs.as_ref(),
        BytesPred::Range { lower, upper } => {
            let lo_ok = match lower {
                None => true,
                Some((lo, true)) => val >= lo.as_ref(),
                Some((lo, false)) => val > lo.as_ref(),
            };
            let hi_ok = match upper {
                None => true,
                Some((hi, true)) => val <= hi.as_ref(),
                Some((hi, false)) => val < hi.as_ref(),
            };
            lo_ok && hi_ok
        }
        BytesPred::In(set) => set.binary_search_by(|b| b.as_ref().cmp(val)).is_ok(),
        BytesPred::NotIn(set) => set.binary_search_by(|b| b.as_ref().cmp(val)).is_err(),
        BytesPred::StartsWith(prefix) => val.starts_with(prefix.as_ref()),
        BytesPred::EndsWith(suffix) => val.ends_with(suffix.as_ref()),
    }
}

fn eval_bytes_slice<'a>(
    len: usize,
    own_nulls: Option<&NullBuffer>,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &BytesPred,
    get: impl Fn(usize) -> &'a [u8],
) -> BooleanBuffer {
    let mut b = BooleanBufferBuilder::new(len);
    match NullBuffer::union(own_nulls, ancestor_nulls) {
        None => {
            for i in 0..len {
                b.append(eval_bytes_pred(get(i), pred));
            }
        }
        Some(valid) => {
            for i in 0..len {
                if valid.is_null(i) {
                    b.append(null_allowed);
                } else {
                    b.append(eval_bytes_pred(get(i), pred));
                }
            }
        }
    }
    b.finish()
}
