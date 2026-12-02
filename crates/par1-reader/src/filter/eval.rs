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

use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::*;
use arrow_buffer::{ArrowNativeType, BooleanBuffer, BooleanBufferBuilder, Buffer, NullBuffer};
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_kernel::bitpack::low_bits;

#[cfg(test)]
use super::ColumnPredicate;
#[cfg(test)]
use super::compile::CompiledFilter;
use super::compile::{
    BytesPred, CompiledColumnPredicate, FloatPred, MS_PER_DAY_I64, OrdPred, TypedPredicate,
};
use super::{ArrayEvaluator, BatchEvaluator};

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
            eval_float_prim::<Float16Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Float32(pred), DataType::Float32) => {
            eval_float_prim::<Float32Type>(array, ancestor_nulls, null_allowed, pred)
        }
        (TypedPredicate::Float64(pred), DataType::Float64) => {
            eval_float_prim::<Float64Type>(array, ancestor_nulls, null_allowed, pred)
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
            Ok(eval_byte_array(a, ancestor_nulls, null_allowed, pred))
        }
        (TypedPredicate::Bytes(pred), DataType::LargeUtf8) => {
            let a = array.as_any().downcast_ref::<LargeStringArray>().unwrap();
            Ok(eval_byte_array(a, ancestor_nulls, null_allowed, pred))
        }
        (TypedPredicate::Bytes(pred), DataType::Utf8View) => {
            let a = array.as_any().downcast_ref::<StringViewArray>().unwrap();
            Ok(eval_byte_views(a, ancestor_nulls, null_allowed, pred))
        }
        (TypedPredicate::Bytes(pred), DataType::Binary) => {
            let a = array.as_any().downcast_ref::<BinaryArray>().unwrap();
            Ok(eval_byte_array(a, ancestor_nulls, null_allowed, pred))
        }
        (TypedPredicate::Bytes(pred), DataType::LargeBinary) => {
            let a = array.as_any().downcast_ref::<LargeBinaryArray>().unwrap();
            Ok(eval_byte_array(a, ancestor_nulls, null_allowed, pred))
        }
        (TypedPredicate::Bytes(pred), DataType::BinaryView) => {
            let a = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
            Ok(eval_byte_views(a, ancestor_nulls, null_allowed, pred))
        }
        (TypedPredicate::Bytes(pred), DataType::FixedSizeBinary(_)) => {
            let a = array
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap();
            Ok(eval_bytes_slice(
                len,
                WordValidity {
                    own: a.nulls(),
                    ancestor: ancestor_nulls,
                    null_allowed,
                },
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
#[cfg(test)]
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
    let nulls = WordValidity {
        own: a.nulls(),
        ancestor: ancestor_nulls,
        null_allowed,
    };
    Ok(match pred {
        OrdPred::Eq(rhs) => eval_words(values, nulls, |v| v == *rhs),
        OrdPred::NotEq(rhs) => eval_words(values, nulls, |v| v != *rhs),
        OrdPred::Range { lower, upper } => match (lower, upper) {
            (Some(lo), Some(hi)) => eval_words(values, nulls, |v| (v >= *lo) & (v <= *hi)),
            (Some(lo), None) => eval_words(values, nulls, |v| v >= *lo),
            (None, Some(hi)) => eval_words(values, nulls, |v| v <= *hi),
            (None, None) => eval_words(values, nulls, |_| true),
        },
        OrdPred::In(_) | OrdPred::NotIn(_) => eval_ord_slice(
            a.len(),
            a.nulls(),
            ancestor_nulls,
            null_allowed,
            pred,
            |i| values[i],
        ),
    })
}

#[derive(Clone, Copy)]
struct WordValidity<'a> {
    own: Option<&'a NullBuffer>,
    ancestor: Option<&'a NullBuffer>,
    null_allowed: bool,
}

#[inline]
fn comparison_word<T: Copy>(values: &[T], matches: &impl Fn(T) -> bool) -> u64 {
    values
        .iter()
        .enumerate()
        .fold(0, |word, (i, &v)| word | (u64::from(matches(v)) << i))
}

/// Compare physical slots, then overwrite matches for logical nulls. Reading
/// validity in chunks honors each bitmap's independent bit offset and avoids
/// materializing a combined validity buffer just to consume it once.
#[inline]
fn eval_words<T: Copy>(
    values: &[T],
    nulls: WordValidity<'_>,
    matches: impl Fn(T) -> bool,
) -> BooleanBuffer {
    let len = values.len();
    let (blocks, tail) = values.as_chunks::<64>();
    let mut words = Vec::with_capacity(len.div_ceil(64));
    words.extend(blocks.iter().map(|block| comparison_word(block, &matches)));
    if !tail.is_empty() {
        words.push(comparison_word(tail, &matches));
    }
    if nulls.own.is_some() || nulls.ancestor.is_some() {
        apply_word_validity(&mut words, nulls, len);
    }
    #[cfg(target_endian = "big")]
    for word in &mut words {
        *word = word.to_le();
    }
    BooleanBuffer::new(Buffer::from(words), 0, len)
}

fn apply_word_validity(words: &mut [u64], nulls: WordValidity<'_>, len: usize) {
    let null_fill = 0u64.wrapping_sub(u64::from(nulls.null_allowed));
    let apply = |word: &mut u64, valid: u64| {
        *word = (*word & valid) | (null_fill & !valid);
    };
    match (nulls.own, nulls.ancestor) {
        (Some(own), Some(ancestor)) => {
            let own = own.inner().bit_chunks();
            let ancestor = ancestor.inner().bit_chunks();
            for ((word, x), y) in words
                .iter_mut()
                .zip(own.iter_padded())
                .zip(ancestor.iter_padded())
            {
                apply(word, x & y);
            }
        }
        (Some(valid), None) | (None, Some(valid)) => {
            for (word, valid) in words
                .iter_mut()
                .zip(valid.inner().bit_chunks().iter_padded())
            {
                apply(word, valid);
            }
        }
        (None, None) => return,
    }
    if !len.is_multiple_of(64) {
        words[len / 64] &= low_bits((len % 64) as u32);
    }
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
    eval_rows(len, own_nulls, ancestor_nulls, null_allowed, |i| {
        match_ord(get(i), pred)
    })
}

fn eval_rows(
    len: usize,
    own_nulls: Option<&NullBuffer>,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    matches: impl Fn(usize) -> bool,
) -> BooleanBuffer {
    let mut b = BooleanBufferBuilder::new(len);
    match NullBuffer::union(own_nulls, ancestor_nulls) {
        None => {
            for i in 0..len {
                b.append(matches(i));
            }
        }
        Some(valid) => {
            for i in 0..len {
                b.append(if valid.is_null(i) {
                    null_allowed
                } else {
                    matches(i)
                });
            }
        }
    }
    b.finish()
}

// ---------------------------------------------------------------------------
// SQL float evaluators (IEEE 754 operators directly — NEVER arrow_ord::cmp!)

fn eval_float_prim<T>(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &FloatPred<T::Native>,
) -> Result<BooleanBuffer>
where
    T: ArrowPrimitiveType,
    T::Native: PartialOrd,
{
    let a = array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("primitive downcast");
    let values = a.values();
    let nulls = WordValidity {
        own: a.nulls(),
        ancestor: ancestor_nulls,
        null_allowed,
    };
    Ok(match pred {
        FloatPred::Eq(rhs) => eval_words(values, nulls, |v| v == *rhs),
        FloatPred::NotEq(rhs) => eval_words(values, nulls, |v| v != *rhs),
        // An ordered comparison fails for NaN even when the other bound is absent.
        FloatPred::Range { lower, upper } => match (lower, upper) {
            (Some((lo, true)), Some((hi, true))) => {
                eval_words(values, nulls, |v| (v >= *lo) & (v <= *hi))
            }
            (Some((lo, true)), Some((hi, false))) => {
                eval_words(values, nulls, |v| (v >= *lo) & (v < *hi))
            }
            (Some((lo, false)), Some((hi, true))) => {
                eval_words(values, nulls, |v| (v > *lo) & (v <= *hi))
            }
            (Some((lo, false)), Some((hi, false))) => {
                eval_words(values, nulls, |v| (v > *lo) & (v < *hi))
            }
            (Some((lo, true)), None) => eval_words(values, nulls, |v| v >= *lo),
            (Some((lo, false)), None) => eval_words(values, nulls, |v| v > *lo),
            (None, Some((hi, true))) => eval_words(values, nulls, |v| v <= *hi),
            (None, Some((hi, false))) => eval_words(values, nulls, |v| v < *hi),
            (None, None) => eval_words(values, nulls, |v| v.partial_cmp(&v).is_some()),
        },
        FloatPred::In(set) => eval_rows(a.len(), a.nulls(), ancestor_nulls, null_allowed, |i| {
            set.contains(&values[i])
        }),
        FloatPred::NotIn(set) => eval_rows(a.len(), a.nulls(), ancestor_nulls, null_allowed, |i| {
            !set.contains(&values[i])
        }),
    })
}

// ---------------------------------------------------------------------------
// Bytes / Utf8 evaluator

#[inline]
fn eval_bytes_pred(val: &[u8], pred: &BytesPred) -> bool {
    match pred {
        BytesPred::Eq(rhs) => val == rhs.as_ref(),
        BytesPred::NotEq(rhs) => val != rhs.as_ref(),
        BytesPred::Range { lower, upper } => match_bytes_range(val, lower.as_ref(), upper.as_ref()),
        BytesPred::In(set) => set.binary_search_by(|b| b.as_ref().cmp(val)).is_ok(),
        BytesPred::NotIn(set) => set.binary_search_by(|b| b.as_ref().cmp(val)).is_err(),
        BytesPred::StartsWith(prefix) => val.starts_with(prefix.as_ref()),
        BytesPred::EndsWith(suffix) => val.ends_with(suffix.as_ref()),
    }
}

#[inline]
fn match_bytes_range(
    val: &[u8],
    lower: Option<&(bytes::Bytes, bool)>,
    upper: Option<&(bytes::Bytes, bool)>,
) -> bool {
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

fn eval_byte_array<T: ByteArrayType>(
    array: &GenericByteArray<T>,
    ancestor: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &BytesPred,
) -> BooleanBuffer
where
    T::Native: AsRef<[u8]>,
{
    let nulls = WordValidity {
        own: array.nulls(),
        ancestor,
        null_allowed,
    };
    if let Some(want_empty) = empty_comparison(pred) {
        // The offsets are already sliced to this window (including the
        // terminal offset), so comparing neighbors doesn't touch value bytes.
        let offsets = array.value_offsets();
        return eval_byte_matches(array.len(), nulls, |i| {
            (offsets[i] == offsets[i + 1]) == want_empty
        });
    }
    eval_bytes_slice(array.len(), nulls, pred, |i| array.value(i).as_ref())
}

fn eval_byte_views<T: ByteViewType + ?Sized>(
    array: &GenericByteViewArray<T>,
    ancestor: Option<&NullBuffer>,
    null_allowed: bool,
    pred: &BytesPred,
) -> BooleanBuffer
where
    T::Native: AsRef<[u8]>,
{
    let nulls = WordValidity {
        own: array.nulls(),
        ancestor,
        null_allowed,
    };
    if let Some(want_empty) = empty_comparison(pred) {
        // Inline and external views both store byte length in the low 32 bits.
        return eval_words(array.views(), nulls, |v| {
            ((v & u128::from(u32::MAX)) == 0) == want_empty
        });
    }
    eval_bytes_slice(array.len(), nulls, pred, |i| array.value(i).as_ref())
}

fn empty_comparison(pred: &BytesPred) -> Option<bool> {
    match pred {
        BytesPred::Eq(rhs) if rhs.is_empty() => Some(true),
        BytesPred::NotEq(rhs) if rhs.is_empty() => Some(false),
        _ => None,
    }
}

fn eval_bytes_slice<'a>(
    len: usize,
    nulls: WordValidity<'_>,
    pred: &BytesPred,
    get: impl Fn(usize) -> &'a [u8],
) -> BooleanBuffer {
    match pred {
        BytesPred::Eq(rhs) => eval_byte_matches(len, nulls, |i| get(i) == rhs.as_ref()),
        BytesPred::NotEq(rhs) => eval_byte_matches(len, nulls, |i| get(i) != rhs.as_ref()),
        BytesPred::Range { lower, upper } => eval_byte_matches(len, nulls, |i| {
            match_bytes_range(get(i), lower.as_ref(), upper.as_ref())
        }),
        BytesPred::In(set) => eval_byte_matches(len, nulls, |i| {
            let val = get(i);
            set.binary_search_by(|b| b.as_ref().cmp(val)).is_ok()
        }),
        BytesPred::NotIn(set) => eval_byte_matches(len, nulls, |i| {
            let val = get(i);
            set.binary_search_by(|b| b.as_ref().cmp(val)).is_err()
        }),
        BytesPred::StartsWith(prefix) => {
            eval_byte_matches(len, nulls, |i| get(i).starts_with(prefix))
        }
        BytesPred::EndsWith(suffix) => eval_byte_matches(len, nulls, |i| get(i).ends_with(suffix)),
    }
}

#[inline]
fn eval_byte_matches(
    len: usize,
    nulls: WordValidity<'_>,
    matches: impl Fn(usize) -> bool,
) -> BooleanBuffer {
    let pack = |start, count| {
        (0..count).fold(0, |word, bit| {
            word | (u64::from(matches(start + bit)) << bit)
        })
    };
    let full = len / 64;
    let tail = len % 64;
    let mut words = Vec::with_capacity(len.div_ceil(64));
    words.extend((0..full).map(|i| pack(i * 64, 64)));
    if tail != 0 {
        words.push(pack(full * 64, tail));
    }
    // Arrow byte values at null slots are well-defined; replace their results
    // with null_allowed, honoring both independently sliced validity bitmaps.
    if nulls.own.is_some() || nulls.ancestor.is_some() {
        apply_word_validity(&mut words, nulls, len);
    }
    #[cfg(target_endian = "big")]
    for word in &mut words {
        *word = word.to_le();
    }
    BooleanBuffer::new(Buffer::from(words), 0, len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    use crate::filter::compile::{F16, PruningCapabilities, ResolvedTarget};

    #[test]
    fn byte_masks_match_row_evaluation_on_sliced_arrays() {
        let pattern = [
            Some(""),
            Some("é"),
            None,
            Some("a long external view"),
            Some("ab"),
        ];
        let text: Vec<_> = (0..149)
            .map(|i| pattern[(i ^ (i / 7)) % pattern.len()])
            .collect();
        let bytes = || text.iter().map(|s| s.map(str::as_bytes));
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter(text.iter().copied())),
            Arc::new(LargeStringArray::from_iter(text.iter().copied())),
            Arc::new(StringViewArray::from_iter(text.iter().copied())),
            Arc::new(BinaryArray::from_iter(bytes())),
            Arc::new(LargeBinaryArray::from_iter(bytes())),
            Arc::new(BinaryViewArray::from_iter(bytes())),
        ];
        let b = Bytes::from_static;
        let preds = [
            BytesPred::Eq(Bytes::new()),
            BytesPred::NotEq(Bytes::new()),
            BytesPred::Eq(b(b"ab")),
            BytesPred::NotEq(b(b"ab")),
            BytesPred::Range {
                lower: Some((b(b"a"), false)),
                upper: Some((b(b"ab"), true)),
            },
            BytesPred::In(vec![Bytes::new(), b(b"ab")]),
            BytesPred::NotIn(vec![Bytes::new(), b(b"ab")]),
            BytesPred::StartsWith(b(b"a")),
            BytesPred::EndsWith(b(b"view")),
        ];
        let parent = NullBuffer::new((0..149).map(|i| i % 7 != 1).collect());
        for array in arrays {
            for pred in &preds {
                let mut compiled = CompiledColumnPredicate {
                    target: ResolvedTarget {
                        leaf: 0,
                        root_index: 0,
                        struct_path: Vec::new(),
                        has_nullable_struct_ancestor: false,
                        arrow_type: array.data_type().clone(),
                        lossy: None,
                    },
                    predicate: TypedPredicate::Bytes(pred.clone()),
                    null_allowed: false,
                    capabilities: PruningCapabilities::NONE,
                };
                for (offset, len) in [(0, 0), (1, 1), (3, 63), (7, 64), (9, 65), (11, 129)] {
                    let sliced = array.slice(offset, len);
                    let validity = parent.slice(offset + 2, len);
                    for ancestor in [None, Some(&validity)] {
                        for null_allowed in [false, true] {
                            compiled.null_allowed = null_allowed;
                            let expected: BooleanBuffer = (0..len)
                                .map(|i| {
                                    if ancestor.is_some_and(|n| n.is_null(i)) {
                                        null_allowed
                                    } else {
                                        text[offset + i].map_or(null_allowed, |s| {
                                            eval_bytes_pred(s.as_bytes(), pred)
                                        })
                                    }
                                })
                                .collect();
                            let got = eval_column_predicate(sliced.as_ref(), ancestor, &compiled)
                                .unwrap();
                            assert_eq!(
                                got,
                                expected,
                                "{:?} {pred:?} offset={offset} len={len} null_allowed={null_allowed}",
                                array.data_type()
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_windows<T: ArrowPrimitiveType>(
        pattern: &[T::Native],
        reference: impl Fn(T::Native) -> bool,
        evaluate: impl Fn(&PrimitiveArray<T>, Option<&NullBuffer>, bool) -> BooleanBuffer,
    ) {
        let total = 149;
        let values = (0..total).map(|i| pattern[(i ^ (i / 7)) % pattern.len()]);
        let values = values.collect::<Vec<_>>();
        let own = NullBuffer::new((0..total).map(|i| i % 5 != 2).collect());
        let ancestor = NullBuffer::new((0..total).map(|i| i % 7 != 4).collect());
        for offset in [0, 1, 3, 9] {
            for len in [0, 1, 7, 8, 63, 64, 65, 127, 128, 129] {
                let parent = ancestor.slice(offset + 2, len);
                for own in [None, Some(own.clone())] {
                    let array = PrimitiveArray::<T>::new(values.clone().into(), own);
                    let array = array.slice(offset, len);
                    for parent in [None, Some(&parent)] {
                        for null_allowed in [false, true] {
                            let expected: BooleanBuffer = (0..len)
                                .map(|i| {
                                    if array.is_null(i) || parent.is_some_and(|n| n.is_null(i)) {
                                        null_allowed
                                    } else {
                                        reference(array.value(i))
                                    }
                                })
                                .collect();
                            let actual = evaluate(&array, parent, null_allowed);
                            assert_eq!(
                                actual, expected,
                                "offset={offset}, len={len}, null_allowed={null_allowed}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_ord<T: ArrowPrimitiveType>(pattern: &[T::Native])
    where
        T::Native: Ord,
    {
        let [min, max, lo, hi, ..] = *pattern else {
            panic!("short pattern")
        };
        for pred in [
            OrdPred::Eq(min),
            OrdPred::NotEq(max),
            OrdPred::Range {
                lower: Some(lo),
                upper: Some(hi),
            },
            OrdPred::Range {
                lower: Some(max),
                upper: None,
            },
            OrdPred::Range {
                lower: None,
                upper: Some(min),
            },
            OrdPred::In(vec![lo, hi]),
            OrdPred::NotIn(vec![min, max]),
        ] {
            check_windows::<T>(
                pattern,
                |v| match_ord(v, &pred),
                |array, ancestor, null_allowed| {
                    eval_ord_prim::<T>(array, ancestor, null_allowed, &pred).unwrap()
                },
            );
        }
    }

    #[test]
    fn ordered_word_masks_match_row_evaluation() {
        check_ord::<Int64Type>(&[i64::MIN, i64::MAX, -2, 2, -3, -1, 0, 1, 3]);
        check_ord::<UInt64Type>(&[0, u64::MAX, i64::MAX as u64, 1 << 63, 1, (1 << 63) + 1]);
        check_ord::<Int32Type>(&[i32::MIN, i32::MAX, -2, 2, -3, -1, 0, 1, 3]);
        check_ord::<UInt32Type>(&[0, u32::MAX, i32::MAX as u32, 1 << 31, 1, (1 << 31) + 1]);
    }

    fn check_float<T: ArrowPrimitiveType>(pattern: &[T::Native], is_nan: impl Fn(T::Native) -> bool)
    where
        T::Native: PartialOrd,
    {
        let [neg_zero, pos_zero, one, ..] = *pattern else {
            panic!("short pattern")
        };
        let eq = FloatPred::Eq(pos_zero);
        let neq = FloatPred::NotEq(neg_zero);
        let (in_set, not_in_set) = (
            FloatPred::In(vec![pos_zero, one]),
            FloatPred::NotIn(vec![pos_zero, one]),
        );
        let lower = [None, Some((neg_zero, true)), Some((pos_zero, false))];
        let upper = [None, Some((one, true)), Some((one, false))];
        let ranges = lower
            .into_iter()
            .flat_map(|lower| upper.map(|upper| FloatPred::Range { lower, upper }));
        for pred in [eq, neq, in_set, not_in_set].into_iter().chain(ranges) {
            check_windows::<T>(
                pattern,
                |v| match &pred {
                    FloatPred::Eq(rhs) => v == *rhs,
                    FloatPred::NotEq(rhs) => v != *rhs,
                    FloatPred::In(set) => set.contains(&v),
                    FloatPred::NotIn(set) => !set.contains(&v),
                    FloatPred::Range { lower, upper } => {
                        !is_nan(v)
                            && lower.is_none_or(|(lo, incl)| if incl { v >= lo } else { v > lo })
                            && upper.is_none_or(|(hi, incl)| if incl { v <= hi } else { v < hi })
                    }
                },
                |array, ancestor, null_allowed| {
                    eval_float_prim::<T>(array, ancestor, null_allowed, &pred).unwrap()
                },
            );
        }
    }

    #[test]
    fn float_word_masks_match_row_evaluation() {
        check_float::<Float16Type>(
            &[
                F16::NEG_ZERO,
                F16::ZERO,
                F16::ONE,
                F16::NEG_ONE,
                F16::INFINITY,
                F16::NEG_INFINITY,
                F16::from_bits(0x7e31),
                F16::from_bits(0xfd23),
            ],
            F16::is_nan,
        );
        check_float::<Float32Type>(
            &[
                -0.0,
                0.0,
                1.0,
                -1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0x7fc0_0031),
                f32::from_bits(0xff80_0123),
            ],
            f32::is_nan,
        );
        check_float::<Float64Type>(
            &[
                -0.0,
                0.0,
                1.0,
                -1.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::from_bits(0x7ff8_0000_0000_0031),
                f64::from_bits(0xfff0_0000_0000_0123),
            ],
            f64::is_nan,
        );
    }
}
