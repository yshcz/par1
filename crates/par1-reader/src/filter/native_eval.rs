//! Residual predicates over native column windows.

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{BitChunks, get_bit};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Int256, Scalar, Values};
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrBatch, IrColumn, IrNulls, Mask};

use super::compile::{CompiledColumnPredicate, FloatPred, OrdPred, TypedPredicate};
use super::eval::{comparison_word, eval_bytes_pred, match_ord, scale_ord_pred_days_to_ms};
use super::{IrBatchEvaluator, IrColumnEvaluator};
use crate::metadata::value_types::F16;

/// A struct leaf window. The leaf's own offset and validity remain independent
/// of the enclosing structs. No leaf buffers are cloned to evaluate it.
pub(crate) struct LeafWindow<'a> {
    pub(crate) column: &'a IrColumn,
    pub(crate) start: usize,
    pub(crate) len: usize,
    ancestors: Option<Ancestors<'a>>,
}

enum Ancestors<'a> {
    Borrowed(Mask<'a>),
    Combined(Bitmap),
}

impl Ancestors<'_> {
    fn mask(&self) -> Mask<'_> {
        match self {
            Self::Borrowed(mask) => *mask,
            Self::Combined(bits) => bits.mask(),
        }
    }
}

pub(crate) fn struct_leaf<'a>(mut column: &'a IrColumn, path: &[usize]) -> Result<LeafWindow<'a>> {
    let len = column.len();
    let mut start = 0;
    let mut ancestors: Option<Ancestors<'_>> = None;
    for &child in path {
        let C::Struct(children) = column.data() else {
            return Err(layout_error());
        };
        if let Some(own) = validity(column, start, len)? {
            ancestors = Some(match &ancestors {
                Some(previous) => Ancestors::Combined(pack_words(
                    len,
                    words(Some(own))
                        .zip(words(Some(previous.mask())))
                        .map(|(a, b)| a & b),
                )),
                None => Ancestors::Borrowed(own),
            });
        }
        start += column.offset();
        column = children.get(child).ok_or_else(layout_error)?;
    }
    Ok(LeafWindow {
        column,
        start,
        len,
        ancestors,
    })
}

pub(crate) fn eval_column(
    column: &IrColumn,
    ancestor: Option<Mask<'_>>,
    compiled: &CompiledColumnPredicate,
) -> Result<Bitmap> {
    eval_predicate(
        column,
        0,
        column.len(),
        ancestor,
        &compiled.predicate,
        compiled.null_allowed,
    )
}

impl LeafWindow<'_> {
    pub(crate) fn ancestor_mask(&self) -> Option<Mask<'_>> {
        self.ancestors.as_ref().map(Ancestors::mask)
    }

    pub(crate) fn eval(&self, compiled: &CompiledColumnPredicate) -> Result<Bitmap> {
        eval_predicate(
            self.column,
            self.start,
            self.len,
            self.ancestor_mask(),
            &compiled.predicate,
            compiled.null_allowed,
        )
    }
}

pub(crate) fn eval_column_evaluator(
    column: &IrColumn,
    data_type: &DataType,
    ancestor: Option<Mask<'_>>,
    evaluator: &dyn IrColumnEvaluator,
) -> Result<Bitmap> {
    // If ancestors mask this leaf, expose that fact to the callback as
    // validity while preserving the original value buffers for later output.
    let effective = ancestor
        .filter(|v| v.null_count() != 0)
        .filter(|_| !matches!(column.data(), C::Null))
        .map(|v| apply_ancestor(column, v))
        .transpose()?;
    let pass = evaluator.evaluate(effective.as_ref().unwrap_or(column), data_type)?;
    check_mask_len(&pass, column.len())?;
    let fill = if evaluator.null_matches() {
        u64::MAX
    } else {
        0
    };
    if matches!(column.data(), C::Dictionary { .. }) {
        let is_null = eval_predicate(
            column,
            0,
            column.len(),
            ancestor,
            &TypedPredicate::IsNull,
            false,
        )?;
        if is_null.count_set() == 0 {
            return Ok(pass);
        }
        return Ok(pack_words(
            column.len(),
            words(Some(pass.mask()))
                .zip(words(Some(is_null.mask())))
                .map(|(p, n)| (p & !n) | (fill & n)),
        ));
    }
    if matches!(column.data(), C::Null) {
        return Ok(constant(column.len(), fill != 0));
    }
    let valid = Validity {
        own: validity(column, 0, column.len())?,
        ancestor,
        null_allowed: fill != 0,
    };
    if valid.own.is_none() && valid.ancestor.is_none() {
        Ok(pass)
    } else {
        Ok(valid.apply(column.len(), words(Some(pass.mask()))))
    }
}

fn apply_ancestor(column: &IrColumn, ancestor: Mask<'_>) -> Result<IrColumn> {
    let (data, offset, len, own) = column.clone_shared()?.into_parts();
    let valid = Validity {
        own: own.as_ref().map(IrNulls::mask),
        ancestor: Some(ancestor),
        null_allowed: false,
    };
    if let C::Dictionary { keys, values } = data {
        let (keys, key_at, _, key_valid) = keys.slice(offset, len)?.into_parts();
        let combined = pack_words(
            len,
            valid
                .words()
                .zip(words(key_valid.as_ref().map(IrNulls::mask)))
                .map(|(a, b)| a & b),
        );
        let keys = IrColumn::new(keys, key_at, len, Some(IrNulls::from_valid_bits(combined)))?;
        return Ok(IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values,
            },
            0,
            len,
            None,
        )?);
    }
    let combined = pack_words(len, valid.words());
    Ok(IrColumn::new(
        data,
        offset,
        len,
        Some(IrNulls::from_valid_bits(combined)),
    )?)
}

pub(crate) fn eval_batch_evaluator(
    batch: &IrBatch,
    evaluator: &dyn IrBatchEvaluator,
) -> Result<Bitmap> {
    let pass = evaluator.evaluate(batch)?;
    check_mask_len(&pass, batch.row_count())?;
    Ok(pass)
}

fn check_mask_len(pass: &Bitmap, expected: usize) -> Result<()> {
    if pass.len() != expected {
        return Err(ParquetError::InvalidInput(format!(
            "Predicate returned {} rows, expected {expected}",
            pass.len()
        )));
    }
    Ok(())
}

fn layout_error() -> ParquetError {
    ParquetError::General("Filter input does not match its native column layout".into())
}

fn validity(column: &IrColumn, start: usize, len: usize) -> Result<Option<Mask<'_>>> {
    let end = start.checked_add(len).ok_or_else(layout_error)?;
    if end > column.len() {
        return Err(layout_error());
    }
    Ok(match column.nulls() {
        Some(v) if v.null_count() != 0 => Some(v.mask().window(start, len)?),
        _ => None,
    })
}

fn words(mask: Option<Mask<'_>>) -> impl Iterator<Item = u64> + use<'_> {
    let mut chunks = mask.map(|m| {
        let chunks = BitChunks::new(m.bytes(), m.offset(), m.len());
        chunks
            .iter()
            .chain(std::iter::once(chunks.remainder_bits()))
    });
    std::iter::from_fn(move || {
        Some(
            chunks
                .as_mut()
                .map_or(u64::MAX, |it| it.next().unwrap_or(0)),
        )
    })
}

fn pack_words(len: usize, words: impl Iterator<Item = u64>) -> Bitmap {
    let mut builder = BitBufferBuilder::new(len);
    for (start, word) in (0..len).step_by(64).zip(words) {
        builder.append_word(word, 64.min(len - start));
    }
    builder.finish_bitmap()
}

fn constant(len: usize, pass: bool) -> Bitmap {
    let mut builder = BitBufferBuilder::new(len);
    builder.append_n(len, pass);
    builder.finish_bitmap()
}

#[derive(Copy, Clone)]
struct Validity<'a> {
    own: Option<Mask<'a>>,
    ancestor: Option<Mask<'a>>,
    null_allowed: bool,
}

impl Validity<'_> {
    fn words(self) -> impl Iterator<Item = u64> {
        words(self.own)
            .zip(words(self.ancestor))
            .map(|(a, b)| a & b)
    }

    fn at(self, row: usize) -> bool {
        self.own.is_none_or(|v| v.is_valid(row)) && self.ancestor.is_none_or(|v| v.is_valid(row))
    }

    fn apply(self, len: usize, pass: impl Iterator<Item = u64>) -> Bitmap {
        if self.own.is_none() && self.ancestor.is_none() {
            return pack_words(len, pass);
        }
        let null_fill = if self.null_allowed { u64::MAX } else { 0 };
        pack_words(
            len,
            pass.zip(self.words())
                .map(|(pass, valid)| (pass & valid) | (null_fill & !valid)),
        )
    }

    fn rows(self, len: usize, matches: impl Fn(usize) -> Result<bool>) -> Result<Bitmap> {
        let mut builder = BitBufferBuilder::new(len);
        for i in 0..len {
            builder.append(if self.at(i) {
                matches(i)?
            } else {
                self.null_allowed
            });
        }
        Ok(builder.finish_bitmap())
    }
}

fn slice<T: Scalar>(values: &Values<T>, offset: usize, len: usize) -> Result<&[T]> {
    values
        .as_slice()?
        .get(offset..offset + len)
        .ok_or_else(layout_error)
}

fn eval_ord<T: Ord + Copy>(values: &[T], valid: Validity<'_>, predicate: &OrdPred<T>) -> Bitmap {
    // Pick the comparison once for the entire slice, not once per slot.
    match predicate {
        OrdPred::Eq(v) => compare_words(values, valid, |x| x == *v),
        OrdPred::NotEq(v) => compare_words(values, valid, |x| x != *v),
        OrdPred::Range {
            lower: Some(lo),
            upper: Some(hi),
        } => compare_words(values, valid, |x| (x >= *lo) & (x <= *hi)),
        OrdPred::Range {
            lower: Some(lo),
            upper: None,
        } => compare_words(values, valid, |x| x >= *lo),
        OrdPred::Range {
            lower: None,
            upper: Some(hi),
        } => compare_words(values, valid, |x| x <= *hi),
        OrdPred::Range {
            lower: None,
            upper: None,
        } => compare_words(values, valid, |_| true),
        OrdPred::In(set) => compare_words(values, valid, |x| set.binary_search(&x).is_ok()),
        OrdPred::NotIn(set) => compare_words(values, valid, |x| set.binary_search(&x).is_err()),
    }
}

fn compare_words<T: Copy>(
    values: &[T],
    valid: Validity<'_>,
    matches: impl Fn(T) -> bool,
) -> Bitmap {
    let (blocks, tail) = values.as_chunks::<64>();
    valid.apply(
        values.len(),
        blocks
            .iter()
            .map(|block| comparison_word(block, &matches))
            .chain((!tail.is_empty()).then(|| comparison_word(tail, &matches))),
    )
}

fn eval_float<T: PartialOrd, U: Copy>(
    values: &[U],
    valid: Validity<'_>,
    p: &FloatPred<T>,
    map: impl Fn(U) -> T,
) -> Bitmap {
    macro_rules! cmp {
        ($f:expr) => {
            compare_words(values, valid, |x| ($f)(map(x)))
        };
    }
    match p {
        FloatPred::Eq(v) => cmp!(|x| x == *v),
        FloatPred::NotEq(v) => cmp!(|x| x != *v),
        FloatPred::Range { lower, upper } => match (lower, upper) {
            (Some((lo, true)), Some((hi, true))) => cmp!(|x| (x >= *lo) & (x <= *hi)),
            (Some((lo, true)), Some((hi, false))) => cmp!(|x| (x >= *lo) & (x < *hi)),
            (Some((lo, false)), Some((hi, true))) => cmp!(|x| (x > *lo) & (x <= *hi)),
            (Some((lo, false)), Some((hi, false))) => cmp!(|x| (x > *lo) & (x < *hi)),
            (Some((lo, true)), None) => cmp!(|x| x >= *lo),
            (Some((lo, false)), None) => cmp!(|x| x > *lo),
            (None, Some((hi, true))) => cmp!(|x| x <= *hi),
            (None, Some((hi, false))) => cmp!(|x| x < *hi),
            (None, None) => cmp!(|x: T| x.partial_cmp(&x).is_some()),
        },
        FloatPred::In(set) => cmp!(|x| set.contains(&x)),
        FloatPred::NotIn(set) => cmp!(|x| !set.contains(&x)),
    }
}

fn eval_predicate(
    column: &IrColumn,
    start: usize,
    len: usize,
    ancestor: Option<Mask<'_>>,
    pred: &TypedPredicate,
    null_allowed: bool,
) -> Result<Bitmap> {
    use TypedPredicate as P;
    match pred {
        P::AlwaysTrue => return Ok(constant(len, true)),
        P::AlwaysFalse => return Ok(constant(len, false)),
        P::IsNotNull if null_allowed => return Ok(constant(len, true)),
        _ => {}
    }
    let valid = Validity {
        own: validity(column, start, len)?,
        ancestor,
        null_allowed,
    };
    let offset = column.offset() + start;
    if let C::Dictionary { keys, values } = column.data() {
        let pass = eval_predicate(values, 0, values.len(), None, pred, null_allowed)?;
        return map_dictionary(
            keys,
            offset,
            len,
            valid,
            &pass,
            matches!(pred, P::IsNull) || null_allowed,
        );
    }
    if matches!(column.data(), C::Null) {
        return Ok(constant(len, matches!(pred, P::IsNull) || null_allowed));
    }
    macro_rules! lanes {
        ($v:expr, $p:expr) => {
            eval_ord(slice($v, offset, len)?, valid, $p)
        };
    }
    Ok(match (pred, column.data()) {
        (P::IsNull, _) => pack_words(len, valid.words().map(|word| !word)),
        (P::IsNotNull, _) => pack_words(len, valid.words()),
        (P::Bool(p), C::Boolean(v)) => {
            valid.rows(len, |i| Ok(match_ord(get_bit(v.bytes(), offset + i), p)))?
        }
        (P::Int8(p), C::Int8(v)) => lanes!(v, p),
        (P::Int16(p), C::Int16(v)) => lanes!(v, p),
        (P::Int32(p), C::Int32(v) | C::YearMonth(v)) | (P::Decimal32(p), C::Int32(v)) => {
            lanes!(v, p)
        }
        (P::Int64(p) | P::Decimal64(p), C::Int64(v)) => lanes!(v, p),
        (P::Date64FromDays(p), C::Int64(v)) => lanes!(v, &scale_ord_pred_days_to_ms(p)),
        (P::UInt8(p), C::UInt8(v)) => lanes!(v, p),
        (P::UInt16(p), C::UInt16(v)) => lanes!(v, p),
        (P::UInt32(p), C::UInt32(v)) => lanes!(v, p),
        (P::UInt64(p), C::UInt64(v)) => lanes!(v, p),
        (P::Float16(p), C::Float16(v)) => {
            eval_float(slice(v, offset, len)?, valid, p, F16::from_bits)
        }
        (P::Float32(p), C::Float32(v)) => eval_float(slice(v, offset, len)?, valid, p, |x| x),
        (P::Float64(p), C::Float64(v)) => eval_float(slice(v, offset, len)?, valid, p, |x| x),
        (P::Decimal128(p), C::Decimal128(v)) => lanes!(v, p),
        (P::Decimal256(p), C::Decimal256(v)) => {
            let arrow_bits = |x: Int256| arrow_buffer::i256::from_parts(x.low, x.high);
            compare_words(slice(v, offset, len)?, valid, |x| {
                match_ord(arrow_bits(x), p)
            })
        }
        (P::Bytes(p), C::Binary { offsets, values }) => valid.rows(len, |i| {
            let at = offset + i;
            let b = offsets.get(at)?.ok_or_else(layout_error)?;
            let e = offsets.get(at + 1)?.ok_or_else(layout_error)?;
            Ok(eval_bytes_pred(
                values.bytes().get(b..e).ok_or_else(layout_error)?,
                p,
            ))
        })?,
        (P::Bytes(p), C::View { views, buffers }) => {
            let views = slice(views, offset, len)?;
            valid.rows(len, |i| {
                let bits = views[i].to_le_bytes();
                let n = u32::from_le_bytes(bits[..4].try_into().unwrap()) as usize;
                let value = if n <= 12 {
                    &bits[4..4 + n]
                } else {
                    let buffer = u32::from_le_bytes(bits[8..12].try_into().unwrap()) as usize;
                    let at = u32::from_le_bytes(bits[12..].try_into().unwrap()) as usize;
                    let end = at.checked_add(n).ok_or_else(layout_error)?;
                    buffers
                        .get(buffer)
                        .and_then(|b| b.bytes().get(at..end))
                        .ok_or_else(layout_error)?
                };
                Ok(eval_bytes_pred(value, p))
            })?
        }
        (P::Bytes(p), C::FixedSizeBinary { width, values }) => valid.rows(len, |i| {
            let at = (offset + i) * width;
            Ok(eval_bytes_pred(&values.bytes()[at..at + width], p))
        })?,
        (P::Bytes(p), C::DayTime(v)) => {
            let values = slice(v, offset, len)?;
            valid.rows(len, |i| {
                let mut bytes = [0; 8];
                bytes[..4].copy_from_slice(&values[i].days.to_le_bytes());
                bytes[4..].copy_from_slice(&values[i].milliseconds.to_le_bytes());
                Ok(eval_bytes_pred(&bytes, p))
            })?
        }
        _ => return Err(layout_error()),
    })
}

fn map_dictionary(
    keys: &IrColumn,
    offset: usize,
    len: usize,
    outer: Validity<'_>,
    pass: &Bitmap,
    null_passes: bool,
) -> Result<Bitmap> {
    let mask = pass.mask();
    let key_valid = validity(keys, offset, len)?;
    let at = keys.offset() + offset;
    macro_rules! map {
        ($v:expr) => {{
            let keys = slice($v, at, len)?;
            let mut out = BitBufferBuilder::new(len);
            for (i, &key) in keys.iter().enumerate() {
                let pass = if outer.at(i) && key_valid.is_none_or(|m| m.is_valid(i)) {
                    let key = usize::try_from(key).map_err(|_| layout_error())?;
                    if key >= mask.len() {
                        return Err(layout_error());
                    }
                    mask.is_valid(key)
                } else {
                    null_passes
                };
                out.append(pass);
            }
            out.finish_bitmap()
        }};
    }
    Ok(match keys.data() {
        C::Int8(v) => map!(v),
        C::Int16(v) => map!(v),
        C::Int32(v) => map!(v),
        C::Int64(v) => map!(v),
        C::UInt8(v) => map!(v),
        C::UInt16(v) => map!(v),
        C::UInt32(v) => map!(v),
        C::UInt64(v) => map!(v),
        _ => return Err(layout_error()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use par1_ir::schema::Schema;
    use std::sync::Arc;

    fn bits(input: impl IntoIterator<Item = bool>) -> Bitmap {
        let mut b = BitBufferBuilder::new(0);
        for pass in input {
            b.append(pass);
        }
        b.finish_bitmap()
    }

    fn valid(input: impl IntoIterator<Item = bool>) -> Option<IrNulls> {
        Some(IrNulls::from_valid_bits(bits(input)))
    }

    fn actual(bitmap: &Bitmap) -> Vec<bool> {
        let mask = bitmap.mask();
        (0..mask.len()).map(|i| mask.is_valid(i)).collect()
    }

    #[test]
    fn primitive_words_preserve_independent_bitmap_windows() {
        let len = 137;
        let own = bits((0..len + 3).map(|i| i % 5 != 0))
            .slice(3, len)
            .unwrap();
        let ancestor = bits((0..len + 7).map(|i| i % 11 != 0))
            .slice(7, len)
            .unwrap();
        let column = IrColumn::new(
            C::Int32(Values::Owned((0..200).collect())),
            13,
            len,
            Some(IrNulls::from_valid_bits(own)),
        )
        .unwrap();
        let pred = TypedPredicate::Int32(OrdPred::Range {
            lower: Some(22),
            upper: Some(110),
        });
        for null_passes in [false, true] {
            let pass =
                eval_predicate(&column, 0, len, Some(ancestor.mask()), &pred, null_passes).unwrap();
            let expected: Vec<_> = (0..len)
                .map(|i| {
                    if (i + 3) % 5 == 0 || (i + 7) % 11 == 0 {
                        null_passes
                    } else {
                        (22..=110).contains(&(i + 13))
                    }
                })
                .collect();
            assert_eq!(actual(&pass), expected);
            assert_eq!(
                pass.count_set(),
                expected.into_iter().filter(|&x| x).count()
            );
        }
    }

    #[test]
    fn struct_windows_accumulate_offsets_and_parent_validity() {
        let leaf = IrColumn::new(C::Int32(Values::Owned((10..20).collect())), 1, 7, None).unwrap();
        let inner = IrColumn::new(
            C::Struct(vec![leaf]),
            1,
            6,
            valid([true, true, false, true, true, true]),
        )
        .unwrap();
        let outer =
            IrColumn::new(C::Struct(vec![inner]), 2, 3, valid([true, false, true])).unwrap();
        let view = struct_leaf(&outer, &[0, 0]).unwrap();
        let pred = TypedPredicate::Int32(OrdPred::Eq(16));
        let pass = eval_predicate(
            view.column,
            view.start,
            view.len,
            view.ancestor_mask(),
            &pred,
            false,
        )
        .unwrap();
        assert_eq!(actual(&pass), [false, false, true]);
        let nulls = eval_predicate(
            view.column,
            view.start,
            view.len,
            view.ancestor_mask(),
            &TypedPredicate::IsNull,
            false,
        )
        .unwrap();
        assert_eq!(actual(&nulls), [true, true, false]);
    }

    #[test]
    fn dictionary_logical_nulls_include_ancestor_key_and_value() {
        let keys = IrColumn::new(
            C::Int8(Values::Owned(vec![0, 0, -1, 1, 0])),
            0,
            5,
            valid([true, true, false, true, true]),
        )
        .unwrap();
        let values = IrColumn::new(
            C::Int32(Values::Owned(vec![7, 99])),
            0,
            2,
            valid([true, false]),
        )
        .unwrap();
        let col = IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values: Arc::new(values),
            },
            1,
            4,
            None,
        )
        .unwrap()
        .into_shared();
        let ancestor = bits([false, true, true, true]);
        let nulls = eval_predicate(
            &col,
            0,
            4,
            Some(ancestor.mask()),
            &TypedPredicate::IsNull,
            false,
        )
        .unwrap();
        assert_eq!(actual(&nulls), [true, true, true, false]);
        let eq = TypedPredicate::Int32(OrdPred::Eq(7));
        let pass = eval_predicate(&col, 0, 4, Some(ancestor.mask()), &eq, false).unwrap();
        assert_eq!(actual(&pass), [false, false, false, true]);
        let dtype = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32));
        let callback = |input: &IrColumn, dtype: &DataType| {
            assert!(matches!(dtype, DataType::Dictionary(..)));
            assert!(
                matches!(input.data(), C::Dictionary { keys, .. } if keys.nulls().unwrap().null_count() == 2)
            );
            Ok(constant(input.len(), true))
        };
        let pass = eval_column_evaluator(&col, &dtype, Some(ancestor.mask()), &callback).unwrap();
        assert_eq!(actual(&pass), [false, false, false, true]);
    }

    #[test]
    fn float16_comparison_keeps_both_zeroes_and_excludes_nan_from_range() {
        let col = IrColumn::new(
            C::Float16(Values::Owned(vec![0, 0x8000, 0x7e00, 1, 0x8001])),
            0,
            5,
            None,
        )
        .unwrap();
        let eq = TypedPredicate::Float16(FloatPred::Eq(F16::ZERO));
        assert_eq!(
            actual(&eval_predicate(&col, 0, 5, None, &eq, false).unwrap()),
            [true, true, false, false, false]
        );
        let range = TypedPredicate::Float16(FloatPred::Range {
            lower: None,
            upper: None,
        });
        assert_eq!(
            actual(&eval_predicate(&col, 0, 5, None, &range, false).unwrap()),
            [true, true, false, true, true]
        );
    }

    #[test]
    fn callback_masks_check_length_and_override_logical_nulls() {
        struct Select;
        impl IrColumnEvaluator for Select {
            fn evaluate(&self, values: &IrColumn, dtype: &DataType) -> Result<Bitmap> {
                assert_eq!(*dtype, DataType::Date64);
                assert_eq!(values.nulls().unwrap().null_count(), 1);
                bits([true, false, false, true])
                    .slice(1, 2)
                    .map_err(Into::into)
            }
            fn null_matches(&self) -> bool {
                true
            }
        }
        let col = IrColumn::new(
            C::Int64(Values::Owned(vec![0, 0])),
            0,
            2,
            valid([true, false]),
        )
        .unwrap();
        assert_eq!(
            actual(&eval_column_evaluator(&col, &DataType::Date64, None, &Select).unwrap()),
            [false, true]
        );
        let short = |_: &IrColumn, _: &DataType| Ok(constant(1, true));
        assert!(eval_column_evaluator(&col, &DataType::Date64, None, &short).is_err());
        let batch = IrBatch::with_schema(Schema::new(vec![]), vec![], 2).unwrap();
        let short = |_: &IrBatch| Ok(constant(1, true));
        assert!(eval_batch_evaluator(&batch, &short).is_err());
    }
}
