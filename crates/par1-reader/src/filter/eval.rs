//! Residual predicates over native column windows.

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{BitChunks, get_bit};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Offsets, Scalar, Values};
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrBatch, IrColumn, IrNulls, Mask};
use par1_kernel::filter::{FilterPrimitive, PrimPred};

use super::compile::{
    BytesPred, CompiledColumnPredicate, FloatPred, MS_PER_DAY_I64, OrdPred, TypedPredicate,
};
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

/// Evaluates a callback on `start..start + len`, with `ancestor` in that
/// window's coordinates. A proper slice or an ancestor mask with nulls needs
/// shared input storage: the callback gets a shallow column with its own
/// window and validity, leaving the decoder's original column intact.
pub(crate) fn eval_column_evaluator(
    column: &IrColumn,
    data_type: &DataType,
    start: usize,
    len: usize,
    ancestor: Option<Mask<'_>>,
    evaluator: &dyn IrColumnEvaluator,
) -> Result<Bitmap> {
    let own = validity(column, start, len)?;
    if ancestor.is_some_and(|v| v.len() != len) {
        return Err(layout_error());
    }
    let ancestor = ancestor.filter(|v| v.null_count() != 0);
    let overlay = ancestor.filter(|_| !matches!(column.data(), C::Null));
    let effective = if start != 0 || len != column.len() || overlay.is_some() {
        let shared = column.clone_shared();
        debug_assert!(
            shared.is_ok(),
            "callback window input must have shared storage"
        );
        let window = shared?.slice(start, len)?;
        Some(match overlay {
            Some(v) => apply_ancestor(window, v)?,
            None => window,
        })
    } else {
        None
    };
    let pass = evaluator.evaluate(effective.as_ref().unwrap_or(column), data_type)?;
    check_mask_len(&pass, len)?;
    let fill = if evaluator.null_matches() {
        u64::MAX
    } else {
        0
    };
    if matches!(column.data(), C::Dictionary { .. }) {
        let is_null = eval_predicate(column, start, len, ancestor, &TypedPredicate::IsNull, false)?;
        if is_null.count_set() == 0 {
            return Ok(pass);
        }
        return Ok(pack_words(
            len,
            words(Some(pass.mask()))
                .zip(words(Some(is_null.mask())))
                .map(|(p, n)| (p & !n) | (fill & n)),
        ));
    }
    if matches!(column.data(), C::Null) {
        return Ok(constant(len, fill != 0));
    }
    let valid = Validity {
        own,
        ancestor,
        null_allowed: fill != 0,
    };
    if valid.own.is_none() && valid.ancestor.is_none() {
        Ok(pass)
    } else {
        Ok(valid.apply(len, words(Some(pass.mask()))))
    }
}

fn apply_ancestor(column: IrColumn, ancestor: Mask<'_>) -> Result<IrColumn> {
    let (data, offset, len, own) = column.into_parts();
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
        let keys = IrColumn::new(
            keys,
            key_at,
            len,
            Some(IrNulls::from_valid_bits(combined).into_shared()),
        )?;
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
        Some(IrNulls::from_valid_bits(combined).into_shared()),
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

/// Packs 64 `0`/`1` flags into a 64-bit little-endian bitmask.
#[inline]
pub(crate) fn pack_flags64(flags: &[u8; 64]) -> u64 {
    debug_assert!(flags.iter().all(|&b| b <= 1));
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{
            __m128i, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_setzero_si128,
        };
        // SAFETY: SSE2 is baseline on x86_64 and `flags` is 64 readable bytes;
        // `_mm_loadu_si128` permits unaligned loads.
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm_loadu_si128 explicitly supports unaligned addresses"
        )]
        unsafe {
            let zero = _mm_setzero_si128();
            let ptr = flags.as_ptr().cast::<__m128i>();
            let m0 = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_loadu_si128(ptr), zero)) as u32 as u64;
            let m1 =
                _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_loadu_si128(ptr.add(1)), zero)) as u32 as u64;
            let m2 =
                _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_loadu_si128(ptr.add(2)), zero)) as u32 as u64;
            let m3 =
                _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_loadu_si128(ptr.add(3)), zero)) as u32 as u64;
            m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        pack_flags64_portable(flags)
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
#[inline]
fn pack_flags64_portable(flags: &[u8; 64]) -> u64 {
    const MAGIC: u64 = 0x0102_0408_1020_4080;
    let mut word = 0u64;
    let (chunks, _) = flags.as_chunks::<8>();
    for (i, chunk) in chunks.iter().enumerate() {
        let bits = u64::from_le_bytes(*chunk).wrapping_mul(MAGIC) >> 56;
        word |= bits << (i * 8);
    }
    word
}

#[inline]
fn comparison_word64<T: Copy>(block: &[T; 64], matches: &impl Fn(T) -> bool) -> u64 {
    let mut flags = [0u8; 64];
    for (flag, &v) in flags.iter_mut().zip(block.iter()) {
        *flag = u8::from(matches(v));
    }
    pack_flags64(&flags)
}

#[inline]
fn comparison_word<T: Copy>(values: &[T], matches: &impl Fn(T) -> bool) -> u64 {
    let mut flags = [0u8; 64];
    for (flag, &v) in flags.iter_mut().zip(values.iter()) {
        *flag = u8::from(matches(v));
    }
    pack_flags64(&flags)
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

pub(crate) fn ord_pred_to_prim<T: Copy>(predicate: &OrdPred<T>) -> Option<PrimPred<'_, T>> {
    Some(match predicate {
        OrdPred::Eq(v) => PrimPred::Eq(*v),
        OrdPred::NotEq(v) => PrimPred::NotEq(*v),
        OrdPred::Range {
            lower: Some(lo),
            upper: Some(hi),
        } => PrimPred::Between {
            lo: *lo,
            lo_inc: true,
            hi: *hi,
            hi_inc: true,
        },
        OrdPred::Range {
            lower: Some(lo),
            upper: None,
        } => PrimPred::GtEq(*lo),
        OrdPred::Range {
            lower: None,
            upper: Some(hi),
        } => PrimPred::LtEq(*hi),
        OrdPred::Range {
            lower: None,
            upper: None,
        } => return None,
        OrdPred::In(set) => PrimPred::In(set.as_slice()),
        OrdPred::NotIn(set) => PrimPred::NotIn(set.as_slice()),
    })
}

pub(crate) fn float_pred_to_prim<T: Copy>(p: &FloatPred<T>) -> PrimPred<'_, T> {
    match p {
        FloatPred::Eq(v) => PrimPred::Eq(*v),
        FloatPred::NotEq(v) => PrimPred::NotEq(*v),
        FloatPred::Range { lower, upper } => match (lower, upper) {
            (Some((lo, lo_inc)), Some((hi, hi_inc))) => PrimPred::Between {
                lo: *lo,
                lo_inc: *lo_inc,
                hi: *hi,
                hi_inc: *hi_inc,
            },
            (Some((lo, true)), None) => PrimPred::GtEq(*lo),
            (Some((lo, false)), None) => PrimPred::Gt(*lo),
            (None, Some((hi, true))) => PrimPred::LtEq(*hi),
            (None, Some((hi, false))) => PrimPred::Lt(*hi),
            (None, None) => PrimPred::NotNan,
        },
        FloatPred::In(set) => PrimPred::In(set.as_slice()),
        FloatPred::NotIn(set) => PrimPred::NotIn(set.as_slice()),
    }
}

fn eval_prim_words<T: FilterPrimitive>(
    values: &[T],
    valid: Validity<'_>,
    pred: PrimPred<'_, T>,
) -> Bitmap {
    const STACK_WORDS: usize = 128; // 8,192 rows with zero heap scratch
    let n_words = values.len().div_ceil(64);
    if n_words <= STACK_WORDS {
        let mut stack = [0u64; STACK_WORDS];
        let words = &mut stack[..n_words];
        T::eval_words_into(values, pred, words);
        valid.apply(values.len(), words.iter().copied())
    } else {
        let mut words = vec![0u64; n_words];
        T::eval_words_into(values, pred, &mut words);
        valid.apply(values.len(), words.into_iter())
    }
}

fn eval_prim_ord<T: FilterPrimitive + Ord>(
    values: &[T],
    valid: Validity<'_>,
    predicate: &OrdPred<T>,
) -> Bitmap {
    match ord_pred_to_prim(predicate) {
        Some(pred) => eval_prim_words(values, valid, pred),
        None => valid.apply(values.len(), std::iter::repeat(u64::MAX)),
    }
}

fn eval_prim_float<T: FilterPrimitive + PartialOrd>(
    values: &[T],
    valid: Validity<'_>,
    predicate: &FloatPred<T>,
) -> Bitmap {
    eval_prim_words(values, valid, float_pred_to_prim(predicate))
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
            .map(|block| comparison_word64(block, &matches))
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

fn empty_comparison(pred: &BytesPred) -> Option<bool> {
    match pred {
        BytesPred::Eq(bytes) if bytes.is_empty() => Some(true),
        BytesPred::NotEq(bytes) if bytes.is_empty() => Some(false),
        _ => None,
    }
}

fn eval_offsets<O: Copy + PartialEq + TryInto<usize>>(
    offsets: &[O],
    values: &[u8],
    valid: Validity<'_>,
    pred: &BytesPred,
) -> Result<Bitmap> {
    let len = offsets.len() - 1;
    let (starts, ends) = (&offsets[..len], &offsets[1..]);
    if let Some(want_empty) = empty_comparison(pred) {
        return Ok(valid.apply(
            len,
            (0..len).step_by(64).map(|start| {
                let end = (start + 64).min(len);
                let mut flags = [0u8; 64];
                for ((flag, lo), hi) in flags
                    .iter_mut()
                    .zip(&starts[start..end])
                    .zip(&ends[start..end])
                {
                    *flag = u8::from((lo == hi) == want_empty);
                }
                pack_flags64(&flags)
            }),
        ));
    }
    eval_bytes(len, valid, pred, |i| {
        let start = starts[i].try_into().map_err(|_| layout_error())?;
        let end = ends[i].try_into().map_err(|_| layout_error())?;
        values.get(start..end).ok_or_else(layout_error)
    })
}

fn eval_views(
    views: &[u128],
    buffers: &[Values<u8>],
    valid: Validity<'_>,
    pred: &BytesPred,
) -> Result<Bitmap> {
    if let Some(want_empty) = empty_comparison(pred) {
        return Ok(compare_words(views, valid, |v| {
            (v as u32 == 0) == want_empty
        }));
    }
    eval_bytes(views.len(), valid, pred, |i| {
        let view = &views[i];
        let len = *view as u32 as usize;
        if len <= 12 {
            #[cfg(target_endian = "little")]
            return Ok(&Scalar::as_bytes(std::slice::from_ref(view))[4..4 + len]);
            #[cfg(target_endian = "big")]
            return Ok(ViewBytes::Inline(view.to_le_bytes(), len));
        }
        let buffer = ((*view >> 64) as u32) as usize;
        let start = ((*view >> 96) as u32) as usize;
        let end = start.checked_add(len).ok_or_else(layout_error)?;
        let b = buffers
            .get(buffer)
            .and_then(|v| v.bytes().get(start..end))
            .ok_or_else(layout_error)?;
        #[cfg(target_endian = "big")]
        let b = ViewBytes::Borrowed(b);
        Ok(b)
    })
}

#[cfg(target_endian = "big")]
enum ViewBytes<'a> {
    Inline([u8; 16], usize),
    Borrowed(&'a [u8]),
}

#[cfg(target_endian = "big")]
impl AsRef<[u8]> for ViewBytes<'_> {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Inline(view, len) => &view[4..4 + *len],
            Self::Borrowed(bytes) => bytes,
        }
    }
}

fn eval_bytes<T: AsRef<[u8]>>(
    len: usize,
    valid: Validity<'_>,
    pred: &BytesPred,
    get: impl Fn(usize) -> Result<T>,
) -> Result<Bitmap> {
    // Dispatch once per column window. Each predicate runs a word loop
    // specialized for the storage layout and the comparison.
    macro_rules! compare {
        ($test:expr) => {
            eval_byte_matches(len, valid, |i| Ok(($test)(get(i)?.as_ref())))
        };
    }
    match pred {
        BytesPred::Eq(rhs) => compare!(|b: &[u8]| b == rhs.as_ref()),
        BytesPred::NotEq(rhs) => compare!(|b: &[u8]| b != rhs.as_ref()),
        BytesPred::StartsWith(prefix) => compare!(|b: &[u8]| b.starts_with(prefix)),
        BytesPred::EndsWith(suffix) => compare!(|b: &[u8]| b.ends_with(suffix)),
        BytesPred::Contains(c) => compare!(|b: &[u8]| c.matches(b)),
        BytesPred::NotContains(c) => compare!(|b: &[u8]| !c.matches(b)),
        BytesPred::Like(like) => compare!(|b: &[u8]| like.matches(b)),
        BytesPred::In(set) => {
            compare!(|b: &[u8]| set.binary_search_by(|v| v.as_ref().cmp(b)).is_ok())
        }
        BytesPred::NotIn(set) => {
            compare!(|b: &[u8]| set.binary_search_by(|v| v.as_ref().cmp(b)).is_err())
        }
        BytesPred::Range { lower, upper } => compare!(|b: &[u8]| {
            lower.as_ref().is_none_or(|(lo, inc)| {
                if *inc {
                    b >= lo.as_ref()
                } else {
                    b > lo.as_ref()
                }
            }) && upper.as_ref().is_none_or(|(hi, inc)| {
                if *inc {
                    b <= hi.as_ref()
                } else {
                    b < hi.as_ref()
                }
            })
        }),
    }
}

#[inline]
fn eval_byte_matches(
    len: usize,
    valid: Validity<'_>,
    matches: impl Fn(usize) -> Result<bool>,
) -> Result<Bitmap> {
    let mut builder = BitBufferBuilder::new(len);
    let null_fill = if valid.null_allowed { u64::MAX } else { 0 };
    for (start, valid) in (0..len).step_by(64).zip(valid.words()) {
        let count = (len - start).min(64);
        let bits = u64::MAX >> (64 - count);
        let valid = valid & bits;
        let mut word = 0;
        if valid == bits {
            for i in 0..count {
                word |= u64::from(matches(start + i)?) << i;
            }
        } else {
            // A null slot need not have a readable offset or view. Visit
            // only the live positions and fill the nulls in one operation.
            let mut active = valid;
            while active != 0 {
                let i = active.trailing_zeros();
                active &= active - 1;
                word |= u64::from(matches(start + i as usize)?) << i;
            }
        }
        builder.append_word(word | (!valid & null_fill), count);
    }
    Ok(builder.finish_bitmap())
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
    macro_rules! prim_lanes {
        ($v:expr, $p:expr) => {
            eval_prim_ord(slice($v, offset, len)?, valid, $p)
        };
    }
    Ok(match (pred, column.data()) {
        (P::IsNull, _) => pack_words(len, valid.words().map(|word| !word)),
        (P::IsNotNull, _) => pack_words(len, valid.words()),
        (P::Bool(p), C::Boolean(v)) => {
            valid.rows(len, |i| Ok(match_ord(get_bit(v.bytes(), offset + i), p)))?
        }
        (P::Int8(p), C::Int8(v)) => prim_lanes!(v, p),
        (P::Int16(p), C::Int16(v)) => prim_lanes!(v, p),
        (P::Int32(p), C::Int32(v) | C::YearMonth(v)) | (P::Decimal32(p), C::Int32(v)) => {
            prim_lanes!(v, p)
        }
        (P::Int64(p) | P::Decimal64(p), C::Int64(v)) => prim_lanes!(v, p),
        (P::Date64FromDays(p), C::Int64(v)) => prim_lanes!(v, &scale_ord_pred_days_to_ms(p)),
        (P::UInt8(p), C::UInt8(v)) => prim_lanes!(v, p),
        (P::UInt16(p), C::UInt16(v)) => prim_lanes!(v, p),
        (P::UInt32(p), C::UInt32(v)) => prim_lanes!(v, p),
        (P::UInt64(p), C::UInt64(v)) => prim_lanes!(v, p),
        (P::Float16(p), C::Float16(v)) => {
            eval_float(slice(v, offset, len)?, valid, p, F16::from_bits)
        }
        (P::Float32(p), C::Float32(v)) => eval_prim_float(slice(v, offset, len)?, valid, p),
        (P::Float64(p), C::Float64(v)) => eval_prim_float(slice(v, offset, len)?, valid, p),
        (P::Decimal128(p), C::Decimal128(v)) => lanes!(v, p),
        (P::Decimal256(p), C::Decimal256(v)) => lanes!(v, p),
        (P::Bytes(p), C::Binary { offsets, values }) => {
            let size = len.checked_add(1).ok_or_else(layout_error)?;
            let values = values.bytes();
            match offsets {
                Offsets::I32(o) => eval_offsets(slice(o, offset, size)?, values, valid, p)?,
                Offsets::I64(o) => eval_offsets(slice(o, offset, size)?, values, valid, p)?,
            }
        }
        (P::Bytes(p), C::View { views, buffers }) => {
            eval_views(slice(views, offset, len)?, buffers, valid, p)?
        }
        (P::Bytes(p), C::FixedSizeBinary { width, values }) => {
            if let Some(want_empty) = empty_comparison(p) {
                let pass = (u64::from((*width == 0) == want_empty)).wrapping_neg();
                return Ok(valid.apply(len, std::iter::repeat(pass)));
            }
            let values = values.bytes();
            let total_end = offset
                .checked_add(len)
                .and_then(|end_row| end_row.checked_mul(*width))
                .ok_or_else(layout_error)?;
            if total_end > values.len() {
                return Err(layout_error());
            }
            eval_bytes(len, valid, p, |i| {
                let at = (offset + i) * width;
                values.get(at..at + width).ok_or_else(layout_error)
            })?
        }
        (P::Bytes(p), C::DayTime(v)) => {
            let values = slice(v, offset, len)?;
            eval_bytes(len, valid, p, |i| {
                let mut bytes = [0; 8];
                bytes[..4].copy_from_slice(&values[i].days.to_le_bytes());
                bytes[4..].copy_from_slice(&values[i].milliseconds.to_le_bytes());
                Ok(bytes)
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
    fn byte_lanes_use_windowed_words_for_empty_and_nonempty_comparisons() {
        use bytes::Bytes;
        use par1_kernel::plain::decode_bytes::view_of;

        let pattern: [&[u8]; 4] = [b"", b"x", b"long non-inline value", b"xyz"];
        let rows = 180;
        let mut ends = vec![0];
        let mut values = Vec::new();
        let mut views = Vec::new();
        for i in 0..rows {
            let value = pattern[i % pattern.len()];
            views.push(view_of(value, 0, values.len() as u32));
            values.extend_from_slice(value);
            ends.push(values.len() as i32);
        }
        let layouts = [
            C::Binary {
                offsets: Offsets::I32(Values::Owned(ends.clone())),
                values: Values::Owned(values.clone()),
            },
            C::Binary {
                offsets: Offsets::I64(Values::Owned(ends.into_iter().map(i64::from).collect())),
                values: Values::Owned(values.clone()),
            },
            C::View {
                views: Values::Owned(views),
                buffers: vec![Values::Owned(values)],
            },
        ];
        for layout in layouts {
            let own = bits((0..156).map(|i| i % 11 != 0)).slice(4, 151).unwrap();
            let ancestor = bits((0..154).map(|i| i % 7 != 0));
            let col = IrColumn::new(layout, 9, 151, Some(IrNulls::from_valid_bits(own))).unwrap();
            let b = Bytes::from_static;
            type Case = (BytesPred, fn(&[u8]) -> bool);
            let cases: [Case; 9] = [
                (BytesPred::Eq(Bytes::new()), <[u8]>::is_empty),
                (BytesPred::NotEq(Bytes::new()), |v| !v.is_empty()),
                (BytesPred::Eq(b(b"xyz")), |v| v == b"xyz"),
                (BytesPred::NotEq(b(b"xyz")), |v| v != b"xyz"),
                (BytesPred::StartsWith(b(b"x")), |v| v.starts_with(b"x")),
                (BytesPred::EndsWith(b(b"value")), |v| v.ends_with(b"value")),
                (BytesPred::In(vec![Bytes::new(), b(b"xyz")]), |v| {
                    v.is_empty() || v == b"xyz"
                }),
                (BytesPred::NotIn(vec![Bytes::new(), b(b"xyz")]), |v| {
                    !v.is_empty() && v != b"xyz"
                }),
                (
                    BytesPred::Range {
                        lower: Some((b(b"x"), false)),
                        upper: Some((b(b"xyz"), true)),
                    },
                    |v| v.len() > 1 && v.starts_with(b"x"),
                ),
            ];
            for len in [0, 1, 63, 64, 65, 128, 141] {
                let mask = ancestor.mask().window(9, len).unwrap();
                for (pred, reference) in &cases {
                    for null_passes in [false, true] {
                        let pass = eval_predicate(
                            &col,
                            5,
                            len,
                            Some(mask),
                            &TypedPredicate::Bytes(pred.clone()),
                            null_passes,
                        )
                        .unwrap();
                        let expected = (0..len)
                            .map(|i| {
                                if (i + 9) % 11 == 0 || (i + 9) % 7 == 0 {
                                    return null_passes;
                                }
                                reference(pattern[(i + 14) % pattern.len()])
                            })
                            .collect::<Vec<_>>();
                        assert_eq!(actual(&pass), expected);
                    }
                }
            }
        }
    }

    // Exercise every predicate against windows whose value, own-validity,
    // and ancestor-validity offsets are independent, including exact words.
    fn check_windows<T: Copy>(
        pattern: &[T],
        reference: impl Fn(T) -> bool,
        evaluate: impl Fn(&[T], Validity<'_>) -> Bitmap,
    ) {
        let values = (0..149)
            .map(|i| pattern[(i ^ (i / 7)) % pattern.len()])
            .collect::<Vec<_>>();
        let own = bits((0..149).map(|i| i % 5 != 2));
        let ancestor = bits((0..149).map(|i| i % 7 != 4));
        for offset in [0, 1, 3, 9] {
            for len in [0, 1, 7, 8, 63, 64, 65, 127, 128, 129] {
                let window = &values[offset..offset + len];
                for own in [None, Some(own.mask().window(offset, len).unwrap())] {
                    for ancestor in [None, Some(ancestor.mask().window(offset + 2, len).unwrap())] {
                        for null_allowed in [false, true] {
                            let validity = Validity {
                                own,
                                ancestor,
                                null_allowed,
                            };
                            let want = window
                                .iter()
                                .enumerate()
                                .map(|(i, &v)| {
                                    if own.is_some_and(|m| !m.is_valid(i))
                                        || ancestor.is_some_and(|m| !m.is_valid(i))
                                    {
                                        null_allowed
                                    } else {
                                        reference(v)
                                    }
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(
                                actual(&evaluate(window, validity)),
                                want,
                                "offset={offset}, len={len}, null_allowed={null_allowed}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_ordered<T: Ord + Copy>(pattern: &[T]) {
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
            check_windows(
                pattern,
                |v| match_ord(v, &pred),
                |v, mask| eval_ord(v, mask, &pred),
            );
        }
    }

    #[test]
    fn ordered_word_masks_match_scalar_windows() {
        check_ordered(&[i64::MIN, i64::MAX, -2, 2, -3, -1, 0, 1, 3]);
        check_ordered(&[0, u64::MAX, i64::MAX as u64, 1 << 63, 1, (1 << 63) + 1]);
        check_ordered(&[i32::MIN, i32::MAX, -2, 2, -3, -1, 0, 1, 3]);
        check_ordered(&[0, u32::MAX, i32::MAX as u32, 1 << 31, 1, (1 << 31) + 1]);
    }

    fn check_float<T: Copy + PartialOrd>(pattern: &[T], is_nan: impl Fn(T) -> bool) {
        let [neg_zero, pos_zero, one, ..] = *pattern else {
            panic!("short pattern")
        };
        let points = [
            FloatPred::Eq(pos_zero),
            FloatPred::NotEq(neg_zero),
            FloatPred::In(vec![pos_zero, one]),
            FloatPred::NotIn(vec![pos_zero, one]),
        ];
        let lower = [None, Some((neg_zero, true)), Some((pos_zero, false))];
        let upper = [None, Some((one, true)), Some((one, false))];
        let ranges = lower
            .into_iter()
            .flat_map(|lower| upper.map(|upper| FloatPred::Range { lower, upper }));
        for pred in points.into_iter().chain(ranges) {
            check_windows(
                pattern,
                |v| match &pred {
                    FloatPred::Eq(rhs) => v == *rhs,
                    FloatPred::NotEq(rhs) => v != *rhs,
                    FloatPred::In(set) => set.contains(&v),
                    FloatPred::NotIn(set) => !set.contains(&v),
                    FloatPred::Range { lower, upper } => {
                        !is_nan(v)
                            && lower.is_none_or(|(lo, inc)| if inc { v >= lo } else { v > lo })
                            && upper.is_none_or(|(hi, inc)| if inc { v <= hi } else { v < hi })
                    }
                },
                |v, mask| eval_float(v, mask, &pred, std::convert::identity),
            );
        }
    }

    #[test]
    fn float_word_masks_match_scalar_windows() {
        check_float(
            &[
                F16::NEG_ZERO,
                F16::ZERO,
                F16::from_bits(0x3c00),
                F16::from_bits(0xbc00),
                F16::INFINITY,
                F16::NEG_INFINITY,
                F16::from_bits(0x7e31),
                F16::from_bits(0xfd23),
            ],
            F16::is_nan,
        );
        check_float(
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
        check_float(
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

    #[test]
    fn fixed_binary_respects_empty_fast_path_and_nonempty_windows() {
        use bytes::Bytes;
        let col = IrColumn::new(
            C::FixedSizeBinary {
                width: 2,
                values: Values::Owned(b"aaaaabbbcc".to_vec()),
            },
            1,
            4,
            valid([true, false, true, true]),
        )
        .unwrap();
        let eq = TypedPredicate::Bytes(BytesPred::Eq(Bytes::new()));
        assert_eq!(
            actual(&eval_predicate(&col, 1, 3, None, &eq, true).unwrap()),
            [true, false, false]
        );
        let prefix = TypedPredicate::Bytes(BytesPred::StartsWith(Bytes::from_static(b"b")));
        assert_eq!(
            actual(&eval_predicate(&col, 1, 3, None, &prefix, false).unwrap()),
            [false, true, false]
        );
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

        let outer = outer.into_shared();
        let view = struct_leaf(&outer, &[0, 0]).unwrap();
        let C::Int32(backing) = view.column.data() else {
            unreachable!()
        };
        let before = backing.as_slice().unwrap().as_ptr() as usize;
        let callback = |input: &IrColumn, ty: &DataType| {
            assert_eq!(*ty, DataType::Int32);
            let C::Int32(v) = input.data() else {
                unreachable!()
            };
            assert_eq!(v.as_slice().unwrap().as_ptr() as usize, before);
            assert_eq!(
                &v.as_slice().unwrap()[input.offset()..input.offset() + input.len()],
                [14, 15, 16]
            );
            let own = input.nulls().unwrap().mask();
            assert_eq!(
                (0..input.len())
                    .map(|i| own.is_valid(i))
                    .collect::<Vec<_>>(),
                [false, false, true]
            );
            Ok(constant(input.len(), true))
        };
        let pass = eval_column_evaluator(
            view.column,
            &DataType::Int32,
            view.start,
            view.len,
            view.ancestor_mask(),
            &callback,
        )
        .unwrap();
        assert_eq!(actual(&pass), [false, false, true]);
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
        let pass =
            eval_column_evaluator(&col, &dtype, 0, 4, Some(ancestor.mask()), &callback).unwrap();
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
            actual(&eval_column_evaluator(&col, &DataType::Date64, 0, 2, None, &Select).unwrap()),
            [false, true]
        );
        let short = |_: &IrColumn, _: &DataType| Ok(constant(1, true));
        assert!(eval_column_evaluator(&col, &DataType::Date64, 0, 2, None, &short).is_err());
        let batch = IrBatch::with_schema(Schema::new(vec![]), vec![], 2).unwrap();
        let short = |_: &IrBatch| Ok(constant(1, true));
        assert!(eval_batch_evaluator(&batch, &short).is_err());
    }

    #[test]
    fn pack_flags64_matches_bit_by_bit() {
        for byte in 0u8..=255 {
            let mut flags = [0u8; 64];
            let mut expected = 0u64;
            for (i, flag) in flags.iter_mut().enumerate() {
                let b = (byte >> (i % 8)) & 1;
                *flag = b;
                expected |= u64::from(b) << i;
            }
            assert_eq!(pack_flags64(&flags), expected, "byte={byte:#04x}");
            assert_eq!(pack_flags64_portable(&flags), expected, "byte={byte:#04x}");
        }
        // Single-bit positions and alternating patterns.
        for bit in 0..64 {
            let mut flags = [0u8; 64];
            flags[bit] = 1;
            let expected = 1u64 << bit;
            assert_eq!(pack_flags64(&flags), expected, "bit={bit}");
            assert_eq!(pack_flags64_portable(&flags), expected, "bit={bit}");
        }
    }
}
