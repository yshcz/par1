//! Host-side filter execution over materialized native columns and batches.
//!
//! Runs when a predicate cannot be satisfied by metadata pruning or page-level
//! offload (for example multi-column batch hooks, struct-nested leaves, or
//! non-`PLAIN` / non-dictionary encodings).

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{BitChunks, get_bit};
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::RawBuf;
use par1_ir::column::{DictKeysRef, Dictionary, Int256, Scalar};
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, BitSlice, IrBatch, IrColumn, IrData};
use par1_kernel::bitops::pack_flags64;
use par1_kernel::compare::{MatchPrimitive, PrimPred};

use crate::filter::predicate::{
    BytesPredicate, Comparison, FloatOrder, FloatPredicate, FloatValue, MS_PER_DAY_I64,
    OrdPredicate, PhysicalPredicate, PhysicalPredicateKind, TypedPredicate, for_each_int_pred,
};
use crate::filter::{BatchFilter, ColumnFilter};
use par1_format::F16;

impl PhysicalPredicateKind {
    /// Evaluates this compiled predicate against a materialized [`IrColumn`],
    /// returning one pass bit per row.
    pub(crate) fn evaluate_ir(
        &self,
        column: &IrColumn,
        ancestor: Option<BitSlice<'_>>,
    ) -> Result<BitBuf> {
        if let Some(mask) = ancestor
            && mask.len() != column.len()
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Ancestor validity mask length {} does not match column length {}",
                mask.len(),
                column.len()
            )));
        }
        match_predicate(column, ancestor, self)
    }
}

enum FilterColumn<'a> {
    Borrowed(&'a IrColumn),
    Owned(Box<IrColumn>),
}

/// A struct leaf window. The leaf's own offset and validity remain independent
/// of the enclosing structs. No leaf buffers are copied to evaluate it.
pub(crate) struct LeafWindow<'a> {
    column: FilterColumn<'a>,
    ancestors: Option<Ancestors<'a>>,
}

enum Ancestors<'a> {
    Borrowed(BitSlice<'a>),
    Combined(BitBuf),
}

impl Ancestors<'_> {
    fn mask(&self) -> BitSlice<'_> {
        match self {
            Self::Borrowed(mask) => *mask,
            Self::Combined(bits) => bits.mask(),
        }
    }
}

pub(crate) fn struct_leaf<'a>(column: &'a IrColumn, path: &[usize]) -> Result<LeafWindow<'a>> {
    let mut cur = column;
    let mut base = 0usize;
    let len = cur.len();
    let mut ancestors: Option<Ancestors<'_>> = None;
    for &child in path {
        let IrData::Struct {
            fields: children, ..
        } = cur.data()
        else {
            return Err(layout_error());
        };
        if let Some(own) = cur.mask() {
            let own = own.window(base, len).map_err(|_| layout_error())?;
            if own.null_count() != 0 {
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
        }
        base = base.checked_add(cur.offset()).ok_or_else(layout_error)?;
        cur = children.get(child).ok_or_else(layout_error)?;
    }
    let leaf = if base == 0 && cur.len() == len {
        FilterColumn::Borrowed(cur)
    } else {
        FilterColumn::Owned(Box::new(cur.slice(base, len).map_err(|_| layout_error())?))
    };
    Ok(LeafWindow {
        column: leaf,
        ancestors,
    })
}

pub(crate) fn filter_column(
    column: &IrColumn,
    ancestor: Option<BitSlice<'_>>,
    compiled: &PhysicalPredicate,
) -> Result<BitBuf> {
    match_predicate(column, ancestor, &compiled.kind)
}

impl LeafWindow<'_> {
    pub(crate) fn column(&self) -> &IrColumn {
        match &self.column {
            FilterColumn::Borrowed(col) => col,
            FilterColumn::Owned(col) => col,
        }
    }

    pub(crate) fn ancestor_mask(&self) -> Option<BitSlice<'_>> {
        self.ancestors.as_ref().map(Ancestors::mask)
    }

    pub(crate) fn filter(&self, compiled: &PhysicalPredicate) -> Result<BitBuf> {
        match_predicate(self.column(), self.ancestor_mask(), &compiled.kind)
    }
}

/// Runs a [`ColumnFilter`] hook over `column`, intersecting `ancestor`
/// struct-null validity when non-trivial via [`IrColumn::and_mask`].
pub(crate) fn run_column_filter(
    column: &IrColumn,
    data_type: &IrType,
    ancestor: Option<BitSlice<'_>>,
    filter: &dyn ColumnFilter,
) -> Result<BitBuf> {
    let len = column.len();
    let own = column.mask().filter(|m| m.null_count() != 0);
    if ancestor.is_some_and(|v| v.len() != len) {
        return Err(layout_error());
    }
    let ancestor = ancestor.filter(|v| v.null_count() != 0);
    let is_null_type = matches!(column.data(), IrData::Null);
    let owned_overlay = if let Some(mask) = ancestor.filter(|_| !is_null_type) {
        Some(column.clone().and_mask(mask)?)
    } else {
        None
    };
    let target = owned_overlay.as_ref().unwrap_or(column);
    let pass = filter.filter(target, data_type)?;
    check_mask_len(&pass, len)?;
    let fill = if filter.passes_null() { u64::MAX } else { 0 };
    if matches!(column.data(), IrData::Dict(_)) {
        let is_null = match_predicate(column, ancestor, &PhysicalPredicateKind::IsNull)?;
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
    if is_null_type {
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

pub(crate) fn run_batch_filter(batch: &IrBatch, filter: &dyn BatchFilter) -> Result<BitBuf> {
    let pass = filter.filter(batch)?;
    check_mask_len(&pass, batch.num_rows())?;
    Ok(pass)
}

fn check_mask_len(pass: &BitBuf, expected: usize) -> Result<()> {
    if pass.len() != expected {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Predicate returned {} rows, expected {expected}",
            pass.len()
        )));
    }
    Ok(())
}

fn layout_error() -> ParquetError {
    ParquetError::general("Filter input does not match its native column layout")
}

fn words(mask: Option<BitSlice<'_>>) -> impl Iterator<Item = u64> + use<'_> {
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

fn pack_words(len: usize, words: impl Iterator<Item = u64>) -> BitBuf {
    let mut builder = BitBuilder::new(len);
    for (start, word) in (0..len).step_by(64).zip(words) {
        builder.append_word(word, 64.min(len - start));
    }
    builder.finish_bit_buf()
}

fn constant(len: usize, pass: bool) -> BitBuf {
    let mut builder = BitBuilder::new(len);
    builder.append_n(len, pass);
    builder.finish_bit_buf()
}

#[derive(Copy, Clone)]
struct Validity<'a> {
    own: Option<BitSlice<'a>>,
    ancestor: Option<BitSlice<'a>>,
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

    #[inline(never)]
    fn apply_slice(self, len: usize, pass: &[u64], invert: bool) -> BitBuf {
        let xor = if invert { u64::MAX } else { 0 };
        if self.own.is_none() && self.ancestor.is_none() {
            return pack_words(len, pass.iter().map(|&w| w ^ xor));
        }
        let null_fill = if self.null_allowed { u64::MAX } else { 0 };
        pack_words(
            len,
            pass.iter()
                .zip(self.words())
                .map(|(&p, valid)| ((p ^ xor) & valid) | (null_fill & !valid)),
        )
    }

    #[inline(never)]
    fn apply_const(self, len: usize, pass_word: u64) -> BitBuf {
        if self.own.is_none() && self.ancestor.is_none() {
            return constant(len, pass_word != 0);
        }
        let null_fill = if self.null_allowed { u64::MAX } else { 0 };
        pack_words(
            len,
            self.words()
                .map(|valid| (pass_word & valid) | (null_fill & !valid)),
        )
    }

    fn apply(self, len: usize, pass: impl Iterator<Item = u64>) -> BitBuf {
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

    fn rows(self, len: usize, matches: impl Fn(usize) -> Result<bool>) -> Result<BitBuf> {
        let mut builder = BitBuilder::new(len);
        for i in 0..len {
            builder.append(if self.at(i) {
                matches(i)?
            } else {
                self.null_allowed
            });
        }
        Ok(builder.finish_bit_buf())
    }
}

fn scale_ord_pred_days_to_ms(pred: &OrdPredicate<i32>) -> OrdPredicate<i64> {
    pred.map(|d| i64::from(d) * MS_PER_DAY_I64)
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
fn match_ord<T: Ord>(v: T, pred: &OrdPredicate<T>) -> bool {
    match pred {
        OrdPredicate::Eq(rhs) => v == *rhs,
        OrdPredicate::NotEq(rhs) => v != *rhs,
        OrdPredicate::Range { lower, upper } => {
            lower.as_ref().is_none_or(|lo| v >= *lo) && upper.as_ref().is_none_or(|hi| v <= *hi)
        }
        OrdPredicate::In(set) => set.binary_search(&v).is_ok(),
        OrdPredicate::NotIn(set) => set.binary_search(&v).is_err(),
    }
}

pub(crate) fn ord_pred_to_prim<T: Copy>(predicate: &OrdPredicate<T>) -> Option<PrimPred<'_, T>> {
    Some(match predicate {
        OrdPredicate::Eq(v) => PrimPred::Eq(*v),
        OrdPredicate::NotEq(v) => PrimPred::NotEq(*v),
        OrdPredicate::Range {
            lower: Some(lo),
            upper: Some(hi),
        } => PrimPred::Between {
            lo: *lo,
            lo_inc: true,
            hi: *hi,
            hi_inc: true,
        },
        OrdPredicate::Range {
            lower: Some(lo),
            upper: None,
        } => PrimPred::GtEq(*lo),
        OrdPredicate::Range {
            lower: None,
            upper: Some(hi),
        } => PrimPred::LtEq(*hi),
        OrdPredicate::Range {
            lower: None,
            upper: None,
        } => return None,
        OrdPredicate::In(set) => PrimPred::In(set.as_slice()),
        OrdPredicate::NotIn(set) => PrimPred::NotIn(set.as_slice()),
    })
}

pub(crate) fn float_pred_to_prim<T: Copy>(p: &FloatPredicate<T>) -> PrimPred<'_, T> {
    match p {
        FloatPredicate::Eq(v) => PrimPred::Eq(*v),
        FloatPredicate::NotEq(v) => PrimPred::NotEq(*v),
        FloatPredicate::Range { lower, upper } => match (lower, upper) {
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
        FloatPredicate::In(set) => PrimPred::In(set.as_slice()),
        FloatPredicate::NotIn(set) => PrimPred::NotIn(set.as_slice()),
    }
}

fn match_prim_words<T: MatchPrimitive>(
    values: &[T],
    valid: Validity<'_>,
    pred: PrimPred<'_, T>,
) -> BitBuf {
    const STACK_WORDS: usize = 128; // 8,192 rows with zero heap scratch
    let n_words = values.len().div_ceil(64);
    if n_words <= STACK_WORDS {
        let mut stack = [0u64; STACK_WORDS];
        let words = &mut stack[..n_words];
        T::match_words_into(values, pred, words);
        valid.apply_slice(values.len(), words, false)
    } else {
        let mut words = vec![0u64; n_words];
        T::match_words_into(values, pred, &mut words);
        valid.apply_slice(values.len(), &words, false)
    }
}

fn match_prim_ord<T: MatchPrimitive + Ord>(
    values: &[T],
    valid: Validity<'_>,
    predicate: &OrdPredicate<T>,
) -> BitBuf {
    match ord_pred_to_prim(predicate) {
        Some(pred) => match_prim_words(values, valid, pred),
        None => valid.apply_const(values.len(), u64::MAX),
    }
}

fn match_prim_float<T: MatchPrimitive + PartialOrd>(
    values: &[T],
    valid: Validity<'_>,
    predicate: &FloatPredicate<T>,
) -> BitBuf {
    match_prim_words(values, valid, float_pred_to_prim(predicate))
}

#[inline(never)]
fn match_prim_float_keyed<T, K>(
    values: &[T],
    valid: Validity<'_>,
    predicate: &FloatPredicate<T>,
    to_key: fn(T) -> K,
) -> BitBuf
where
    T: Copy,
    K: MatchPrimitive + Copy + Default,
{
    const STACK_WORDS: usize = 128;
    let keyed = predicate.map(to_key);
    let prim = float_pred_to_prim(&keyed);
    let n_words = values.len().div_ceil(64);
    let mut chunk = [K::default(); 64];
    let mut eval = |out: &mut [u64]| {
        for (dst, raw) in out.iter_mut().zip(values.chunks(64)) {
            for (c, &v) in chunk.iter_mut().zip(raw.iter()) {
                *c = to_key(v);
            }
            *dst = K::match_word(&chunk[..raw.len()], prim);
        }
    };
    if n_words <= STACK_WORDS {
        let mut stack = [0u64; STACK_WORDS];
        eval(&mut stack[..n_words]);
        valid.apply_slice(values.len(), &stack[..n_words], false)
    } else {
        let mut words = vec![0u64; n_words];
        eval(&mut words);
        valid.apply_slice(values.len(), &words, false)
    }
}

fn match_float<T: FloatValue + MatchPrimitive + PartialOrd>(
    values: &[T],
    valid: Validity<'_>,
    predicate: &FloatPredicate<T>,
    mode: FloatOrder,
) -> BitBuf
where
    T::Key: MatchPrimitive + Default,
{
    if predicate.is_ieee_equivalent(mode) {
        match_prim_float(values, valid, predicate)
    } else {
        match_prim_float_keyed(values, valid, predicate, mode.key_fn())
    }
}

#[inline(never)]
fn fill_compare_words<T: Copy>(values: &[T], out: &mut [u64], matches: impl Fn(T) -> bool) {
    let (blocks, tail) = values.as_chunks::<64>();
    for (dst, block) in out.iter_mut().zip(blocks.iter()) {
        *dst = comparison_word64(block, &matches);
    }
    if !tail.is_empty() {
        out[blocks.len()] = comparison_word(tail, &matches);
    }
}

fn compare_words_inv<T: Copy>(
    values: &[T],
    valid: Validity<'_>,
    invert: bool,
    matches: impl Fn(T) -> bool,
) -> BitBuf {
    const STACK_WORDS: usize = 128;
    let n_words = values.len().div_ceil(64);
    if n_words <= STACK_WORDS {
        let mut stack = [0u64; STACK_WORDS];
        fill_compare_words(values, &mut stack[..n_words], matches);
        valid.apply_slice(values.len(), &stack[..n_words], invert)
    } else {
        let mut words = vec![0u64; n_words];
        fill_compare_words(values, &mut words, matches);
        valid.apply_slice(values.len(), &words, invert)
    }
}

fn match_ord_words<T: Ord + Copy>(
    values: &[T],
    valid: Validity<'_>,
    predicate: &OrdPredicate<T>,
) -> BitBuf {
    match predicate {
        OrdPredicate::Eq(v) => compare_words_inv(values, valid, false, |x| x == *v),
        OrdPredicate::NotEq(v) => compare_words_inv(values, valid, true, |x| x == *v),
        OrdPredicate::Range {
            lower: None,
            upper: None,
        } => valid.apply_const(values.len(), u64::MAX),
        OrdPredicate::Range { lower, upper } => compare_words_inv(values, valid, false, |x| {
            lower.is_none_or(|lo| x >= lo) && upper.is_none_or(|hi| x <= hi)
        }),
        OrdPredicate::In(set) => {
            compare_words_inv(values, valid, false, |x| set.binary_search(&x).is_ok())
        }
        OrdPredicate::NotIn(set) => {
            compare_words_inv(values, valid, true, |x| set.binary_search(&x).is_ok())
        }
    }
}

/// Evaluates a `Float16` predicate under `mode`: `Ieee`-equivalent predicates
/// widen losslessly to `f64` for `f64` SIMD matching; total-order predicates
/// map raw `F16` bits directly to `i16` keys without widening through `f64` so
/// `NaN` sign and payload bits are preserved verbatim.
#[inline(never)]
fn match_f16(
    values: &[u16],
    valid: Validity<'_>,
    p: &FloatPredicate<F16>,
    mode: FloatOrder,
) -> BitBuf {
    if p.is_ieee_equivalent(mode) {
        let widened = p.map(F16::to_f64);
        let prim = float_pred_to_prim(&widened);
        let n_words = values.len().div_ceil(64);
        let mut words = vec![0u64; n_words];
        let mut chunk = [0.0f64; 64];
        for (dst, raw) in words.iter_mut().zip(values.chunks(64)) {
            for (c, &b) in chunk.iter_mut().zip(raw.iter()) {
                *c = F16::from_bits(b).to_f64();
            }
            *dst = f64::match_word(&chunk[..raw.len()], prim);
        }
        valid.apply_slice(values.len(), &words, false)
    } else {
        let to_key = mode.key_fn::<F16>();
        let keyed = p.map(to_key);
        let prim = float_pred_to_prim(&keyed);
        const STACK_WORDS: usize = 128;
        let n_words = values.len().div_ceil(64);
        let mut chunk = [0i16; 64];
        let mut eval = |out: &mut [u64]| {
            for (dst, raw) in out.iter_mut().zip(values.chunks(64)) {
                for (c, &b) in chunk.iter_mut().zip(raw.iter()) {
                    *c = to_key(F16::from_bits(b));
                }
                *dst = i16::match_word(&chunk[..raw.len()], prim);
            }
        };
        if n_words <= STACK_WORDS {
            let mut stack = [0u64; STACK_WORDS];
            eval(&mut stack[..n_words]);
            valid.apply_slice(values.len(), &stack[..n_words], false)
        } else {
            let mut words = vec![0u64; n_words];
            eval(&mut words);
            valid.apply_slice(values.len(), &words, false)
        }
    }
}

#[inline(never)]
fn match_bytes_chunk(slices: &[&[u8]; 64], mut active: u64, pred: &BytesPredicate) -> u64 {
    let mut word = 0u64;
    while active != 0 {
        let i = active.trailing_zeros() as usize;
        active &= active - 1;
        word |= u64::from(pred.matches_slice(slices[i])) << i;
    }
    word
}

fn match_bytes_borrowed<'a>(
    len: usize,
    valid: Validity<'_>,
    pred: &BytesPredicate,
    mut fill: impl FnMut(usize, u64, &mut [&'a [u8]; 64]) -> Result<()>,
) -> Result<BitBuf> {
    let mut builder = BitBuilder::new(len);
    let null_fill = if valid.null_allowed { u64::MAX } else { 0 };
    let mut slices: [&'a [u8]; 64] = [&[]; 64];
    for (start, valid_w) in (0..len).step_by(64).zip(valid.words()) {
        let count = (len - start).min(64);
        let bits = u64::MAX >> (64 - count);
        let active = valid_w & bits;
        let word = if active == 0 {
            0
        } else {
            fill(start, active, &mut slices)?;
            match_bytes_chunk(&slices, active, pred)
        };
        builder.append_word(word | (!active & null_fill), count);
    }
    Ok(builder.finish_bit_buf())
}

fn match_offsets<O: Copy + PartialEq + TryInto<usize>>(
    offsets: &[O],
    values: &[u8],
    valid: Validity<'_>,
    pred: &BytesPredicate,
) -> Result<BitBuf> {
    let len = offsets.len() - 1;
    let (starts, ends) = (&offsets[..len], &offsets[1..]);
    if let Some(want_empty) = pred.empty_comparison() {
        let n_words = len.div_ceil(64);
        let mut words = vec![0u64; n_words];
        for (dst, start) in words.iter_mut().zip((0..len).step_by(64)) {
            let end = (start + 64).min(len);
            let mut flags = [0u8; 64];
            for ((flag, lo), hi) in flags
                .iter_mut()
                .zip(&starts[start..end])
                .zip(&ends[start..end])
            {
                *flag = u8::from((lo == hi) == want_empty);
            }
            *dst = pack_flags64(&flags);
        }
        return Ok(valid.apply_slice(len, &words, false));
    }
    match_bytes_borrowed(len, valid, pred, |base, mut active, slices| {
        while active != 0 {
            let i = active.trailing_zeros() as usize;
            active &= active - 1;
            let row = base + i;
            let s = starts[row].try_into().map_err(|_| layout_error())?;
            let e = ends[row].try_into().map_err(|_| layout_error())?;
            slices[i] = values.get(s..e).ok_or_else(layout_error)?;
        }
        Ok(())
    })
}

/// Encodes a `<= 12`-byte slice into its canonical little-endian inline
/// `ByteView` representation (`len` in low 32 bits, zero-padded payload in
/// bytes `4..16`), matching [`par1_ir`]'s validated inline view invariant.
#[cfg(target_endian = "little")]
#[inline]
fn encode_inline_view(bytes: &[u8]) -> Option<u128> {
    if bytes.len() > 12 {
        return None;
    }
    let mut raw = [0u8; 16];
    raw[..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    raw[4..4 + bytes.len()].copy_from_slice(bytes);
    Some(u128::from_le_bytes(raw))
}

/// Encodes a `> 12`-byte slice's `(len, prefix[..4])` low 64-bit `ByteView`
/// header for O(1) register rejection before touching variadic buffers.
#[cfg(target_endian = "little")]
#[inline]
fn encode_long_view_header(bytes: &[u8]) -> Option<u64> {
    if bytes.len() <= 12 {
        return None;
    }
    let mut raw = [0u8; 8];
    raw[..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    raw[4..8].copy_from_slice(&bytes[..4]);
    Some(u64::from_le_bytes(raw))
}

/// Resolves the bytes after the 4-byte prefix (`start + 4..start + len`) for
/// a validated out-of-line (`len > 12`) little-endian `ByteView`.
#[cfg(target_endian = "little")]
#[inline]
fn view_long_tail(view: u128, buffers: &[RawBuf]) -> Result<&[u8]> {
    let len = view as u32 as usize;
    let buffer = ((view >> 64) as u32) as usize;
    let start = ((view >> 96) as u32) as usize;
    let tail_start = start.checked_add(4).ok_or_else(layout_error)?;
    let end = start.checked_add(len).ok_or_else(layout_error)?;
    buffers
        .get(buffer)
        .and_then(|b| b.as_bytes().get(tail_start..end))
        .ok_or_else(layout_error)
}

#[cfg(target_endian = "little")]
fn match_views_inline_set(
    views: &[u128],
    valid: Validity<'_>,
    invert: bool,
    targets: &[u128],
) -> BitBuf {
    match targets {
        [] => valid.apply_const(views.len(), if invert { u64::MAX } else { 0 }),
        [a] => compare_words_inv(views, valid, invert, |v| v == *a),
        [a, b] => compare_words_inv(views, valid, invert, |v| v == *a || v == *b),
        [a, b, c] => compare_words_inv(views, valid, invert, |v| v == *a || v == *b || v == *c),
        [a, b, c, d] => compare_words_inv(views, valid, invert, |v| {
            v == *a || v == *b || v == *c || v == *d
        }),
        many => compare_words_inv(views, valid, invert, |v| many.contains(&v)),
    }
}

#[cfg(target_endian = "little")]
fn match_views_long_eq(
    views: &[u128],
    buffers: &[RawBuf],
    valid: Validity<'_>,
    invert: bool,
    hdr: u64,
    tail_want: &[u8],
) -> Result<BitBuf> {
    let len = views.len();
    let mut builder = BitBuilder::new(len);
    let xor = if invert { u64::MAX } else { 0 };
    let null_fill = if valid.null_allowed { u64::MAX } else { 0 };
    for (base, valid_w) in (0..len).step_by(64).zip(valid.words()) {
        let count = (len - base).min(64);
        let bits = u64::MAX >> (64 - count);
        let active = valid_w & bits;
        let word = if active == 0 {
            0
        } else {
            let chunk = &views[base..base + count];
            let mut cand = comparison_word(chunk, &|v: u128| (v as u64) == hdr) & active;
            let mut matched = 0u64;
            while cand != 0 {
                let i = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                if view_long_tail(chunk[i], buffers)? == tail_want {
                    matched |= 1u64 << i;
                }
            }
            (matched ^ xor) & active
        };
        builder.append_word(word | (!active & null_fill), count);
    }
    Ok(builder.finish_bit_buf())
}

#[cfg(target_endian = "little")]
fn match_views_mixed_set(
    views: &[u128],
    buffers: &[RawBuf],
    valid: Validity<'_>,
    invert: bool,
    inline: &[u128],
    long: &[(u64, &[u8])],
) -> Result<BitBuf> {
    let len = views.len();
    let mut builder = BitBuilder::new(len);
    let xor = if invert { u64::MAX } else { 0 };
    let null_fill = if valid.null_allowed { u64::MAX } else { 0 };
    for (base, valid_w) in (0..len).step_by(64).zip(valid.words()) {
        let count = (len - base).min(64);
        let bits = u64::MAX >> (64 - count);
        let active = valid_w & bits;
        let word = if active == 0 {
            0
        } else {
            let chunk = &views[base..base + count];
            let mut matched = if inline.is_empty() {
                0
            } else {
                comparison_word(chunk, &|v: u128| inline.contains(&v)) & active
            };
            let mut cand = comparison_word(chunk, &|v: u128| {
                let h = v as u64;
                long.iter().any(|&(lh, _)| lh == h)
            }) & active
                & !matched;
            while cand != 0 {
                let i = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let v = chunk[i];
                let h = v as u64;
                let tail = view_long_tail(v, buffers)?;
                if long.iter().any(|&(lh, want)| lh == h && tail == want) {
                    matched |= 1u64 << i;
                }
            }
            (matched ^ xor) & active
        };
        builder.append_word(word | (!active & null_fill), count);
    }
    Ok(builder.finish_bit_buf())
}

#[cfg(target_endian = "little")]
fn match_views_starts_with(
    views: &[u128],
    buffers: &[RawBuf],
    valid: Validity<'_>,
    prefix: &[u8],
) -> Result<BitBuf> {
    let plen = prefix.len();
    if plen == 0 {
        return Ok(valid.apply_const(views.len(), u64::MAX));
    }
    let min_len = u32::try_from(plen).unwrap_or(u32::MAX);
    if plen <= 4 {
        let mut raw = [0u8; 4];
        raw[..plen].copy_from_slice(prefix);
        let want_p4 = u32::from_le_bytes(raw);
        let mask_p4 = u32::MAX >> ((4 - plen) * 8);
        return Ok(compare_words_inv(views, valid, false, |v| {
            (v as u32) >= min_len && (((v >> 32) as u32) & mask_p4) == want_p4
        }));
    }
    let p4 = u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]);
    let inline_check = if plen <= 12 {
        let mut raw = [0u8; 16];
        raw[4..4 + plen].copy_from_slice(prefix);
        let want = u128::from_le_bytes(raw) >> 32;
        let mask = u128::MAX >> (128 - plen * 8);
        Some((want, mask))
    } else {
        None
    };
    let tail_want = &prefix[4..];
    let len = views.len();
    let mut builder = BitBuilder::new(len);
    let null_fill = if valid.null_allowed { u64::MAX } else { 0 };
    for (base, valid_w) in (0..len).step_by(64).zip(valid.words()) {
        let count = (len - base).min(64);
        let bits = u64::MAX >> (64 - count);
        let active = valid_w & bits;
        let word = if active == 0 {
            0
        } else {
            let chunk = &views[base..base + count];
            let mut cand = comparison_word(chunk, &|v: u128| {
                (v as u32) >= min_len && ((v >> 32) as u32) == p4
            }) & active;
            let mut matched = 0u64;
            while cand != 0 {
                let i = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let v = chunk[i];
                let hit = if (v as u32) <= 12 {
                    inline_check.is_some_and(|(want, mask)| ((v >> 32) & mask) == want)
                } else {
                    view_long_tail(v, buffers)?.starts_with(tail_want)
                };
                if hit {
                    matched |= 1u64 << i;
                }
            }
            matched
        };
        builder.append_word(word | (!active & null_fill), count);
    }
    Ok(builder.finish_bit_buf())
}

fn match_views(
    views: &[u128],
    buffers: &[RawBuf],
    valid: Validity<'_>,
    pred: &BytesPredicate,
) -> Result<BitBuf> {
    if let Some(want_empty) = pred.empty_comparison() {
        return Ok(compare_words_inv(views, valid, !want_empty, |v| {
            v as u32 == 0
        }));
    }
    #[cfg(target_endian = "little")]
    {
        const MAX_FAST_VIEW_SET: usize = 12;
        match pred {
            BytesPredicate::Cmp(Comparison::Eq(target) | Comparison::NotEq(target)) => {
                let invert = matches!(pred, BytesPredicate::Cmp(Comparison::NotEq(_)));
                if let Some(want) = encode_inline_view(target) {
                    return Ok(compare_words_inv(views, valid, invert, |v| v == want));
                }
                if let Some(hdr) = encode_long_view_header(target) {
                    return match_views_long_eq(views, buffers, valid, invert, hdr, &target[4..]);
                }
            }
            BytesPredicate::Cmp(Comparison::In(set) | Comparison::NotIn(set))
                if set.len() <= MAX_FAST_VIEW_SET =>
            {
                let invert = matches!(pred, BytesPredicate::Cmp(Comparison::NotIn(_)));
                let mut inline = [0u128; MAX_FAST_VIEW_SET];
                let mut n_inline = 0usize;
                let mut long: [(u64, &[u8]); MAX_FAST_VIEW_SET] = [(0, &[]); MAX_FAST_VIEW_SET];
                let mut n_long = 0usize;
                for item in set {
                    if let Some(v) = encode_inline_view(item) {
                        inline[n_inline] = v;
                        n_inline += 1;
                    } else if let Some(hdr) = encode_long_view_header(item) {
                        long[n_long] = (hdr, &item[4..]);
                        n_long += 1;
                    }
                }
                if n_long == 0 {
                    return Ok(match_views_inline_set(
                        views,
                        valid,
                        invert,
                        &inline[..n_inline],
                    ));
                }
                return match_views_mixed_set(
                    views,
                    buffers,
                    valid,
                    invert,
                    &inline[..n_inline],
                    &long[..n_long],
                );
            }
            BytesPredicate::StartsWith(prefix) => {
                return match_views_starts_with(views, buffers, valid, prefix);
            }
            _ => {}
        }

        match_bytes_borrowed(views.len(), valid, pred, |base, mut active, slices| {
            while active != 0 {
                let i = active.trailing_zeros() as usize;
                active &= active - 1;
                let view = &views[base + i];
                let len = *view as u32 as usize;
                if len <= 12 {
                    slices[i] = &Scalar::as_bytes(std::slice::from_ref(view))[4..4 + len];
                } else {
                    let buffer = ((*view >> 64) as u32) as usize;
                    let start = ((*view >> 96) as u32) as usize;
                    let end = start.checked_add(len).ok_or_else(layout_error)?;
                    slices[i] = buffers
                        .get(buffer)
                        .and_then(|v| v.as_bytes().get(start..end))
                        .ok_or_else(layout_error)?;
                }
            }
            Ok(())
        })
    }
    #[cfg(target_endian = "big")]
    {
        let len = views.len();
        let mut builder = BitBuilder::new(len);
        let null_fill = if valid.null_allowed { u64::MAX } else { 0 };
        let mut inline_bufs = [[0u8; 16]; 64];
        for (base, valid_w) in (0..len).step_by(64).zip(valid.words()) {
            let count = (len - base).min(64);
            let bits = u64::MAX >> (64 - count);
            let active = valid_w & bits;
            let word = if active == 0 {
                0
            } else {
                let mut m = active;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    inline_bufs[i] = views[base + i].to_le_bytes();
                }
                let mut slices: [&[u8]; 64] = [&[]; 64];
                let mut m = active;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let view = views[base + i];
                    let vlen = view as u32 as usize;
                    if vlen <= 12 {
                        slices[i] = &inline_bufs[i][4..4 + vlen];
                    } else {
                        let buffer = ((view >> 64) as u32) as usize;
                        let start = ((view >> 96) as u32) as usize;
                        let end = start.checked_add(vlen).ok_or_else(layout_error)?;
                        slices[i] = buffers
                            .get(buffer)
                            .and_then(|v| v.as_bytes().get(start..end))
                            .ok_or_else(layout_error)?;
                    }
                }
                match_bytes_chunk(&slices, active, pred)
            };
            builder.append_word(word | (!active & null_fill), count);
        }
        Ok(builder.finish_bit_buf())
    }
}

pub(crate) fn match_predicate(
    column: &IrColumn,
    ancestor: Option<BitSlice<'_>>,
    kind: &PhysicalPredicateKind,
) -> Result<BitBuf> {
    use PhysicalPredicateKind as K;
    use TypedPredicate as P;
    let len = column.len();
    if ancestor.is_some_and(|v| v.len() != len) {
        return Err(layout_error());
    }
    let null_allowed = kind.passes_null();
    match kind {
        K::AlwaysTrue => return Ok(constant(len, true)),
        K::AlwaysFalse => return Ok(constant(len, false)),
        K::IsNull | K::IsNotNull | K::Value { .. } => {}
    }
    let mut dicts: Vec<(&Dictionary, usize, Validity<'_>)> = Vec::new();
    let mut column = column;
    let mut cur_ancestor = ancestor.filter(|m| m.null_count() != 0);
    while let IrData::Dict(dict) = column.data() {
        if dicts.len() >= par1_ir::schema::MAX_TYPE_DEPTH {
            return Err(layout_error());
        }
        let cur_len = column.len();
        let cur_valid = Validity {
            own: column.mask().filter(|m| m.null_count() != 0),
            ancestor: cur_ancestor.take(),
            null_allowed,
        };
        dicts.push((dict, cur_len, cur_valid));
        column = dict.values().values();
    }
    let off = column.offset();
    let len = column.len();
    let valid = Validity {
        own: column.mask().filter(|m| m.null_count() != 0),
        ancestor: cur_ancestor,
        null_allowed,
    };
    let mut pass = if matches!(column.data(), IrData::Null) {
        constant(len, null_allowed)
    } else {
        match kind {
            K::IsNull => pack_words(len, valid.words().map(|word| !word)),
            K::IsNotNull => pack_words(len, valid.words()),
            K::Value { pred, .. } => {
                macro_rules! dispatch {
                    ($(($variant:ident, $ty:ty)),* $(,)?) => {
                        match pred {
                            P::Bool(p) => {
                                let IrData::Boolean { values: bits, .. } = column.data() else {
                                    return Err(layout_error());
                                };
                                let bytes = bits.as_slice();
                                valid.rows(len, |i| Ok(match_ord(get_bit(bytes, off + i), p)))?
                            }
                            $(P::$variant(p) => match_prim_ord(
                                column.as_scalar_slice::<$ty>().ok_or_else(layout_error)?,
                                valid,
                                p,
                            ),)*
                            P::Date64FromDays(p) => match_prim_ord(
                                column.as_scalar_slice::<i64>().ok_or_else(layout_error)?,
                                valid,
                                &scale_ord_pred_days_to_ms(p),
                            ),
                            P::Float16(p, mode) => match_f16(
                                column.as_scalar_slice::<u16>().ok_or_else(layout_error)?,
                                valid,
                                p,
                                *mode,
                            ),
                            P::Float32(p, mode) => match_float(
                                column.as_scalar_slice::<f32>().ok_or_else(layout_error)?,
                                valid,
                                p,
                                *mode,
                            ),
                            P::Float64(p, mode) => match_float(
                                column.as_scalar_slice::<f64>().ok_or_else(layout_error)?,
                                valid,
                                p,
                                *mode,
                            ),
                            P::Decimal128(p) => match_ord_words(
                                column.as_scalar_slice::<i128>().ok_or_else(layout_error)?,
                                valid,
                                p,
                            ),
                            P::Decimal256(p) => match_ord_words(
                                column.as_scalar_slice::<Int256>().ok_or_else(layout_error)?,
                                valid,
                                p,
                            ),
                            P::Bytes(p) => match column.data() {
                                IrData::Binary(s) => match_offsets(
                                    s.offsets().as_slice(),
                                    s.values().as_bytes(),
                                    valid,
                                    p,
                                )?,
                                IrData::Utf8(s) => match_offsets(
                                    s.offsets().as_slice(),
                                    s.values().as_bytes(),
                                    valid,
                                    p,
                                )?,
                                IrData::LargeBinary(s) => match_offsets(
                                    s.offsets().as_slice(),
                                    s.values().as_bytes(),
                                    valid,
                                    p,
                                )?,
                                IrData::LargeUtf8(s) => match_offsets(
                                    s.offsets().as_slice(),
                                    s.values().as_bytes(),
                                    valid,
                                    p,
                                )?,
                                IrData::BinaryView(s) => {
                                    match_views(s.as_slice(), s.buffers(), valid, p)?
                                }
                                IrData::Utf8View(s) => {
                                    match_views(s.as_slice(), s.buffers(), valid, p)?
                                }
                                IrData::Fixed { align_log2: 0, .. } => {
                                    let (width, bytes) =
                                        column.as_fixed_bytes().ok_or_else(layout_error)?;
                                    if let Some(want_empty) = p.empty_comparison() {
                                        let pass =
                                            u64::from((width == 0) == want_empty).wrapping_neg();
                                        valid.apply_const(len, pass)
                                    } else {
                                        match_bytes_borrowed(
                                            len,
                                            valid,
                                            p,
                                            |base, mut active, slices| {
                                                while active != 0 {
                                                    let i = active.trailing_zeros() as usize;
                                                    active &= active - 1;
                                                    let at = (base + i) * width;
                                                    slices[i] = &bytes[at..at + width];
                                                }
                                                Ok(())
                                            },
                                        )?
                                    }
                                }
                                _ => return Err(layout_error()),
                            },
                        }
                    };
                }
                for_each_int_pred!(dispatch)
            }
            K::AlwaysTrue | K::AlwaysFalse => unreachable!(),
        }
    };
    for (dict, dict_len, dict_valid) in dicts.into_iter().rev() {
        pass = map_dictionary(dict, dict_len, dict_valid, &pass, null_allowed)?;
    }
    Ok(pass)
}

#[inline(never)]
fn map_dictionary_erased(
    len: usize,
    outer: Validity<'_>,
    mask: BitSlice<'_>,
    null_passes: bool,
    read_key: &mut dyn FnMut(usize) -> Result<usize>,
) -> Result<BitBuf> {
    let mut out = BitBuilder::new(len);
    for i in 0..len {
        let pass = if outer.at(i) {
            let key = read_key(i)?;
            if key >= mask.len() {
                return Err(layout_error());
            }
            mask.is_valid(key)
        } else {
            null_passes
        };
        out.append(pass);
    }
    Ok(out.finish_bit_buf())
}

fn map_dictionary(
    dict: &Dictionary,
    len: usize,
    outer: Validity<'_>,
    pass: &BitBuf,
    null_passes: bool,
) -> Result<BitBuf> {
    let mask = pass.mask();
    macro_rules! map {
        ($keys:expr) => {
            map_dictionary_erased(len, outer, mask, null_passes, &mut |i| {
                usize::try_from($keys[i]).map_err(|_| layout_error())
            })
        };
    }
    match dict.keys_ref() {
        DictKeysRef::I8(v) => map!(v),
        DictKeysRef::I16(v) => map!(v),
        DictKeysRef::I32(v) => map!(v),
        DictKeysRef::I64(v) => map!(v),
        DictKeysRef::U8(v) => map!(v),
        DictKeysRef::U16(v) => map!(v),
        DictKeysRef::U32(v) => map!(v),
        DictKeysRef::U64(v) => map!(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::predicate::Comparison;

    fn val_kind(pred: TypedPredicate, null_allowed: bool) -> PhysicalPredicateKind {
        PhysicalPredicateKind::Value { pred, null_allowed }
    }
    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::{IrSchema, IrType};
    use std::sync::Arc;

    fn bits(input: impl IntoIterator<Item = bool>) -> BitBuf {
        let mut b = BitBuilder::new(0);
        for pass in input {
            b.append(pass);
        }
        b.finish_bit_buf()
    }

    fn valid(input: impl IntoIterator<Item = bool>) -> Option<par1_ir::Validity> {
        par1_ir::Validity::from_bit_buf(bits(input))
    }

    fn actual(bitmap: &BitBuf) -> Vec<bool> {
        let mask = bitmap.mask();
        (0..mask.len()).map(|i| mask.is_valid(i)).collect()
    }

    #[test]
    fn primitive_words_preserve_independent_bitmap_windows() {
        let len = 137;
        let own = bits((0..len + 3).map(|i| i % 5 != 0))
            .into_slice(3, len)
            .unwrap();
        let ancestor = bits((0..len + 7).map(|i| i % 11 != 0))
            .into_slice(7, len)
            .unwrap();
        let column = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec((0..200i32).collect()),
            13,
            len,
            par1_ir::Validity::from_bit_buf(own),
        )
        .unwrap();
        let pred = TypedPredicate::Int32(OrdPredicate::Range {
            lower: Some(22),
            upper: Some(110),
        });
        for null_passes in [false, true] {
            let pass = match_predicate(
                &column,
                Some(ancestor.mask()),
                &val_kind(pred.clone(), null_passes),
            )
            .unwrap();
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
        use par1_ir::buffer::RawBuf;
        use par1_ir::offset::Offsets;
        use par1_ir::values::{BinaryValues, BinaryViews};
        let make_cols = || {
            let own = || {
                par1_ir::Validity::from_bit_buf(
                    bits((0..156).map(|i| i % 11 != 0))
                        .into_slice(4, 151)
                        .unwrap(),
                )
            };
            let o32 = Offsets::try_new(IrBuf::from_vec(ends.clone()), 9, 151).unwrap();
            let c32 = IrColumn::from_binary(
                BinaryValues::try_new(o32, RawBuf::from_vec(values.clone())).unwrap(),
                own(),
            )
            .unwrap();
            let o64 = Offsets::try_new(
                IrBuf::from_vec(ends.iter().copied().map(i64::from).collect()),
                9,
                151,
            )
            .unwrap();
            let c64 = IrColumn::from_large_binary(
                BinaryValues::try_new(o64, RawBuf::from_vec(values.clone())).unwrap(),
                own(),
            )
            .unwrap();
            let vleaf = BinaryViews::try_new(
                IrBuf::from_vec(views.clone()),
                vec![RawBuf::from_vec(values.clone())].into_boxed_slice(),
                9,
                151,
            )
            .unwrap();
            let cv = IrColumn::from_binary_view(vleaf, own()).unwrap();
            [c32, c64, cv]
        };
        for col in make_cols() {
            let ancestor = bits((0..154).map(|i| i % 7 != 0));
            let b = Bytes::from_static;
            type Case = (BytesPredicate, fn(&[u8]) -> bool);
            let cases: [Case; 9] = [
                (
                    BytesPredicate::Cmp(Comparison::Eq(Bytes::new())),
                    <[u8]>::is_empty,
                ),
                (BytesPredicate::Cmp(Comparison::NotEq(Bytes::new())), |v| {
                    !v.is_empty()
                }),
                (BytesPredicate::Cmp(Comparison::Eq(b(b"xyz"))), |v| {
                    v == b"xyz"
                }),
                (BytesPredicate::Cmp(Comparison::NotEq(b(b"xyz"))), |v| {
                    v != b"xyz"
                }),
                (BytesPredicate::StartsWith(b(b"x")), |v| v.starts_with(b"x")),
                (BytesPredicate::EndsWith(b(b"value")), |v| {
                    v.ends_with(b"value")
                }),
                (
                    BytesPredicate::Cmp(Comparison::In(vec![Bytes::new(), b(b"xyz")])),
                    |v| v.is_empty() || v == b"xyz",
                ),
                (
                    BytesPredicate::Cmp(Comparison::NotIn(vec![Bytes::new(), b(b"xyz")])),
                    |v| !v.is_empty() && v != b"xyz",
                ),
                (
                    BytesPredicate::Cmp(Comparison::Range {
                        lower: Some((b(b"x"), false)),
                        upper: Some((b(b"xyz"), true)),
                    }),
                    |v| v.len() > 1 && v.starts_with(b"x"),
                ),
            ];
            for len in [0, 1, 63, 64, 65, 128, 141] {
                let mask = ancestor.mask().window(9, len).unwrap();
                for (pred, reference) in &cases {
                    for null_passes in [false, true] {
                        let sliced = col.slice(5, len).unwrap();
                        let pass = match_predicate(
                            &sliced,
                            Some(mask),
                            &val_kind(TypedPredicate::Bytes(pred.clone()), null_passes),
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
        evaluate: impl Fn(&[T], Validity<'_>) -> BitBuf,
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
            OrdPredicate::Eq(min),
            OrdPredicate::NotEq(max),
            OrdPredicate::Range {
                lower: Some(lo),
                upper: Some(hi),
            },
            OrdPredicate::Range {
                lower: Some(max),
                upper: None,
            },
            OrdPredicate::Range {
                lower: None,
                upper: Some(min),
            },
            OrdPredicate::In(vec![lo, hi]),
            OrdPredicate::NotIn(vec![min, max]),
        ] {
            check_windows(
                pattern,
                |v| match_ord(v, &pred),
                |v, mask| match_ord_words(v, mask, &pred),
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

    fn check_float<T: Copy + PartialOrd>(
        pattern: &[T],
        is_nan: impl Fn(T) -> bool,
        eval: impl Fn(&[T], Validity<'_>, &FloatPredicate<T>) -> BitBuf,
    ) {
        let [neg_zero, pos_zero, one, ..] = *pattern else {
            panic!("short pattern")
        };
        let points = [
            FloatPredicate::Eq(pos_zero),
            FloatPredicate::NotEq(neg_zero),
            FloatPredicate::In(vec![pos_zero, one]),
            FloatPredicate::NotIn(vec![pos_zero, one]),
        ];
        let lower = [None, Some((neg_zero, true)), Some((pos_zero, false))];
        let upper = [None, Some((one, true)), Some((one, false))];
        let ranges = lower
            .into_iter()
            .flat_map(|lower| upper.map(|upper| FloatPredicate::Range { lower, upper }));
        for pred in points.into_iter().chain(ranges) {
            check_windows(
                pattern,
                |v| match &pred {
                    FloatPredicate::Eq(rhs) => v == *rhs,
                    FloatPredicate::NotEq(rhs) => v != *rhs,
                    FloatPredicate::In(set) => set.contains(&v),
                    FloatPredicate::NotIn(set) => !set.contains(&v),
                    FloatPredicate::Range { lower, upper } => {
                        !is_nan(v)
                            && lower.is_none_or(|(lo, inc)| if inc { v >= lo } else { v > lo })
                            && upper.is_none_or(|(hi, inc)| if inc { v <= hi } else { v < hi })
                    }
                },
                |v, mask| eval(v, mask, &pred),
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
            |v, mask, pred| {
                let raw: Vec<u16> = v.iter().map(|x| x.to_bits()).collect();
                match_f16(&raw, mask, pred, FloatOrder::Ieee)
            },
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
            match_prim_float,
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
            match_prim_float,
        );
    }

    #[test]
    fn fixed_binary_respects_empty_fast_path_and_nonempty_windows() {
        use bytes::Bytes;
        let col = IrColumn::from_fixed(
            &IrType::FixedSizeBinary(2),
            par1_ir::buffer::RawBuf::from_vec(b"aaaaabbbcc".to_vec()),
            1,
            4,
            valid([true, false, true, true]),
        )
        .unwrap();
        let slice = col.slice(1, 3).unwrap();
        let eq = val_kind(
            TypedPredicate::Bytes(BytesPredicate::Cmp(Comparison::Eq(Bytes::new()))),
            true,
        );
        assert_eq!(
            actual(&match_predicate(&slice, None, &eq).unwrap()),
            [true, false, false]
        );
        let prefix = val_kind(
            TypedPredicate::Bytes(BytesPredicate::StartsWith(Bytes::from_static(b"b"))),
            false,
        );
        assert_eq!(
            actual(&match_predicate(&slice, None, &prefix).unwrap()),
            [false, true, false]
        );
    }

    #[test]
    fn struct_windows_accumulate_offsets_and_parent_validity() {
        let leaf = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec((10..20i32).collect()),
            1,
            7,
            None,
        )
        .unwrap();
        let inner = IrColumn::from_struct(
            vec![leaf],
            1,
            6,
            valid([true, true, false, true, true, true]),
        )
        .unwrap();
        let outer = IrColumn::from_struct(vec![inner], 2, 3, valid([true, false, true])).unwrap();
        let view = struct_leaf(&outer, &[0, 0]).unwrap();
        let pred = val_kind(TypedPredicate::Int32(OrdPredicate::Eq(16)), false);
        let pass = match_predicate(view.column(), view.ancestor_mask(), &pred).unwrap();
        assert_eq!(actual(&pass), [false, false, true]);
        let nulls = match_predicate(
            view.column(),
            view.ancestor_mask(),
            &PhysicalPredicateKind::IsNull,
        )
        .unwrap();
        assert_eq!(actual(&nulls), [true, true, false]);

        let view = struct_leaf(&outer, &[0, 0]).unwrap();
        let before = view.column().as_scalar_slice::<i32>().unwrap().as_ptr() as usize;
        let callback = |input: &IrColumn, data_type: &IrType| {
            assert_eq!(*data_type, IrType::Int32);
            let slice = input.as_scalar_slice::<i32>().unwrap();
            assert_eq!(slice.as_ptr() as usize, before);
            assert_eq!(slice, [14, 15, 16]);
            let own = input.mask().unwrap();
            assert_eq!(
                (0..input.len())
                    .map(|i| own.is_valid(i))
                    .collect::<Vec<_>>(),
                [false, false, true]
            );
            Ok(constant(input.len(), true))
        };
        let pass = run_column_filter(
            view.column(),
            &IrType::Int32,
            view.ancestor_mask(),
            &callback,
        )
        .unwrap();
        assert_eq!(actual(&pass), [false, false, true]);
    }

    #[test]
    fn dictionary_logical_nulls_include_ancestor_key_and_value() {
        use par1_ir::column::{DictKeys, SharedDict};
        use par1_ir::schema::DictKey;
        let values = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![7i32, 99]),
            0,
            2,
            valid([true, false]),
        )
        .unwrap();
        let shared = SharedDict::new(values);
        let col = IrColumn::try_new_dict(
            DictKeys::I8(IrBuf::from_vec(vec![0, 0, -1, 1, 0])),
            shared,
            1,
            4,
            valid([true, false, true, true]),
        )
        .unwrap();
        let dict_ty = IrType::Dict {
            key: DictKey::I8,
            value: Box::new(IrType::Int32),
            ordered: false,
        };
        let ancestor = bits([false, true, true, true]);
        let nulls =
            match_predicate(&col, Some(ancestor.mask()), &PhysicalPredicateKind::IsNull).unwrap();
        assert_eq!(actual(&nulls), [true, true, true, false]);
        let eq = val_kind(TypedPredicate::Int32(OrdPredicate::Eq(7)), false);
        let pass = match_predicate(&col, Some(ancestor.mask()), &eq).unwrap();
        assert_eq!(actual(&pass), [false, false, false, true]);
        let callback = |input: &IrColumn, data_type: &IrType| {
            assert!(matches!(data_type, IrType::Dict { .. }));
            assert_eq!(input.mask().unwrap().null_count(), 2);
            Ok(constant(input.len(), true))
        };
        let pass = run_column_filter(&col, &dict_ty, Some(ancestor.mask()), &callback).unwrap();
        assert_eq!(actual(&pass), [false, false, false, true]);
    }

    #[test]
    fn dictionary_zero_width_fixed_binary_remaps_empty_comparisons_to_rows() {
        use bytes::Bytes;
        use par1_ir::column::{DictKeys, SharedDict};
        let values = IrColumn::from_fixed(
            &IrType::FixedSizeBinary(0),
            RawBuf::empty(),
            0,
            2,
            valid([true, false]),
        )
        .unwrap();
        let shared = SharedDict::new(values);
        let col = IrColumn::try_new_dict(
            DictKeys::I8(IrBuf::from_vec(vec![0, 1, 0, -1, 0, 1])),
            shared,
            1,
            5,
            valid([true, true, false, true, true]),
        )
        .unwrap();
        // Windowed rows (offset 1, len 5): [dict null, b"", key null, b"", dict null].
        let eq = BytesPredicate::Cmp(Comparison::Eq(Bytes::new()));
        let ne = BytesPredicate::Cmp(Comparison::NotEq(Bytes::new()));
        assert_eq!(
            actual(
                &match_predicate(
                    &col,
                    None,
                    &val_kind(TypedPredicate::Bytes(eq.clone()), false)
                )
                .unwrap()
            ),
            [false, true, false, true, false]
        );
        assert_eq!(
            actual(
                &match_predicate(&col, None, &val_kind(TypedPredicate::Bytes(eq), true)).unwrap()
            ),
            [true, true, true, true, true]
        );
        assert_eq!(
            actual(
                &match_predicate(
                    &col,
                    None,
                    &val_kind(TypedPredicate::Bytes(ne.clone()), false)
                )
                .unwrap()
            ),
            [false, false, false, false, false]
        );
        assert_eq!(
            actual(
                &match_predicate(&col, None, &val_kind(TypedPredicate::Bytes(ne), true)).unwrap()
            ),
            [true, false, true, false, true]
        );
    }

    #[test]
    fn float16_comparison_keeps_both_zeroes_and_excludes_nan_from_range() {
        let col = IrColumn::from_typed(
            &IrType::Float16,
            IrBuf::from_vec(vec![0u16, 0x8000, 0x7e00, 1, 0x8001]),
            0,
            5,
            None,
        )
        .unwrap();
        let eq = val_kind(
            TypedPredicate::Float16(FloatPredicate::Eq(F16::ZERO), FloatOrder::Ieee),
            false,
        );
        assert_eq!(
            actual(&match_predicate(&col, None, &eq).unwrap()),
            [true, true, false, false, false]
        );
        let range = val_kind(
            TypedPredicate::Float16(
                FloatPredicate::Range {
                    lower: None,
                    upper: None,
                },
                FloatOrder::Ieee,
            ),
            false,
        );
        assert_eq!(
            actual(&match_predicate(&col, None, &range).unwrap()),
            [true, true, false, true, true]
        );
    }

    #[test]
    fn callback_masks_check_length_and_override_logical_nulls() {
        struct Select;
        impl ColumnFilter for Select {
            fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<BitBuf> {
                assert_eq!(*data_type, IrType::Date64);
                assert_eq!(values.mask().unwrap().null_count(), 1);
                bits([true, false, false, true])
                    .into_slice(1, 2)
                    .map_err(Into::into)
            }
            fn passes_null(&self) -> bool {
                true
            }
        }
        let col = IrColumn::from_typed(
            &IrType::Date64,
            IrBuf::from_vec(vec![0i64, 0]),
            0,
            2,
            valid([true, false]),
        )
        .unwrap();
        assert_eq!(
            actual(&run_column_filter(&col, &IrType::Date64, None, &Select).unwrap()),
            [false, true]
        );
        let short = |_: &IrColumn, _: &IrType| Ok(constant(1, true));
        assert!(run_column_filter(&col, &IrType::Date64, None, &short).is_err());
        let batch = IrBatch::try_new(Arc::new(IrSchema::new(vec![])), vec![], 2).unwrap();
        let short = |_: &IrBatch| Ok(constant(1, true));
        assert!(run_batch_filter(&batch, &short).is_err());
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
        }
        // Single-bit positions and alternating patterns.
        for bit in 0..64 {
            let mut flags = [0u8; 64];
            flags[bit] = 1;
            let expected = 1u64 << bit;
            assert_eq!(pack_flags64(&flags), expected, "bit={bit}");
        }
    }

    #[test]
    fn match_views_fast_paths_match_reference_across_inline_long_nulls_and_lengths() {
        use bytes::Bytes;
        use par1_ir::buffer::{IrBuf, RawBuf};
        use par1_ir::values::Utf8Views;

        let corpus: &[Option<&str>] = &[
            None,
            Some(""),
            Some("M"),
            Some("D"),
            Some("U"),
            Some("foo_"),
            Some("Primary"),
            Some("Secondary"),
            Some("2 yr Degree"),
            Some("4 yr Degree"),
            Some("123456789012"),
            Some("1234567890123"),
            Some("Advanced Degree"),
            Some("Advanced Diploma"),
            Some("Advanced"),
            Some("Adv"),
            Some("foo_bar_baz_qux_12345"),
        ];

        let mut pool_bytes = Vec::new();
        let mut make_col = |n: usize| -> (IrColumn, Vec<Option<&'static str>>) {
            pool_bytes.clear();
            let mut views = Vec::with_capacity(n);
            let mut val_bits = BitBuilder::new(n);
            let mut logical = Vec::with_capacity(n);
            for i in 0..n {
                let item = corpus[i % corpus.len()];
                logical.push(item);
                match item {
                    None => {
                        views.push(0u128);
                        val_bits.append(false);
                    }
                    Some(s) => {
                        val_bits.append(true);
                        let b = s.as_bytes();
                        let mut raw = [0u8; 16];
                        raw[..4].copy_from_slice(&(b.len() as u32).to_le_bytes());
                        if b.len() <= 12 {
                            raw[4..4 + b.len()].copy_from_slice(b);
                        } else {
                            let off = pool_bytes.len() as u32;
                            pool_bytes.extend_from_slice(b);
                            raw[4..8].copy_from_slice(&b[..4]);
                            raw[8..12].copy_from_slice(&0u32.to_le_bytes());
                            raw[12..16].copy_from_slice(&off.to_le_bytes());
                        }
                        views.push(u128::from_le_bytes(raw));
                    }
                }
            }
            let buf = RawBuf::from_vec(pool_bytes.clone());
            let uv = Utf8Views::try_new(IrBuf::from_vec(views), Box::new([buf]), 0, n).unwrap();
            let vbuf = val_bits.finish_bit_buf();
            let validity = par1_ir::Validity::from_mask(vbuf.mask()).unwrap();
            let col = IrColumn::from_utf8_view(uv, validity).unwrap();
            (col, logical)
        };

        let preds: Vec<BytesPredicate> = vec![
            BytesPredicate::Cmp(Comparison::Eq(Bytes::from_static(b""))),
            BytesPredicate::Cmp(Comparison::NotEq(Bytes::from_static(b""))),
            BytesPredicate::Cmp(Comparison::Eq(Bytes::from_static(b"M"))),
            BytesPredicate::Cmp(Comparison::NotEq(Bytes::from_static(b"M"))),
            BytesPredicate::Cmp(Comparison::Eq(Bytes::from_static(b"4 yr Degree"))),
            BytesPredicate::Cmp(Comparison::Eq(Bytes::from_static(b"123456789012"))),
            BytesPredicate::Cmp(Comparison::Eq(Bytes::from_static(b"Advanced Degree"))),
            BytesPredicate::Cmp(Comparison::NotEq(Bytes::from_static(b"Advanced Degree"))),
            BytesPredicate::Cmp(Comparison::In(vec![])),
            BytesPredicate::Cmp(Comparison::NotIn(vec![])),
            BytesPredicate::Cmp(Comparison::In(vec![
                Bytes::from_static(b"D"),
                Bytes::from_static(b"M"),
                Bytes::from_static(b"U"),
            ])),
            BytesPredicate::Cmp(Comparison::NotIn(vec![
                Bytes::from_static(b"D"),
                Bytes::from_static(b"M"),
                Bytes::from_static(b"U"),
            ])),
            BytesPredicate::Cmp(Comparison::In(vec![
                Bytes::from_static(b"4 yr Degree"),
                Bytes::from_static(b"Advanced Degree"),
                Bytes::from_static(b"Primary"),
            ])),
            BytesPredicate::Cmp(Comparison::NotIn(vec![
                Bytes::from_static(b"4 yr Degree"),
                Bytes::from_static(b"Advanced Degree"),
                Bytes::from_static(b"Primary"),
            ])),
            BytesPredicate::Cmp(Comparison::In(vec![
                Bytes::from_static(b"Advanced Degree"),
                Bytes::from_static(b"foo_bar_baz_qux_12345"),
            ])),
            BytesPredicate::Cmp(Comparison::In(vec![
                Bytes::from_static(b"1"),
                Bytes::from_static(b"2"),
                Bytes::from_static(b"D"),
                Bytes::from_static(b"M"),
                Bytes::from_static(b"Primary"),
                Bytes::from_static(b"Secondary"),
                Bytes::from_static(b"U"),
                Bytes::from_static(b"foo_"),
                Bytes::from_static(b"zzz"),
            ])),
            BytesPredicate::StartsWith(Bytes::from_static(b"A")),
            BytesPredicate::StartsWith(Bytes::from_static(b"Adv")),
            BytesPredicate::StartsWith(Bytes::from_static(b"foo_")),
            BytesPredicate::StartsWith(Bytes::from_static(b"Advanced")),
            BytesPredicate::StartsWith(Bytes::from_static(b"Advanced Deg")),
            BytesPredicate::StartsWith(Bytes::from_static(b"Advanced Degree")),
        ];

        for n in [0usize, 1, 17, 63, 64, 65, 130] {
            let (col, logical) = make_col(n);
            let mut ancestor_b = BitBuilder::new(n);
            for i in 0..n {
                ancestor_b.append(!i.is_multiple_of(7));
            }
            let ancestor = ancestor_b.finish_bit_buf();

            for pred in &preds {
                for null_allowed in [false, true] {
                    for use_ancestor in [false, true] {
                        let kind = val_kind(TypedPredicate::Bytes(pred.clone()), null_allowed);
                        let got = actual(
                            &match_predicate(&col, use_ancestor.then(|| ancestor.mask()), &kind)
                                .unwrap(),
                        );
                        let expected: Vec<bool> = (0..n)
                            .map(|i| {
                                let ancestor_ok = !use_ancestor || !i.is_multiple_of(7);
                                match (ancestor_ok, logical[i]) {
                                    (true, Some(s)) => pred.matches_slice(s.as_bytes()),
                                    _ => null_allowed,
                                }
                            })
                            .collect();
                        assert_eq!(
                            got, expected,
                            "mismatch n={n} null_allowed={null_allowed} use_ancestor={use_ancestor} pred={pred:?}"
                        );
                    }
                }
            }
        }
    }
}
