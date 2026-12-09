//! Page-wide raw-buffer primitive predicate evaluation on `PLAIN` pages.
//!
//! Evaluates fixed-width primitive predicates (`i32`, `u32`, `i64`, `u64`,
//! `f32`, `f64`, and narrowed `INT32 -> i16/u16/i8/u8`) directly over
//! materialized `PLAIN` page bytes without constructing full-window
//! value vectors for rejected rows:
//! - In [`PlainEvalMode::Consume`] (`FilterOnly`), evaluates L2-hot tiles
//!   directly into bitmask words via [`FilterPrimitive`] with zero heap value
//!   buffer allocation.
//! - In [`PlainEvalMode::Select`] (`FilterAndOutput`), fuses SIMD comparison
//!   with [`compact_by_mask`] compress-store in a single L1-hot pass directly
//!   into the surviving output [`IrColumn`].
//! - Narrowed [`WindowSelection::Mask`] windows skip zero-selected pages
//!   without decompression, skip `w == 0` 64-row words without touching page
//!   bytes, scalar-probe sparse (`pop <= 8`) words, truncate dead page tails
//!   via [`PageDemand`], and defer trailing skips.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::{Encoding, Type as PhysicalType};
use par1_ir::Bitmap;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData, IrColumn, IrNulls, Scalar, Values as Storage};
use par1_ir::schema::{DataType, TimeUnit};
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::filter::{
    CompactPrimitive, FilterPrimitive, PrimPred, compact_by_mask, match_float_scalar,
    match_int_scalar,
};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::decode::{
    narrow_i32_bytes_to_i8, narrow_i32_bytes_to_i16, narrow_i32_bytes_to_u8,
    narrow_i32_bytes_to_u16,
};

use super::super::page::DataHeader;
use super::super::value::Batch;
use super::FlatLeaf;
use super::demand::{PageDemand, PageMask};
use super::dict_eval::deposit_dense_bits;
use super::page_decoder::PageDecoder;
use super::plain_eval::PlainEvalMode;
use crate::filter::compile::TypedPredicate;
use crate::filter::eval::{float_pred_to_prim, ord_pred_to_prim};
use crate::selection::{MaskSlice, WindowSelection};

/// L1-hot chunk size (256 rows = at most 2 KiB of 64-bit values).
const CHUNK_ROWS: usize = 256;

/// Fixed-width `PLAIN` physical/target pair supported by raw-buffer SIMD
/// evaluation and fused compress-store output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlainFixedKind {
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    I32ToI16,
    I32ToU16,
    I32ToI8,
    I32ToU8,
}

impl PlainFixedKind {
    /// Returns the raw-buffer fixed `PLAIN` kind for `(physical, target)`, or
    /// `None` if the column uses widening/checked conversion, variable bytes,
    /// booleans, decimals from `INT64`/`FLBA`, or dictionaries.
    pub(crate) fn from_column(physical: PhysicalType, target: &DataType) -> Option<Self> {
        use DataType as D;
        use PhysicalType as P;
        match (physical, target) {
            (
                P::INT32,
                D::Int32
                | D::Date32
                | D::Time32(TimeUnit::Second | TimeUnit::Millisecond)
                | D::Decimal32(..),
            ) => Some(Self::I32),
            (P::INT32, D::UInt32) => Some(Self::U32),
            (P::INT32, D::Int16) => Some(Self::I32ToI16),
            (P::INT32, D::UInt16) => Some(Self::I32ToU16),
            (P::INT32, D::Int8) => Some(Self::I32ToI8),
            (P::INT32, D::UInt8) => Some(Self::I32ToU8),
            (
                P::INT64,
                D::Int64
                | D::Date64
                | D::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
                | D::Timestamp(..)
                | D::Duration(_)
                | D::Decimal64(..),
            ) => Some(Self::I64),
            (P::INT64, D::UInt64) => Some(Self::U64),
            (P::FLOAT, D::Float32) => Some(Self::F32),
            (P::DOUBLE, D::Float64) => Some(Self::F64),
            _ => None,
        }
    }
}

/// Specification of one raw-buffer fixed `PLAIN` physical/logical mapping.
trait PlainFixedSpec {
    type Out: FilterPrimitive + CompactPrimitive + Scalar + Default;
    const PHYS_WIDTH: usize;
    const NATIVE_LE: bool;

    fn read_one(bytes: &[u8]) -> Self::Out;
    fn decode_chunk(raw: &[u8], out: &mut [Self::Out]);
    fn match_scalar(v: Self::Out, pred: PrimPred<'_, Self::Out>) -> bool;
    fn wrap_column(values: Vec<Self::Out>, nulls: Option<IrNulls>) -> Result<IrColumn>;
}

macro_rules! impl_native_spec {
    ($name:ident, $t:ty, $width:literal, $col_variant:ident, $matcher:ident) => {
        struct $name;
        impl PlainFixedSpec for $name {
            type Out = $t;
            const PHYS_WIDTH: usize = $width;
            const NATIVE_LE: bool = true;

            #[inline(always)]
            fn read_one(bytes: &[u8]) -> $t {
                let b: [u8; $width] = bytes[..$width].try_into().expect("checked byte width");
                <$t>::from_le_bytes(b)
            }

            #[inline(always)]
            fn decode_chunk(raw: &[u8], out: &mut [$t]) {
                #[cfg(target_endian = "little")]
                {
                    debug_assert_eq!(raw.len(), out.len() * $width);
                    // SAFETY: `raw` has `out.len() * $width` bytes; `$t` is a
                    // little-endian primitive with no invalid bit patterns.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            raw.as_ptr(),
                            out.as_mut_ptr().cast::<u8>(),
                            raw.len(),
                        );
                    }
                }
                #[cfg(not(target_endian = "little"))]
                for (d, c) in out.iter_mut().zip(raw.chunks_exact($width)) {
                    *d = Self::read_one(c);
                }
            }

            #[inline(always)]
            fn match_scalar(v: $t, pred: PrimPred<'_, $t>) -> bool {
                $matcher(v, pred)
            }

            fn wrap_column(values: Vec<$t>, nulls: Option<IrNulls>) -> Result<IrColumn> {
                let len = values.len();
                Ok(IrColumn::new(
                    ColumnData::$col_variant(Storage::Owned(values)),
                    0,
                    len,
                    nulls,
                )?)
            }
        }
    };
}

impl_native_spec!(SpecI32, i32, 4, Int32, match_int_scalar);
impl_native_spec!(SpecU32, u32, 4, UInt32, match_int_scalar);
impl_native_spec!(SpecI64, i64, 8, Int64, match_int_scalar);
impl_native_spec!(SpecU64, u64, 8, UInt64, match_int_scalar);
impl_native_spec!(SpecF32, f32, 4, Float32, match_float_scalar);
impl_native_spec!(SpecF64, f64, 8, Float64, match_float_scalar);

macro_rules! impl_narrow_spec {
    ($name:ident, $t:ty, $narrow_fn:ident, $col_variant:ident) => {
        struct $name;
        impl PlainFixedSpec for $name {
            type Out = $t;
            const PHYS_WIDTH: usize = 4;
            const NATIVE_LE: bool = false;

            #[inline(always)]
            fn read_one(bytes: &[u8]) -> $t {
                let b: [u8; 4] = bytes[..4].try_into().expect("checked 4-byte i32");
                i32::from_le_bytes(b) as $t
            }

            #[inline(always)]
            fn decode_chunk(raw: &[u8], out: &mut [$t]) {
                $narrow_fn(raw, out);
            }

            #[inline(always)]
            fn match_scalar(v: $t, pred: PrimPred<'_, $t>) -> bool {
                match_int_scalar(v, pred)
            }

            fn wrap_column(values: Vec<$t>, nulls: Option<IrNulls>) -> Result<IrColumn> {
                let len = values.len();
                Ok(IrColumn::new(
                    ColumnData::$col_variant(Storage::Owned(values)),
                    0,
                    len,
                    nulls,
                )?)
            }
        }
    };
}

impl_narrow_spec!(SpecI32ToI16, i16, narrow_i32_bytes_to_i16, Int16);
impl_narrow_spec!(SpecI32ToU16, u16, narrow_i32_bytes_to_u16, UInt16);
impl_narrow_spec!(SpecI32ToI8, i8, narrow_i32_bytes_to_i8, Int8);
impl_narrow_spec!(SpecI32ToU8, u8, narrow_i32_bytes_to_u8, UInt8);

#[inline]
fn is_plain(header: &DataHeader) -> bool {
    header.encoding.known() == Some(Encoding::PLAIN)
}

#[inline]
fn eof_fixed(pos: usize, count: usize, width: usize, total: usize) -> ParquetError {
    ParquetError::EOF(format!(
        "{count} PLAIN values of {width} bytes at offset {pos} exceed {total}-byte page"
    ))
}

#[inline]
fn checked_end(pos: usize, count: usize, width: usize, total: usize) -> Result<usize> {
    count
        .checked_mul(width)
        .and_then(|b| pos.checked_add(b))
        .filter(|&end| end <= total)
        .ok_or_else(|| eof_fixed(pos, count, width, total))
}

/// Extracts up to 64 bits starting at `bit_pos` from `words`, zero-padded past
/// the end of `words`.
#[inline(always)]
fn extract_bits_words(words: &[u64; 4], bit_pos: usize) -> u64 {
    let idx = bit_pos / 64;
    let shift = bit_pos % 64;
    let lo = words.get(idx).copied().unwrap_or(0);
    if shift == 0 {
        lo
    } else {
        let hi = words.get(idx + 1).copied().unwrap_or(0);
        (lo >> shift) | (hi << (64 - shift))
    }
}

/// Output accumulator for [`PlainEvalMode::Select`].
struct FixedSink<T> {
    values: Vec<T>,
    batch: Batch,
}

impl<T> FixedSink<T> {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            batch: Batch::default(),
        }
    }
}

/// Evaluates `count` (`<= CHUNK_ROWS`) contiguous non-null values from `raw`
/// (`raw.len() == count * S::PHYS_WIDTH`) into `words`, optionally compacting
/// surviving lanes straight into `sink` (with mask `sel_words` intersected if
/// present).
#[inline]
fn eval_dense_chunk<S: PlainFixedSpec>(
    raw: &[u8],
    count: usize,
    pred: Option<PrimPred<'_, S::Out>>,
    tmp: &mut [S::Out; CHUNK_ROWS],
    words: &mut [u64; 4],
) -> bool {
    let n_words = count.div_ceil(64);
    let zero_copy_aligned = S::NATIVE_LE
        && cfg!(target_endian = "little")
        && (raw.as_ptr() as usize).is_multiple_of(align_of::<S::Out>());

    if let Some(p) = pred {
        if zero_copy_aligned {
            // SAFETY: `S::NATIVE_LE` guarantees `size_of::<S::Out>() == S::PHYS_WIDTH`,
            // `raw` is aligned to `align_of::<S::Out>()` and has `count * S::PHYS_WIDTH`
            // bytes, and `S::Out` is a primitive with no invalid bit patterns.
            let slice = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<S::Out>(), count) };
            S::Out::eval_words_into(slice, p, &mut words[..n_words]);
            return true;
        }
        S::decode_chunk(raw, &mut tmp[..count]);
        S::Out::eval_words_into(&tmp[..count], p, &mut words[..n_words]);
        false
    } else {
        for (i, w) in words[..n_words].iter_mut().enumerate() {
            let rem = count - i * 64;
            *w = if rem >= 64 {
                u64::MAX
            } else {
                low_bits(rem as u32)
            };
        }
        if !zero_copy_aligned {
            S::decode_chunk(raw, &mut tmp[..count]);
        }
        zero_copy_aligned
    }
}

/// Evaluates `n` contiguous non-null rows starting at `pos` with no prior
/// selection mask (`PageMask::All`).
fn eval_all_non_null<S: PlainFixedSpec>(
    data: &[u8],
    mut pos: usize,
    n: usize,
    pred: Option<PrimPred<'_, S::Out>>,
    out: &mut BitBufferBuilder,
    mut sink: Option<&mut FixedSink<S::Out>>,
) -> Result<usize> {
    let total = data.len();
    let mut tmp = [S::Out::default(); CHUNK_ROWS];
    let mut words = [0u64; 4];
    let mut done = 0usize;
    while done < n {
        let count = (n - done).min(CHUNK_ROWS);
        let end = checked_end(pos, count, S::PHYS_WIDTH, total)?;
        let raw = &data[pos..end];
        let used_zero_copy = eval_dense_chunk::<S>(raw, count, pred, &mut tmp, &mut words);
        let mut hits = 0usize;
        let mut rem = count;
        for &w in &words[..count.div_ceil(64)] {
            let take = rem.min(64);
            let masked = w & low_bits(take as u32);
            out.append_word(masked, take);
            hits += masked.count_ones() as usize;
            rem -= take;
        }
        if let Some(s) = sink.as_deref_mut()
            && hits > 0
        {
            let slice = if used_zero_copy {
                // SAFETY: `eval_dense_chunk` verified native LE alignment and length.
                unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<S::Out>(), count) }
            } else {
                &tmp[..count]
            };
            compact_by_mask(slice, &words[..count.div_ceil(64)], &mut s.values);
            s.batch.valid(hits);
        }
        pos = end;
        done += count;
    }
    Ok(pos)
}

/// Evaluates `len` contiguous non-null rows under an active [`MaskSlice`]
/// starting at `sel_off`, skipping `sel_w == 0` words and scalar-probing
/// sparse (`pop <= 8`) words.
#[expect(
    clippy::too_many_arguments,
    reason = "internal fixed-width PLAIN narrowed-mask evaluator"
)]
fn eval_selected_non_null<S: PlainFixedSpec>(
    data: &[u8],
    mut pos: usize,
    active: MaskSlice<'_>,
    sel_off: usize,
    len: usize,
    pred: Option<PrimPred<'_, S::Out>>,
    out: &mut BitBufferBuilder,
    mut sink: Option<&mut FixedSink<S::Out>>,
) -> Result<usize> {
    let _ = checked_end(pos, len, S::PHYS_WIDTH, data.len())?;
    let mut tmp = [S::Out::default(); 64];
    let mut row = 0usize;
    while row < len {
        let (sel_w, raw_w_len) = active.word_at(sel_off + row);
        let w_len = raw_w_len.min(len - row);
        let sel_w = sel_w & low_bits(w_len as u32);
        let next_pos = pos + w_len * S::PHYS_WIDTH;
        if sel_w == 0 {
            out.append_n(w_len, false);
            pos = next_pos;
            row += w_len;
            continue;
        }
        let pop = sel_w.count_ones();
        if pop <= 8 {
            let mut m = sel_w;
            let mut hit_w = 0u64;
            let mut hits = 0usize;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                let off = pos + b * S::PHYS_WIDTH;
                let v = S::read_one(&data[off..off + S::PHYS_WIDTH]);
                let ok = match pred {
                    Some(p) => S::match_scalar(v, p),
                    None => true,
                };
                if ok {
                    hit_w |= 1u64 << b;
                    hits += 1;
                    if let Some(s) = sink.as_deref_mut() {
                        s.values.push(v);
                    }
                }
            }
            out.append_word(hit_w, w_len);
            if let Some(s) = sink.as_deref_mut()
                && hits > 0
            {
                s.batch.valid(hits);
            }
            pos = next_pos;
            row += w_len;
            continue;
        }

        let raw = &data[pos..next_pos];
        let zero_copy_aligned = S::NATIVE_LE
            && cfg!(target_endian = "little")
            && (raw.as_ptr() as usize).is_multiple_of(align_of::<S::Out>());
        let slice: &[S::Out] = if zero_copy_aligned {
            // SAFETY: native LE, aligned, exact length `w_len`.
            unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<S::Out>(), w_len) }
        } else {
            S::decode_chunk(raw, &mut tmp[..w_len]);
            &tmp[..w_len]
        };
        let cmp_w = match pred {
            Some(p) => S::Out::eval_word(slice, p),
            None => low_bits(w_len as u32),
        };
        let hit_w = cmp_w & sel_w;
        out.append_word(hit_w, w_len);
        let hits = hit_w.count_ones() as usize;
        if let Some(s) = sink.as_deref_mut()
            && hits > 0
        {
            compact_by_mask(slice, &[hit_w], &mut s.values);
            s.batch.valid(hits);
        }
        pos = next_pos;
        row += w_len;
    }
    Ok(pos)
}

/// Evaluates one nullable chunk of `chunk_rows` (`<= CHUNK_ROWS`) with
/// pre-decoded `valid_bits` (`0 < nulls < chunk_rows`).
#[expect(
    clippy::too_many_arguments,
    reason = "internal nullable fixed-width PLAIN chunk evaluator"
)]
fn eval_mixed_null_chunk<S: PlainFixedSpec>(
    data: &[u8],
    pos: usize,
    chunk_rows: usize,
    valid_count: usize,
    valid_bits: &[u8],
    active: Option<(MaskSlice<'_>, usize)>,
    pred: Option<PrimPred<'_, S::Out>>,
    null_allowed: bool,
    fast_bmi2: bool,
    tmp: &mut [S::Out; CHUNK_ROWS],
    dense_words: &mut [u64; 4],
    out: &mut BitBufferBuilder,
    mut sink: Option<&mut FixedSink<S::Out>>,
) -> Result<usize> {
    let end = checked_end(pos, valid_count, S::PHYS_WIDTH, data.len())?;
    let raw = &data[pos..end];
    let used_zero_copy = eval_dense_chunk::<S>(raw, valid_count, pred, tmp, dense_words);
    let dense_slice: &[S::Out] = if used_zero_copy {
        // SAFETY: `eval_dense_chunk` verified native LE alignment and length.
        unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<S::Out>(), valid_count) }
    } else {
        &tmp[..valid_count]
    };

    let mut dense_pos = 0usize;
    let mut sub = 0usize;
    while sub < chunk_rows {
        let w_len = (chunk_rows - sub).min(64);
        let width_mask = low_bits(w_len as u32);
        let v_w = read_u64_le(valid_bits, sub / 8) & width_mask;
        let ones = v_w.count_ones() as usize;
        let sel_w = match active {
            Some((mask, off)) => mask.word_at(off + sub).0 & width_mask,
            None => width_mask,
        };
        let d_bits = extract_bits_words(dense_words, dense_pos);
        let mut row_match = if ones == w_len {
            d_bits & width_mask
        } else if ones == 0 {
            0
        } else {
            deposit_dense_bits(d_bits, v_w, fast_bmi2)
        };
        if null_allowed {
            row_match |= (!v_w) & width_mask;
        }
        let hit_w = row_match & sel_w;
        out.append_word(hit_w, w_len);
        if let Some(s) = sink.as_deref_mut()
            && hit_w != 0
        {
            let hits = hit_w.count_ones() as usize;
            if ones == w_len {
                compact_by_mask(
                    &dense_slice[dense_pos..dense_pos + w_len],
                    &[hit_w],
                    &mut s.values,
                );
                s.batch.valid(hits);
            } else if (hit_w & v_w) == 0 {
                // Every surviving row in this word is null.
                s.values.resize(s.values.len() + hits, S::Out::default());
                s.batch.null(hits);
            } else {
                s.values.reserve(hits);
                let mut m = hit_w;
                let mut packed_valid = 0u64;
                let mut out_idx = 0usize;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if (v_w >> b) & 1 != 0 {
                        let d_off = (v_w & low_bits(b as u32)).count_ones() as usize;
                        s.values.push(dense_slice[dense_pos + d_off]);
                        packed_valid |= 1u64 << out_idx;
                    } else {
                        s.values.push(S::Out::default());
                    }
                    out_idx += 1;
                }
                s.batch.append_word(packed_valid, hits);
            }
        }
        dense_pos += ones;
        sub += w_len;
    }
    debug_assert_eq!(dense_pos, valid_count);
    Ok(end)
}

/// Evaluates `demand` rows over `data` starting at `pos`, returning
/// `(new_pos, deferred_value_skips)` where `deferred_value_skips` counts any
/// unselected non-page-tail dead tail values left for later deferral.
#[expect(
    clippy::too_many_arguments,
    reason = "internal page-slice fixed PLAIN evaluator sharing caller scratch"
)]
fn eval_fixed_page_demand<S: PlainFixedSpec>(
    data: &[u8],
    mut pos: usize,
    demand: PageDemand<'_>,
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    scratch: &mut BitBufferBuilder,
    pred: Option<PrimPred<'_, S::Out>>,
    null_allowed: bool,
    out: &mut BitBufferBuilder,
    mut sink: Option<&mut FixedSink<S::Out>>,
) -> Result<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    let fast_bmi2 = par1_kernel::cpu::has_fast_bmi2();
    #[cfg(not(target_arch = "x86_64"))]
    let fast_bmi2 = false;

    let mut tmp = [S::Out::default(); CHUNK_ROWS];
    let mut dense_words = [0u64; 4];

    match demand.mask {
        PageMask::All => {
            let k = demand.span;
            if !nullable {
                pos = eval_all_non_null::<S>(data, pos, k, pred, out, sink)?;
                return Ok((pos, 0));
            }
            let leading = levels.skip_max_runs(k)?;
            if leading > 0 {
                pos = eval_all_non_null::<S>(data, pos, leading, pred, out, sink.as_deref_mut())?;
            }
            let mut rem = k - leading;
            while rem > 0 {
                let chunk_rows = rem.min(CHUNK_ROWS);
                scratch.truncate(0);
                let nulls = levels.decode_validity(chunk_rows, scratch)?;
                let valid_count = chunk_rows - nulls;
                if nulls == 0 {
                    pos = eval_all_non_null::<S>(
                        data,
                        pos,
                        chunk_rows,
                        pred,
                        out,
                        sink.as_deref_mut(),
                    )?;
                } else if valid_count == 0 {
                    out.append_n(chunk_rows, null_allowed);
                    if null_allowed && let Some(s) = sink.as_deref_mut() {
                        s.values
                            .resize(s.values.len() + chunk_rows, S::Out::default());
                        s.batch.null(chunk_rows);
                    }
                } else {
                    pos = eval_mixed_null_chunk::<S>(
                        data,
                        pos,
                        chunk_rows,
                        valid_count,
                        scratch.as_slice(),
                        None,
                        pred,
                        null_allowed,
                        fast_bmi2,
                        &mut tmp,
                        &mut dense_words,
                        out,
                        sink.as_deref_mut(),
                    )?;
                }
                rem -= chunk_rows;
            }
            Ok((pos, 0))
        }
        PageMask::Narrowed { active, dead_tail } => {
            let eval_rows = active.len();
            if !nullable {
                pos =
                    eval_selected_non_null::<S>(data, pos, active, 0, eval_rows, pred, out, sink)?;
            } else {
                let mut row = 0usize;
                while row < eval_rows {
                    let chunk_rows = (eval_rows - row).min(CHUNK_ROWS);
                    if !active.any_in(row, chunk_rows) {
                        let skip_dense = levels.count_max(chunk_rows)?;
                        pos = checked_end(pos, skip_dense, S::PHYS_WIDTH, data.len())?;
                        out.append_n(chunk_rows, false);
                        row += chunk_rows;
                        continue;
                    }
                    scratch.truncate(0);
                    let nulls = levels.decode_validity(chunk_rows, scratch)?;
                    let valid_count = chunk_rows - nulls;
                    if nulls == 0 {
                        pos = eval_selected_non_null::<S>(
                            data,
                            pos,
                            active,
                            row,
                            chunk_rows,
                            pred,
                            out,
                            sink.as_deref_mut(),
                        )?;
                    } else if valid_count == 0 {
                        let mut sub = 0usize;
                        while sub < chunk_rows {
                            let (sel_w, raw_w_len) = active.word_at(row + sub);
                            let w_len = raw_w_len.min(chunk_rows - sub);
                            let sel_w = sel_w & low_bits(w_len as u32);
                            if null_allowed {
                                out.append_word(sel_w, w_len);
                                let hits = sel_w.count_ones() as usize;
                                if hits > 0
                                    && let Some(s) = sink.as_deref_mut()
                                {
                                    s.values.resize(s.values.len() + hits, S::Out::default());
                                    s.batch.null(hits);
                                }
                            } else {
                                out.append_n(w_len, false);
                            }
                            sub += w_len;
                        }
                    } else {
                        pos = eval_mixed_null_chunk::<S>(
                            data,
                            pos,
                            chunk_rows,
                            valid_count,
                            scratch.as_slice(),
                            Some((active, row)),
                            pred,
                            null_allowed,
                            fast_bmi2,
                            &mut tmp,
                            &mut dense_words,
                            out,
                            sink.as_deref_mut(),
                        )?;
                    }
                    row += chunk_rows;
                }
            }
            let deferred = if dead_tail > 0 {
                out.append_n(dead_tail, false);
                if demand.is_page_tail {
                    0
                } else if nullable {
                    levels.count_max(dead_tail)?
                } else {
                    dead_tail
                }
            } else {
                0
            };
            Ok((pos, deferred))
        }
        PageMask::Empty | PageMask::Clustered { .. } => unreachable!(),
    }
}

impl FlatLeaf {
    /// Evaluates a primitive predicate directly over `PLAIN` pages of `kind`
    /// without materializing rejected values, optionally compacting surviving
    /// values straight into an [`IrColumn`] under [`PlainEvalMode::Select`].
    pub(super) fn eval_plain_fixed_rows(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPredicate,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        match (kind, pred) {
            (PlainFixedKind::I32, TypedPredicate::Int32(p) | TypedPredicate::Decimal32(p)) => {
                self.eval_plain_fixed_typed::<SpecI32>(sel, ord_pred_to_prim(p), null_allowed, mode)
            }
            (PlainFixedKind::U32, TypedPredicate::UInt32(p)) => {
                self.eval_plain_fixed_typed::<SpecU32>(sel, ord_pred_to_prim(p), null_allowed, mode)
            }
            (PlainFixedKind::I64, TypedPredicate::Int64(p) | TypedPredicate::Decimal64(p)) => {
                self.eval_plain_fixed_typed::<SpecI64>(sel, ord_pred_to_prim(p), null_allowed, mode)
            }
            (PlainFixedKind::U64, TypedPredicate::UInt64(p)) => {
                self.eval_plain_fixed_typed::<SpecU64>(sel, ord_pred_to_prim(p), null_allowed, mode)
            }
            (PlainFixedKind::F32, TypedPredicate::Float32(p)) => self
                .eval_plain_fixed_typed::<SpecF32>(
                    sel,
                    Some(float_pred_to_prim(p)),
                    null_allowed,
                    mode,
                ),
            (PlainFixedKind::F64, TypedPredicate::Float64(p)) => self
                .eval_plain_fixed_typed::<SpecF64>(
                    sel,
                    Some(float_pred_to_prim(p)),
                    null_allowed,
                    mode,
                ),
            (PlainFixedKind::I32ToI16, TypedPredicate::Int16(p)) => self
                .eval_plain_fixed_typed::<SpecI32ToI16>(
                    sel,
                    ord_pred_to_prim(p),
                    null_allowed,
                    mode,
                ),
            (PlainFixedKind::I32ToU16, TypedPredicate::UInt16(p)) => self
                .eval_plain_fixed_typed::<SpecI32ToU16>(
                    sel,
                    ord_pred_to_prim(p),
                    null_allowed,
                    mode,
                ),
            (PlainFixedKind::I32ToI8, TypedPredicate::Int8(p)) => self
                .eval_plain_fixed_typed::<SpecI32ToI8>(
                    sel,
                    ord_pred_to_prim(p),
                    null_allowed,
                    mode,
                ),
            (PlainFixedKind::I32ToU8, TypedPredicate::UInt8(p)) => self
                .eval_plain_fixed_typed::<SpecI32ToU8>(
                    sel,
                    ord_pred_to_prim(p),
                    null_allowed,
                    mode,
                ),
            _ => Ok(None),
        }
    }

    fn eval_loaded_fixed_page<S: PlainFixedSpec>(
        &mut self,
        demand: PageDemand<'_>,
        pred: Option<PrimPred<'_, S::Out>>,
        null_allowed: bool,
        out: &mut BitBufferBuilder,
        sink: Option<&mut FixedSink<S::Out>>,
    ) -> Result<bool> {
        let k = demand.span;
        {
            let Self {
                page,
                values: decoder,
                scratch,
                max_def,
                ..
            } = self;
            let page = page.as_mut().expect("caller guarantees Materialized");
            let data_page = page
                .as_materialized_mut()
                .expect("caller guarantees Materialized");
            let deferred_in = std::mem::take(&mut data_page.deferred_value_skips);
            let decoders = data_page.pinned.get_mut();
            let Some((data, pos)) = decoder.plain_mut(decoders.values.as_mut()) else {
                data_page.deferred_value_skips = deferred_in;
                return Ok(false);
            };
            if deferred_in > 0 {
                *pos = checked_end(*pos, deferred_in, S::PHYS_WIDTH, data.len())?;
            }
            let (new_pos, deferred_out) = eval_fixed_page_demand::<S>(
                data,
                *pos,
                demand,
                *max_def > 0,
                &mut decoders.levels,
                scratch,
                pred,
                null_allowed,
                out,
                sink,
            )?;
            *pos = new_pos;
            data_page.deferred_value_skips += deferred_out;
            page.advance(k);
        }
        self.retire_page_if_empty()?;
        Ok(true)
    }

    fn eval_plain_fixed_typed<S: PlainFixedSpec>(
        &mut self,
        sel: &WindowSelection,
        pred: Option<PrimPred<'_, S::Out>>,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        debug_assert_eq!(self.batch.len(), 0, "no read in progress");
        let n = sel
            .len()
            .min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        if n == 0 {
            return Ok(None);
        }
        let select = mode == PlainEvalMode::Select;
        if sel.is_empty() {
            let skipped = self.skip_rows_deferred(n)?;
            if skipped == 0 {
                return Ok(None);
            }
            let mut out = BitBufferBuilder::new(skipped);
            out.append_n(skipped, false);
            let mask = out.finish_bitmap();
            let array = if select {
                Some(S::wrap_column(Vec::new(), None)?)
            } else {
                None
            };
            return Ok(Some((mask, array)));
        }

        let sel_mask = sel.as_mask_slice().map(|m| m.subslice(0, n));
        let mut out = BitBufferBuilder::new(n);
        let mut sink = select.then(FixedSink::<S::Out>::new);
        let mut done = 0usize;

        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }

            if let Some(page) = self.page.as_ref()
                && let Some(header) = page.unmaterialized_header()
            {
                if !is_plain(header) {
                    break;
                }
                let fp_left = page.rows_left();
                let span = fp_left.min(n - done);
                let demand =
                    PageDemand::for_window(sel_mask, done, span, span == fp_left, false, true);
                if demand.is_empty() {
                    let s = self.skip_rows_deferred(span)?;
                    out.append_n(s, false);
                    done += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                self.materialize_page()?;
                continue;
            }

            if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    break;
                };
                if header.rows == 0 {
                    continue;
                }
                let gap = header
                    .location
                    .is_some_and(|loc| loc.first_row_index != self.cursor_row);
                if gap || !is_plain(&header) {
                    self.stashed = Some(header);
                    break;
                }

                let k = header.rows.min(n - done);
                let demand =
                    PageDemand::for_window(sel_mask, done, k, k == header.rows, false, true);
                if demand.is_empty() {
                    if demand.is_page_tail {
                        out.append_n(header.rows, false);
                        done += header.rows;
                        self.cursor_row += header.rows as u64;
                        self.rows_left -= header.rows as u64;
                        self.pages.record_page_skipped();
                        continue;
                    }
                    self.page = Some(PageDecoder::parsed(header, k, true));
                    out.append_n(k, false);
                    done += k;
                    self.cursor_row += k as u64;
                    self.rows_left -= k as u64;
                    break;
                }

                self.load(&header)?;
                continue;
            }

            let page_rows = self.page.as_ref().expect("materialized above").rows_left();
            let k = (n - done).min(page_rows);
            let demand = PageDemand::for_window(sel_mask, done, k, k == page_rows, false, true);
            if demand.is_empty() {
                if demand.is_page_tail {
                    self.retire_page_now()?;
                    out.append_n(k, false);
                    done += k;
                    self.cursor_row += k as u64;
                    self.rows_left -= k as u64;
                    continue;
                }
                let s = self.skip_rows_deferred(k)?;
                out.append_n(s, false);
                done += s;
                if s < k {
                    break;
                }
                continue;
            }

            if !self.eval_loaded_fixed_page::<S>(
                demand,
                pred,
                null_allowed,
                &mut out,
                sink.as_mut(),
            )? {
                break;
            }
            done += k;
            self.cursor_row += k as u64;
            self.rows_left -= k as u64;
        }

        if done == 0 {
            return Ok(None);
        }
        let mask = out.finish_bitmap();
        debug_assert_eq!(mask.len(), done);
        let array = match sink {
            Some(mut s) => {
                let (len, nulls) = s.batch.take_ir();
                debug_assert_eq!(len, mask.count_set());
                debug_assert_eq!(s.values.len(), len);
                Some(S::wrap_column(s.values, nulls)?)
            }
            None => None,
        };
        Ok(Some((mask, array)))
    }
}

#[cfg(test)]
mod tests {
    use arrow_buffer::BooleanBuffer;
    use bytes::Bytes;
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, write_data_page_v1_header, write_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec, Encoding};
    use par1_ir::column::ColumnData;

    use super::*;
    use crate::column::fixed::{Fixed, NarrowI32, Native};
    use crate::column::page::Pages;
    use crate::filter::compile::{FloatPred, OrdPred};

    fn v1_header(uncompressed_len: usize, compressed_len: usize, rows: usize) -> Vec<u8> {
        let mut h = Vec::new();
        write_data_page_v1_header(
            &mut h,
            &DataPageV1Header {
                uncompressed_size: uncompressed_len,
                compressed_size: compressed_len,
                crc: None,
                num_values: rows as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        h
    }

    fn encode_1bit_rle_bitpacked(valid: &[bool]) -> Vec<u8> {
        let groups = valid.len().div_ceil(8);
        let mut out = Vec::new();
        let mut hdr = ((groups as u64) << 1) | 1;
        loop {
            let mut b = (hdr & 0x7F) as u8;
            hdr >>= 7;
            if hdr != 0 {
                b |= 0x80;
            }
            out.push(b);
            if hdr == 0 {
                break;
            }
        }
        let mut packed = vec![0u8; groups];
        for (i, &v) in valid.iter().enumerate() {
            if v {
                packed[i / 8] |= 1 << (i % 8);
            }
        }
        out.extend_from_slice(&packed);
        out
    }

    fn compress_bytes(codec: Compression, src: &[u8]) -> Vec<u8> {
        let mut comp = Compressor::try_new(codec).unwrap().unwrap();
        let mut dst = Vec::new();
        comp.compress(src, &mut dst).unwrap();
        dst
    }

    fn build_v1_page(
        raw_values: &[u8],
        valid: Option<&[bool]>,
        rows: usize,
        codec: Option<Compression>,
    ) -> Bytes {
        let mut body = Vec::new();
        if let Some(v) = valid {
            let rle = encode_1bit_rle_bitpacked(v);
            body.extend_from_slice(&(rle.len() as u32).to_le_bytes());
            body.extend_from_slice(&rle);
        }
        body.extend_from_slice(raw_values);
        let payload = match codec {
            Some(c) => compress_bytes(c, &body),
            None => body.clone(),
        };
        let mut out = v1_header(body.len(), payload.len(), rows);
        out.extend_from_slice(&payload);
        Bytes::from(out)
    }

    fn build_v2_page(
        raw_values: &[u8],
        valid: Option<&[bool]>,
        rows: usize,
        codec: Option<Compression>,
    ) -> Bytes {
        let (def_bytes, num_nulls) = match valid {
            Some(v) => (
                encode_1bit_rle_bitpacked(v),
                v.iter().filter(|&&b| !b).count(),
            ),
            None => (Vec::new(), 0),
        };
        let compressed_vals = match codec {
            Some(c) => compress_bytes(c, raw_values),
            None => raw_values.to_vec(),
        };
        let mut h = Vec::new();
        write_data_page_v2_header(
            &mut h,
            &DataPageV2Header {
                uncompressed_size: def_bytes.len() + raw_values.len(),
                compressed_size: def_bytes.len() + compressed_vals.len(),
                crc: None,
                num_values: rows as u32,
                num_nulls: num_nulls as u32,
                num_rows: rows as u32,
                encoding: Encoding::PLAIN,
                def_levels_byte_len: def_bytes.len() as u32,
                rep_levels_byte_len: 0,
                is_compressed: codec.is_some(),
                statistics: None,
            },
        )
        .unwrap();
        h.extend_from_slice(&def_bytes);
        h.extend_from_slice(&compressed_vals);
        Bytes::from(h)
    }

    #[test]
    fn plain_fixed_eval_consume_and_select_nullable_v1_v2_and_narrowed_masks() {
        let rows = 333usize;
        let valid: Vec<bool> = (0..rows)
            .map(|i| i % 5 != 0 && !(128..192).contains(&i))
            .collect();
        let vals_i32: Vec<i32> = (0..rows)
            .map(|i| match i % 7 {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => 65_536 + 42, // wraps to 42 as i16
                3 => -32_769,     // wraps to 32_767 as i16
                _ => (i as i32) * 3 - 200,
            })
            .collect();
        let mut raw_all = Vec::new();
        let mut raw_valid = Vec::new();
        for (i, &v) in vals_i32.iter().enumerate() {
            raw_all.extend_from_slice(&v.to_le_bytes());
            if valid[i] {
                raw_valid.extend_from_slice(&v.to_le_bytes());
            }
        }

        let sel_sparse = WindowSelection::from_boolean_buffer(
            &(0..rows).map(|i| i % 29 == 3).collect::<BooleanBuffer>(),
        );
        let sel_dense = WindowSelection::from_boolean_buffer(
            &(0..rows)
                .map(|i| (20..290).contains(&i) && i % 3 != 0)
                .collect::<BooleanBuffer>(),
        );
        let sels = [WindowSelection::All(rows), sel_sparse, sel_dense];

        let pred_i16 = TypedPredicate::Int16(OrdPred::In(vec![-200, 42, 32_767, 100]));
        let matches_i16 = |v: i16| matches!(v, -200 | 42 | 32_767 | 100);

        for v2 in [false, true] {
            for nullable in [false, true] {
                let raw = if nullable { &raw_valid } else { &raw_all };
                let v_opt = nullable.then_some(valid.as_slice());
                let chunk = if v2 {
                    build_v2_page(raw, v_opt, rows, Some(Compression::SNAPPY))
                } else {
                    build_v1_page(raw, v_opt, rows, Some(Compression::SNAPPY))
                };
                for null_allowed in [false, true] {
                    for sel in &sels {
                        for mode in [PlainEvalMode::Consume, PlainEvalMode::Select] {
                            let pages = Pages::new(
                                chunk.clone(),
                                0,
                                rows as u64,
                                Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
                                4 << 20,
                                false,
                            );
                            let mut leaf = FlatLeaf::new(
                                pages,
                                rows as u64,
                                u8::from(nullable),
                                Fixed::new(NarrowI32::<i16>::new(), ColumnData::Int16),
                            );
                            let (mask, col) = leaf
                                .eval_plain_fixed_rows(
                                    sel,
                                    PlainFixedKind::I32ToI16,
                                    &pred_i16,
                                    null_allowed,
                                    mode,
                                )
                                .unwrap()
                                .unwrap();
                            assert_eq!(mask.len(), rows);
                            let mut exp_bits = Vec::with_capacity(rows);
                            let mut exp_vals: Vec<Option<i16>> = Vec::new();
                            for i in 0..rows {
                                let is_sel = match sel {
                                    WindowSelection::All(_) => true,
                                    WindowSelection::None(_) => false,
                                    WindowSelection::Mask { words, .. } => {
                                        (words[i / 64] >> (i % 64)) & 1 != 0
                                    }
                                };
                                let ok = is_sel
                                    && if nullable && !valid[i] {
                                        null_allowed
                                    } else {
                                        matches_i16(vals_i32[i] as i16)
                                    };
                                exp_bits.push(ok);
                                if ok {
                                    exp_vals.push(
                                        (!nullable || valid[i]).then_some(vals_i32[i] as i16),
                                    );
                                }
                            }
                            let got_bits: Vec<bool> =
                                (0..rows).map(|i| mask.mask().is_valid(i)).collect();
                            assert_eq!(
                                got_bits, exp_bits,
                                "v2={v2} nullable={nullable} null_allowed={null_allowed} mode={mode:?}"
                            );
                            if mode == PlainEvalMode::Select {
                                let col = col.unwrap();
                                assert_eq!(col.len(), exp_vals.len());
                                let ColumnData::Int16(vals) = col.data() else {
                                    panic!("expected Int16");
                                };
                                let slice = vals.as_slice().unwrap();
                                for (idx, &exp) in exp_vals.iter().enumerate() {
                                    let is_valid =
                                        col.nulls().is_none_or(|n| n.mask().is_valid(idx));
                                    assert_eq!(is_valid, exp.is_some());
                                    if let Some(ev) = exp {
                                        assert_eq!(slice[idx], ev);
                                    }
                                }
                            } else {
                                assert!(col.is_none());
                            }
                        }
                    }
                }
            }
        }

        // Verify f64 IEEE 754 NaN and -0.0 == +0.0 semantics through plain_fixed_eval.
        let f64_vals: Vec<f64> = (0..150)
            .map(|i| match i % 6 {
                0 => -0.0,
                1 => 0.0,
                2 => f64::NAN,
                3 => f64::from_bits(0x7FF8_0000_0000_4321),
                4 => 1.5,
                _ => -2.5,
            })
            .collect();
        let mut raw_f64 = Vec::new();
        for &v in &f64_vals {
            raw_f64.extend_from_slice(&v.to_le_bytes());
        }
        let chunk = build_v1_page(&raw_f64, None, f64_vals.len(), None);
        let pred_f64 = TypedPredicate::Float64(FloatPred::Eq(0.0));
        let pages = Pages::new(chunk, 0, f64_vals.len() as u64, None, 4 << 20, false);
        let mut leaf = FlatLeaf::new(
            pages,
            f64_vals.len() as u64,
            0,
            Fixed::new(Native::<f64>::new(), ColumnData::Float64),
        );
        let (mask, col) = leaf
            .eval_plain_fixed_rows(
                &WindowSelection::All(f64_vals.len()),
                PlainFixedKind::F64,
                &pred_f64,
                false,
                PlainEvalMode::Select,
            )
            .unwrap()
            .unwrap();
        let col = col.unwrap();
        let ColumnData::Float64(vals) = col.data() else {
            panic!("expected Float64");
        };
        let exp: Vec<u64> = f64_vals
            .iter()
            .copied()
            .filter(|&v| v == 0.0)
            .map(f64::to_bits)
            .collect();
        assert_eq!(mask.count_set(), exp.len());
        let got: Vec<u64> = vals
            .as_slice()
            .unwrap()
            .iter()
            .copied()
            .map(f64::to_bits)
            .collect();
        assert_eq!(got, exp);
    }

    #[test]
    fn plain_fixed_eval_narrowed_dead_tail_and_unselected_corrupt_page_skip() {
        let rows = 32_768usize;
        let mut raw = Vec::with_capacity(rows * 4);
        let mut x = 0x1234_5678u32;
        for i in 0..rows {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = if i < 64 { (i as i32) * 10 } else { x as i32 };
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let valid_comp = compress_bytes(Compression::SNAPPY, &raw);
        let mut corrupt_comp = valid_comp.clone();
        let comp_len = corrupt_comp.len();
        corrupt_comp[comp_len - 16..].fill(0xFF);

        // Page 0: valid compressed page; Page 1: corrupt compressed page that
        // has zero selected rows and must be skipped without decompressing.
        let mut chunk = v1_header(raw.len(), valid_comp.len(), rows);
        chunk.extend_from_slice(&valid_comp);
        chunk.extend_from_slice(&v1_header(raw.len(), corrupt_comp.len(), rows));
        chunk.extend_from_slice(&corrupt_comp);
        let chunk = Bytes::from(chunk);

        let total_rows = rows * 2;
        let sel = WindowSelection::from_boolean_buffer(
            &(0..total_rows)
                .map(|i| i < 64 && i % 2 == 0)
                .collect::<BooleanBuffer>(),
        );
        let pred = TypedPredicate::Int32(OrdPred::Range {
            lower: Some(100),
            upper: Some(400),
        });

        for mode in [PlainEvalMode::Consume, PlainEvalMode::Select] {
            let pages = Pages::new(
                chunk.clone(),
                0,
                total_rows as u64,
                Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(
                pages,
                total_rows as u64,
                0,
                Fixed::new(Native::<i32>::new(), ColumnData::Int32),
            );
            let (mask, col) = leaf
                .eval_plain_fixed_rows(&sel, PlainFixedKind::I32, &pred, false, mode)
                .unwrap()
                .unwrap();
            assert_eq!(mask.len(), total_rows);
            assert_eq!(mask.count_set(), 16);
            let metrics = leaf.pages.take_metrics();
            assert_eq!(metrics.pages_decompressed, 1);
            assert_eq!(metrics.pages_skipped, 1);
            if mode == PlainEvalMode::Select {
                let col = col.unwrap();
                let ColumnData::Int32(vals) = col.data() else {
                    panic!("expected Int32");
                };
                let exp: Vec<i32> = (10..=40).step_by(2).map(|i| i * 10).collect();
                assert_eq!(vals.as_slice().unwrap(), exp.as_slice());
            }
        }
    }
}
