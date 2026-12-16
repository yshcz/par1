//! Page-wide raw-buffer primitive predicate offload on `PLAIN` pages.
//!
//! Matches fixed-width primitive predicates (`i32`, `u32`, `i64`, `u64`,
//! `f32`, `f64`, and narrowed `INT32 -> i16/u16/i8/u8`) directly over
//! materialized `PLAIN` page bytes without building full-window value vectors
//! for rejected rows:
//! - In [`FilterMode::Consume`], matches L2-hot tiles straight into bitmask
//!   words via [`MatchPrimitive`] with zero heap value allocation.
//! - In [`FilterMode::Select`], fuses SIMD matching with [`compact_by_mask`]
//!   compress-store in one L1-hot pass straight into the output [`IrColumn`].
//! - Narrowed [`WindowSelection::Mask`] windows skip zero-selected pages
//!   without decompression, skip `w == 0` 64-row words without touching page
//!   bytes, scalar-probe sparse (`pop <= 8`) words, truncate dead page tails
//!   via [`ActiveDemand`], and defer trailing skips.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::PhysicalType;
use par1_ir::Validity;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{IrBuf, IrColumn, Scalar};
use par1_ir::schema::{IrType, TimeUnit};
use par1_kernel::bitops::{BitOps, BitOpsRunner, dispatch_bitops};
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::filter::{
    CompactPrimitive, MatchPrimitive, PrimPred, compact_by_mask, match_float_scalar,
    match_int_scalar,
};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::decode::{
    narrow_i32_bytes_to_i8, narrow_i32_bytes_to_i16, narrow_i32_bytes_to_u8,
    narrow_i32_bytes_to_u16,
};

use super::page::{ActiveDemand, ActiveMask, DataPage, LevelScratch, PageStage};
use super::{FilterMode, FilterStep, FlatLeaf};
use crate::filter::compile::TypedPred;
use crate::filter::run::{float_pred_to_prim, ord_pred_to_prim};
use crate::selection::{MaskSlice, WindowSelection};
use crate::value::{Batch, DynValueDecoder};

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
    pub(crate) fn from_column(physical: PhysicalType, target: &IrType) -> Option<Self> {
        use IrType as D;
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
    type Out: MatchPrimitive + CompactPrimitive + Scalar + Default;
    const PHYS_WIDTH: usize;
    const NATIVE_LE: bool;

    fn read_one(bytes: &[u8]) -> Self::Out;
    fn decode_chunk(raw: &[u8], out: &mut [Self::Out]);
    fn match_scalar(v: Self::Out, pred: PrimPred<'_, Self::Out>) -> bool;
    fn wrap_column(values: Vec<Self::Out>, nulls: Option<Validity>) -> Result<IrColumn>;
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

            fn wrap_column(values: Vec<$t>, nulls: Option<Validity>) -> Result<IrColumn> {
                let len = values.len();
                Ok(IrColumn::from_typed(
                    &IrType::$col_variant,
                    IrBuf::from_vec(values),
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

            fn wrap_column(values: Vec<$t>, nulls: Option<Validity>) -> Result<IrColumn> {
                let len = values.len();
                Ok(IrColumn::from_typed(
                    &IrType::$col_variant,
                    IrBuf::from_vec(values),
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

#[cold]
#[inline(never)]
fn eof_fixed(pos: usize, count: usize, width: usize, total: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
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

/// Output accumulator for [`FilterMode::Select`].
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

/// Object-safe per-chunk primitive evaluator so the page, extent, and
/// validity-deposit drivers compile once instead of once per [`PlainFixedSpec`].
trait FixedFilter {
    fn phys_width(&self) -> usize;
    fn is_selecting(&self) -> bool;

    /// Evaluates `count` (`<= CHUNK_ROWS`) contiguous non-null values from `raw`
    /// (`raw.len() == count * phys_width()`) into `words`. Returns `true` when
    /// `raw` can be compacted zero-copy without reading the internal buffer.
    fn filter_dense_chunk(&mut self, raw: &[u8], count: usize, words: &mut [u64; 4]) -> bool;

    /// Compacts `hits > 0` values matched by `words` from either `raw`
    /// (`used_zero_copy == true`) or the internal chunk buffer.
    fn emit_dense_chunk(
        &mut self,
        raw: &[u8],
        count: usize,
        used_zero_copy: bool,
        words: &[u64],
        hits: usize,
    );

    /// Scalar-probes a sparse (`pop <= 8`) 64-row mask word `sel_w`, returning
    /// `(hit_w, hits)` and pushing surviving values when selecting.
    fn probe_sparse_word(&mut self, raw: &[u8], sel_w: u64) -> (u64, usize);

    /// Emits `hits > 0` surviving rows for one 64-row word of a mixed-null chunk.
    #[expect(
        clippy::too_many_arguments,
        reason = "mixed-null word compaction parameters from evaluated chunk"
    )]
    fn emit_mixed_word(
        &mut self,
        raw: &[u8],
        valid_count: usize,
        used_zero_copy: bool,
        dense_pos: usize,
        w_len: usize,
        ones: usize,
        v_w: u64,
        hit_w: u64,
    );

    fn push_nulls(&mut self, count: usize);
    fn finish_selected(&mut self, expected_len: usize) -> Result<IrColumn>;
    fn finish_empty(&mut self) -> Result<IrColumn>;
}

struct TypedFixedFilter<'p, S: PlainFixedSpec> {
    pred: Option<PrimPred<'p, S::Out>>,
    sink: Option<FixedSink<S::Out>>,
    tmp: [S::Out; CHUNK_ROWS],
}

impl<'p, S: PlainFixedSpec> TypedFixedFilter<'p, S> {
    fn new(pred: Option<PrimPred<'p, S::Out>>, select: bool) -> Self {
        Self {
            pred,
            sink: select.then(FixedSink::<S::Out>::new),
            tmp: [S::Out::default(); CHUNK_ROWS],
        }
    }
}

impl<S: PlainFixedSpec> FixedFilter for TypedFixedFilter<'_, S> {
    fn phys_width(&self) -> usize {
        S::PHYS_WIDTH
    }

    fn is_selecting(&self) -> bool {
        self.sink.is_some()
    }

    fn filter_dense_chunk(&mut self, raw: &[u8], count: usize, words: &mut [u64; 4]) -> bool {
        let n_words = count.div_ceil(64);
        let zero_copy_aligned = S::NATIVE_LE
            && cfg!(target_endian = "little")
            && (raw.as_ptr() as usize).is_multiple_of(align_of::<S::Out>());

        if let Some(p) = self.pred {
            if zero_copy_aligned {
                // SAFETY: `S::NATIVE_LE` guarantees `size_of::<S::Out>() == S::PHYS_WIDTH`,
                // `raw` is aligned to `align_of::<S::Out>()` and has `count * S::PHYS_WIDTH`
                // bytes, and `S::Out` is a primitive with no invalid bit patterns.
                let slice =
                    unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<S::Out>(), count) };
                if n_words == 1 {
                    words[0] = S::Out::match_word(slice, p);
                } else {
                    S::Out::match_words_into(slice, p, &mut words[..n_words]);
                }
                return true;
            }
            S::decode_chunk(raw, &mut self.tmp[..count]);
            if n_words == 1 {
                words[0] = S::Out::match_word(&self.tmp[..count], p);
            } else {
                S::Out::match_words_into(&self.tmp[..count], p, &mut words[..n_words]);
            }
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
            if !zero_copy_aligned && self.sink.is_some() {
                S::decode_chunk(raw, &mut self.tmp[..count]);
            }
            zero_copy_aligned
        }
    }

    fn emit_dense_chunk(
        &mut self,
        raw: &[u8],
        count: usize,
        used_zero_copy: bool,
        words: &[u64],
        hits: usize,
    ) {
        let Some(s) = self.sink.as_mut() else {
            return;
        };
        let slice = if used_zero_copy {
            // SAFETY: `filter_dense_chunk` verified native LE alignment and length.
            unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<S::Out>(), count) }
        } else {
            &self.tmp[..count]
        };
        compact_by_mask(slice, words, &mut s.values);
        s.batch.valid(hits);
    }

    fn probe_sparse_word(&mut self, raw: &[u8], sel_w: u64) -> (u64, usize) {
        let mut m = sel_w;
        let mut hit_w = 0u64;
        let mut hits = 0usize;
        let pred = self.pred;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let off = b * S::PHYS_WIDTH;
            let v = S::read_one(&raw[off..off + S::PHYS_WIDTH]);
            let ok = match pred {
                Some(p) => S::match_scalar(v, p),
                None => true,
            };
            if ok {
                hit_w |= 1u64 << b;
                hits += 1;
                if let Some(s) = self.sink.as_mut() {
                    s.values.push(v);
                }
            }
        }
        if let Some(s) = self.sink.as_mut()
            && hits > 0
        {
            s.batch.valid(hits);
        }
        (hit_w, hits)
    }

    fn emit_mixed_word(
        &mut self,
        raw: &[u8],
        valid_count: usize,
        used_zero_copy: bool,
        dense_pos: usize,
        w_len: usize,
        ones: usize,
        v_w: u64,
        hit_w: u64,
    ) {
        let Some(s) = self.sink.as_mut() else {
            return;
        };
        let dense_slice: &[S::Out] = if used_zero_copy {
            // SAFETY: `filter_dense_chunk` verified native LE alignment and length.
            unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<S::Out>(), valid_count) }
        } else {
            &self.tmp[..valid_count]
        };
        let hits = hit_w.count_ones() as usize;
        if ones == w_len {
            compact_by_mask(
                &dense_slice[dense_pos..dense_pos + w_len],
                &[hit_w],
                &mut s.values,
            );
            s.batch.valid(hits);
        } else if (hit_w & v_w) == 0 {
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

    fn push_nulls(&mut self, count: usize) {
        if let Some(s) = self.sink.as_mut() {
            s.values.resize(s.values.len() + count, S::Out::default());
            s.batch.null(count);
        }
    }

    fn finish_selected(&mut self, expected_len: usize) -> Result<IrColumn> {
        let s = self.sink.as_mut().expect("select mode has sink");
        let (len, nulls) = s.batch.take_ir();
        debug_assert_eq!(len, expected_len);
        let values = std::mem::take(&mut s.values);
        debug_assert_eq!(values.len(), len);
        S::wrap_column(values, nulls)
    }

    fn finish_empty(&mut self) -> Result<IrColumn> {
        S::wrap_column(Vec::new(), None)
    }
}

/// Borrowed page-slice cursor shared across the fixed-width `PLAIN` predicate
/// evaluation loops.
struct FixedPageFilter<'a, 'f> {
    filter: &'a mut (dyn FixedFilter + 'f),
    data: &'a [u8],
    pos: &'a mut usize,
    levels: &'a mut LevelDecoder<'static>,
    scratch: &'a mut LevelScratch,
    out: &'a mut BitBufferBuilder,
}

impl FixedPageFilter<'_, '_> {
    /// Evaluates `n` contiguous non-null rows starting at `*self.pos` with no
    /// prior selection mask ([`ActiveMask::Full`]).
    #[inline(never)]
    fn filter_all_non_null(&mut self, n: usize) -> Result<()> {
        let width = self.filter.phys_width();
        let total = self.data.len();
        let mut pos = *self.pos;
        let mut words = [0u64; 4];
        let mut done = 0usize;
        while done < n {
            let count = (n - done).min(CHUNK_ROWS);
            let end = checked_end(pos, count, width, total)?;
            let raw = &self.data[pos..end];
            let used_zero_copy = self.filter.filter_dense_chunk(raw, count, &mut words);
            let n_words = count.div_ceil(64);
            let mut hits = 0usize;
            let mut rem = count;
            for &w in &words[..n_words] {
                let take = rem.min(64);
                let masked = w & low_bits(take as u32);
                self.out.append_word(masked, take);
                hits += masked.count_ones() as usize;
                rem -= take;
            }
            if hits > 0 && self.filter.is_selecting() {
                self.filter
                    .emit_dense_chunk(raw, count, used_zero_copy, &words[..n_words], hits);
            }
            pos = end;
            done += count;
        }
        *self.pos = pos;
        Ok(())
    }

    /// Evaluates `len` contiguous non-null rows under an active [`MaskSlice`]
    /// starting at `sel_off`, skipping `sel_w == 0` words and scalar-probing
    /// sparse (`pop <= 8`) words.
    #[inline(never)]
    fn filter_selected_non_null(
        &mut self,
        active: MaskSlice<'_>,
        sel_off: usize,
        len: usize,
    ) -> Result<()> {
        let width = self.filter.phys_width();
        let mut pos = *self.pos;
        let _ = checked_end(pos, len, width, self.data.len())?;
        let mut words = [0u64; 4];
        let mut row = 0usize;
        while row < len {
            let (sel_w, raw_w_len) = active.word_at(sel_off + row);
            let w_len = raw_w_len.min(len - row);
            let sel_w = sel_w & low_bits(w_len as u32);
            let next_pos = pos + w_len * width;
            if sel_w == 0 {
                self.out.append_n(w_len, false);
                pos = next_pos;
                row += w_len;
                continue;
            }
            let raw = &self.data[pos..next_pos];
            if sel_w.count_ones() <= 8 {
                let (hit_w, _) = self.filter.probe_sparse_word(raw, sel_w);
                self.out.append_word(hit_w, w_len);
                pos = next_pos;
                row += w_len;
                continue;
            }
            let used_zero_copy = self.filter.filter_dense_chunk(raw, w_len, &mut words);
            let hit_w = words[0] & sel_w;
            self.out.append_word(hit_w, w_len);
            let hits = hit_w.count_ones() as usize;
            if hits > 0 && self.filter.is_selecting() {
                self.filter
                    .emit_dense_chunk(raw, w_len, used_zero_copy, &[hit_w], hits);
            }
            pos = next_pos;
            row += w_len;
        }
        *self.pos = pos;
        Ok(())
    }

    /// Evaluates one nullable chunk of `chunk_rows` (`<= CHUNK_ROWS`) using the
    /// validity bits pre-decoded into `self.scratch` (`0 < nulls < chunk_rows`).
    #[inline(always)]
    fn filter_mixed_null_chunk<B: BitOps>(
        &mut self,
        chunk_rows: usize,
        valid_count: usize,
        active: Option<(MaskSlice<'_>, usize)>,
        null_allowed: bool,
        ops: B,
        dense_words: &mut [u64; 4],
    ) -> Result<()> {
        let valid_bits = self.scratch.bits_mut().as_slice();
        let end = checked_end(
            *self.pos,
            valid_count,
            self.filter.phys_width(),
            self.data.len(),
        )?;
        let raw = &self.data[*self.pos..end];
        let used_zero_copy = self
            .filter
            .filter_dense_chunk(raw, valid_count, dense_words);
        let selecting = self.filter.is_selecting();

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
                ops.pdep_u64(d_bits, v_w)
            };
            if null_allowed {
                row_match |= (!v_w) & width_mask;
            }
            let hit_w = row_match & sel_w;
            self.out.append_word(hit_w, w_len);
            if selecting && hit_w != 0 {
                self.filter.emit_mixed_word(
                    raw,
                    valid_count,
                    used_zero_copy,
                    dense_pos,
                    w_len,
                    ones,
                    v_w,
                    hit_w,
                );
            }
            dense_pos += ones;
            sub += w_len;
        }
        debug_assert_eq!(dense_pos, valid_count);
        *self.pos = end;
        Ok(())
    }

    /// Evaluates a nullable `demand` under a single dispatched [`BitOps`] token
    /// so `pdep` inlines directly into the mixed-null chunk loop.
    #[inline(always)]
    fn filter_nullable_demand<B: BitOps>(
        &mut self,
        demand: ActiveDemand<'_>,
        width: usize,
        null_allowed: bool,
        ops: B,
    ) -> Result<()> {
        let mut dense_words = [0u64; 4];
        match demand.mask {
            ActiveMask::Full => {
                let k = demand.len;
                let leading = self.levels.skip_max_runs(k)?;
                if leading > 0 {
                    self.filter_all_non_null(leading)?;
                }
                let mut rem = k - leading;
                while rem > 0 {
                    let chunk_rows = rem.min(CHUNK_ROWS);
                    let scratch = self.scratch.bits_mut();
                    scratch.truncate(0);
                    let nulls = self.levels.decode_validity(chunk_rows, scratch)?;
                    let valid_count = chunk_rows - nulls;
                    if nulls == 0 {
                        self.filter_all_non_null(chunk_rows)?;
                    } else if valid_count == 0 {
                        self.out.append_n(chunk_rows, null_allowed);
                        if null_allowed {
                            self.filter.push_nulls(chunk_rows);
                        }
                    } else {
                        self.filter_mixed_null_chunk(
                            chunk_rows,
                            valid_count,
                            None,
                            null_allowed,
                            ops,
                            &mut dense_words,
                        )?;
                    }
                    rem -= chunk_rows;
                }
            }
            ActiveMask::Masked { active, dead_tail } => {
                let active_rows = active.len();
                let mut row = 0usize;
                while row < active_rows {
                    let chunk_rows = (active_rows - row).min(CHUNK_ROWS);
                    if !active.any_in(row, chunk_rows) {
                        let skip_dense = self.levels.count_max(chunk_rows)?;
                        *self.pos = checked_end(*self.pos, skip_dense, width, self.data.len())?;
                        self.out.append_n(chunk_rows, false);
                        row += chunk_rows;
                        continue;
                    }
                    let scratch = self.scratch.bits_mut();
                    scratch.truncate(0);
                    let nulls = self.levels.decode_validity(chunk_rows, scratch)?;
                    let valid_count = chunk_rows - nulls;
                    if nulls == 0 {
                        self.filter_selected_non_null(active, row, chunk_rows)?;
                    } else if valid_count == 0 {
                        let mut sub = 0usize;
                        while sub < chunk_rows {
                            let (sel_w, raw_w_len) = active.word_at(row + sub);
                            let w_len = raw_w_len.min(chunk_rows - sub);
                            let sel_w = sel_w & low_bits(w_len as u32);
                            if null_allowed {
                                self.out.append_word(sel_w, w_len);
                                let hits = sel_w.count_ones() as usize;
                                if hits > 0 {
                                    self.filter.push_nulls(hits);
                                }
                            } else {
                                self.out.append_n(w_len, false);
                            }
                            sub += w_len;
                        }
                    } else {
                        self.filter_mixed_null_chunk(
                            chunk_rows,
                            valid_count,
                            Some((active, row)),
                            null_allowed,
                            ops,
                            &mut dense_words,
                        )?;
                    }
                    row += chunk_rows;
                }
                if dead_tail > 0 {
                    debug_assert!(demand.is_page_tail);
                    self.out.append_n(dead_tail, false);
                }
            }
        }
        Ok(())
    }

    /// Evaluates `demand` rows over `self.data` starting at `*self.pos`,
    /// advancing `*self.pos` past consumed non-null values.
    #[inline(never)]
    fn filter_demand(&mut self, demand: ActiveDemand<'_>, null_allowed: bool) -> Result<()> {
        let width = self.filter.phys_width();
        if !self.scratch.is_nullable() {
            match demand.mask {
                ActiveMask::Full => return self.filter_all_non_null(demand.len),
                ActiveMask::Masked { active, dead_tail } => {
                    self.filter_selected_non_null(active, 0, active.len())?;
                    if dead_tail > 0 {
                        debug_assert!(demand.is_page_tail);
                        self.out.append_n(dead_tail, false);
                    }
                    return Ok(());
                }
            }
        }

        struct NullableDemand<'a, 'b, 'f, 'm> {
            page: &'a mut FixedPageFilter<'b, 'f>,
            demand: ActiveDemand<'m>,
            width: usize,
            null_allowed: bool,
        }

        impl BitOpsRunner for NullableDemand<'_, '_, '_, '_> {
            type Output = Result<()>;

            #[inline(always)]
            fn run<B: BitOps>(self, ops: B) -> Self::Output {
                self.page
                    .filter_nullable_demand(self.demand, self.width, self.null_allowed, ops)
            }
        }

        dispatch_bitops(NullableDemand {
            page: self,
            demand,
            width,
            null_allowed,
        })
    }
}

#[inline(never)]
fn filter_loaded_fixed_page(
    data_page: &mut DataPage,
    values: &mut dyn DynValueDecoder,
    levels: &mut LevelScratch,
    demand: ActiveDemand<'_>,
    null_allowed: bool,
    filter: &mut dyn FixedFilter,
    out: &mut BitBufferBuilder,
) -> Result<bool> {
    data_page.flush_skips(values)?;
    let decoders = data_page.pinned.get_mut();
    let Some((data, pos)) = values.plain_mut(decoders.values.as_mut()) else {
        return Ok(false);
    };
    FixedPageFilter {
        filter,
        data,
        pos,
        levels: &mut decoders.levels,
        scratch: levels,
        out,
    }
    .filter_demand(demand, null_allowed)?;
    Ok(true)
}

impl FlatLeaf {
    /// Matches a primitive predicate directly over `PLAIN` pages of `kind`
    /// without materializing rejected values, optionally compacting passing
    /// values straight into an [`IrColumn`] under [`FilterMode::Select`].
    pub(super) fn filter_fixed_rows(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPred,
        null_allowed: bool,
        mode: FilterMode,
    ) -> Result<FilterStep> {
        let select = mode == FilterMode::Select;
        macro_rules! dispatch {
            ($spec:ty, $prim:expr) => {{
                let mut ev = TypedFixedFilter::<$spec>::new($prim, select);
                self.filter_fixed_erased(sel, null_allowed, &mut ev)
            }};
        }
        match (kind, pred) {
            (PlainFixedKind::I32, TypedPred::Int32(p)) => dispatch!(SpecI32, ord_pred_to_prim(p)),
            (PlainFixedKind::U32, TypedPred::UInt32(p)) => dispatch!(SpecU32, ord_pred_to_prim(p)),
            (PlainFixedKind::I64, TypedPred::Int64(p)) => dispatch!(SpecI64, ord_pred_to_prim(p)),
            (PlainFixedKind::U64, TypedPred::UInt64(p)) => dispatch!(SpecU64, ord_pred_to_prim(p)),
            (PlainFixedKind::F32, TypedPred::Float32(p)) => {
                dispatch!(SpecF32, Some(float_pred_to_prim(p)))
            }
            (PlainFixedKind::F64, TypedPred::Float64(p)) => {
                dispatch!(SpecF64, Some(float_pred_to_prim(p)))
            }
            (PlainFixedKind::I32ToI16, TypedPred::Int16(p)) => {
                dispatch!(SpecI32ToI16, ord_pred_to_prim(p))
            }
            (PlainFixedKind::I32ToU16, TypedPred::UInt16(p)) => {
                dispatch!(SpecI32ToU16, ord_pred_to_prim(p))
            }
            (PlainFixedKind::I32ToI8, TypedPred::Int8(p)) => {
                dispatch!(SpecI32ToI8, ord_pred_to_prim(p))
            }
            (PlainFixedKind::I32ToU8, TypedPred::UInt8(p)) => {
                dispatch!(SpecI32ToU8, ord_pred_to_prim(p))
            }
            _ => Ok(FilterStep::Fallback),
        }
    }

    #[inline(never)]
    fn filter_fixed_erased(
        &mut self,
        sel: &WindowSelection,
        null_allowed: bool,
        filter: &mut dyn FixedFilter,
    ) -> Result<FilterStep> {
        let select = filter.is_selecting();
        let Some((mask, empty_sel)) = self.filter_plain_rows(sel, |leaf, demand, out| {
            leaf.materialize_page()?;
            let page = leaf.page.as_mut().expect("caller guarantees Materialized");
            let PageStage::Materialized(data_page) = &mut page.stage else {
                unreachable!("caller guarantees Materialized");
            };
            filter_loaded_fixed_page(
                data_page,
                leaf.values.as_mut(),
                &mut leaf.levels,
                demand,
                null_allowed,
                filter,
                out,
            )
        })?
        else {
            return Ok(FilterStep::Fallback);
        };
        if !select {
            return Ok(FilterStep::Consumed(mask));
        }
        let values = if empty_sel {
            filter.finish_empty()?
        } else {
            filter.finish_selected(mask.count_set())?
        };
        Ok(FilterStep::Selected {
            mask,
            values: Box::new(values),
        })
    }
}

#[cfg(test)]
mod tests {
    use arrow_buffer::BooleanBuffer;
    use bytes::Bytes;
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec, Encoding};
    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::IrType;

    use super::*;
    use crate::filter::compile::{FloatPred, OrdPred};
    use crate::page::Pages;
    use crate::value::fixed::{Fixed, NarrowI32, Native};
    use par1_ir::Bitmap;

    fn unwrap_fixed_step(step: FilterStep) -> (Bitmap, Option<IrColumn>) {
        match step {
            FilterStep::Consumed(mask) => (mask, None),
            FilterStep::Selected { mask, values } => (mask, Some(*values)),
            _ => panic!("expected Consumed or Selected"),
        }
    }

    fn v1_header(uncompressed_len: usize, compressed_len: usize, rows: usize) -> Vec<u8> {
        let mut h = Vec::new();
        encode_data_page_v1_header(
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
        encode_data_page_v2_header(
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

        let pred_i16 = TypedPred::Int16(OrdPred::In(vec![-200, 42, 32_767, 100]));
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
                        for mode in [FilterMode::Consume, FilterMode::Select] {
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
                                Fixed::new(NarrowI32::<u16>::new(), IrType::Int16, |s| {
                                    crate::value::fixed::reinterpret_storage::<u16, i16>(s)
                                        .into_raw()
                                }),
                            );
                            let (mask, col) = unwrap_fixed_step(
                                leaf.filter_fixed_rows(
                                    sel,
                                    PlainFixedKind::I32ToI16,
                                    &pred_i16,
                                    null_allowed,
                                    mode,
                                )
                                .unwrap(),
                            );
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
                            if mode == FilterMode::Select {
                                let col = col.unwrap();
                                assert_eq!(col.len(), exp_vals.len());
                                let slice = col.as_scalar_slice::<i16>().expect("expected Int16");
                                for (idx, &exp) in exp_vals.iter().enumerate() {
                                    let is_valid = col.mask().is_none_or(|n| n.is_valid(idx));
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
        let pred_f64 = TypedPred::Float64(FloatPred::Eq(0.0));
        let pages = Pages::new(chunk, 0, f64_vals.len() as u64, None, 4 << 20, false);
        let mut leaf = FlatLeaf::new(
            pages,
            f64_vals.len() as u64,
            0,
            Fixed::new(Native::<i64>::bss_only(), IrType::Float64, |s| {
                crate::value::fixed::reinterpret_storage::<i64, f64>(s).into_raw()
            }),
        );
        let (mask, col) = unwrap_fixed_step(
            leaf.filter_fixed_rows(
                &WindowSelection::All(f64_vals.len()),
                PlainFixedKind::F64,
                &pred_f64,
                false,
                FilterMode::Select,
            )
            .unwrap(),
        );
        let col = col.unwrap();
        let vals = col.as_scalar_slice::<f64>().expect("expected Float64");
        let exp: Vec<u64> = f64_vals
            .iter()
            .copied()
            .filter(|&v| v == 0.0)
            .map(f64::to_bits)
            .collect();
        assert_eq!(mask.count_set(), exp.len());
        let got: Vec<u64> = vals.iter().copied().map(f64::to_bits).collect();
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
        let pred = TypedPred::Int32(OrdPred::Range {
            lower: Some(100),
            upper: Some(400),
        });

        for mode in [FilterMode::Consume, FilterMode::Select] {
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
                Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw),
            );
            let (mask, col) = unwrap_fixed_step(
                leaf.filter_fixed_rows(&sel, PlainFixedKind::I32, &pred, false, mode)
                    .unwrap(),
            );
            assert_eq!(mask.len(), total_rows);
            assert_eq!(mask.count_set(), 16);
            let metrics = leaf.pages.take_metrics();
            assert_eq!(metrics.pages_decompressed, 1);
            assert_eq!(metrics.pages_skipped, 1);
            if mode == FilterMode::Select {
                let col = col.unwrap();
                let vals = col.as_scalar_slice::<i32>().expect("expected Int32");
                let exp: Vec<i32> = (10..=40).step_by(2).map(|i| i * 10).collect();
                assert_eq!(vals, exp.as_slice());
            }
        }
    }
}
