//! Run-native selective dictionary gather over packed 64-bit selection masks.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};

use crate::bitpack::{BitPackedSlice, low_bits, read_u64_le, unpack_stream_max};
use crate::buffers::reserve;
use crate::rle::{HybridDecoder, Run};
use crate::validity::compact_u32_word;

use super::{BLOCK, check_indices, check_max, eof, is_erased_aligned, is_erased_pod, lut};

/// LSB-first 64-bit word slice selection mask over `len` dense positions
/// starting at bit `bit_offset`.
#[derive(Debug, Clone, Copy)]
struct WordMask<'a> {
    words: &'a [u64],
    bit_offset: usize,
    len: usize,
}

impl<'a> WordMask<'a> {
    fn try_new(words: &'a [u64], bit_offset: usize, len: usize) -> Result<Self> {
        let total_bits = words.len().saturating_mul(64);
        if bit_offset
            .checked_add(len)
            .is_none_or(|end| end > total_bits)
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "selection mask range {bit_offset}..+{len} exceeds {total_bits} bits"
            )));
        }
        Ok(Self {
            words,
            bit_offset,
            len,
        })
    }

    /// Returns up to `max_bits` (`1..=64`) selection bits starting at `pos`
    /// (`pos < self.len`), packed into the low `width` bits with high bits zeroed.
    #[inline(always)]
    fn word_at_bounded(&self, pos: usize, max_bits: usize) -> (u64, usize) {
        let width = (self.len - pos).min(max_bits).min(64);
        debug_assert!(width > 0);
        let bit = self.bit_offset + pos;
        let wi = bit / 64;
        let bi = bit % 64;
        let raw = if bi == 0 {
            self.words[wi]
        } else {
            let lo = self.words[wi] >> bi;
            if bi + width <= 64 {
                lo
            } else {
                lo | (self.words[wi + 1] << (64 - bi))
            }
        };
        let word = if width == 64 {
            raw
        } else {
            raw & ((1u64 << width) - 1)
        };
        (word, width)
    }

    /// Counts set bits in `start..start + count`.
    #[inline]
    fn count_range(&self, start: usize, count: usize) -> usize {
        if count == 0 {
            return 0;
        }
        let mut pos = start;
        let end = start + count;
        let mut total = 0usize;
        let first_bit = self.bit_offset + pos;
        let rem_in_word = 64 - (first_bit % 64);
        if !first_bit.is_multiple_of(64) || count < 64 {
            let take = rem_in_word.min(count);
            let w = (self.words[first_bit / 64] >> (first_bit % 64)) & low_bits(take as u32);
            total += w.count_ones() as usize;
            pos += take;
        }
        let mut wi = (self.bit_offset + pos) / 64;
        while end - pos >= 64 {
            total += self.words[wi].count_ones() as usize;
            wi += 1;
            pos += 64;
        }
        let tail = end - pos;
        if tail > 0 {
            total += (self.words[wi] & low_bits(tail as u32)).count_ones() as usize;
        }
        total
    }
}

type FillFn = unsafe fn(*const u8, u32, *mut u8, usize);
type GatherFn = unsafe fn(*const u8, usize, &lut::PreparedLut, &[u32], *mut u8, bool, bool);

/// Type-erased element fill and batch gather callbacks invoked once per RLE run
/// or per 48–256-key bit-packed batch.
struct SelectOps {
    dict: *const u8,
    dict_len: usize,
    elem_size: usize,
    prepared: lut::PreparedLut,
    prefetch: bool,
    aligned: bool,
    fill: FillFn,
    gather: GatherFn,
}

unsafe fn fill_unit<U: Copy>(dict: *const u8, value: u32, dst: *mut u8, count: usize) {
    // SAFETY: caller validated `value < dict_len` and `dst` holds `count` writable unaligned `U` slots.
    unsafe {
        let v = dict.cast::<U>().add(value as usize).read_unaligned();
        let out = dst.cast::<U>();
        for i in 0..count {
            out.add(i).write_unaligned(v);
        }
    }
}

unsafe fn gather_unit_prefetch<U: Copy>(
    dict: *const u8,
    dict_len: usize,
    prepared: &lut::PreparedLut,
    indices: &[u32],
    dst: *mut u8,
    prefetch: bool,
    aligned: bool,
) {
    const DIST: usize = 8;
    // SAFETY: caller guarantees `dict` holds `dict_len` unaligned `U` entries
    // (aligned when `aligned` is true), every index in `indices` is `< dict_len`,
    // and `dst` holds `indices.len()` writable slots.
    unsafe {
        let base = dict.cast::<U>();
        let out = dst.cast::<U>();
        if prefetch && indices.len() > DIST {
            let split = indices.len() - DIST;
            for idx in 0..split {
                super::super::prefetch(
                    &*base
                        .add(*indices.get_unchecked(idx + DIST) as usize)
                        .cast::<u8>(),
                );
                let v = base
                    .add(*indices.get_unchecked(idx) as usize)
                    .read_unaligned();
                out.add(idx).write_unaligned(v);
            }
            for idx in split..indices.len() {
                let v = base
                    .add(*indices.get_unchecked(idx) as usize)
                    .read_unaligned();
                out.add(idx).write_unaligned(v);
            }
            return;
        }
        if matches!(size_of::<U>(), 1 | 2 | 4 | 8)
            && lut::try_gather_small_lut_unit(base, prepared, indices, out)
        {
            return;
        }
        super::gather_scalar_unit(base, dict_len, indices, out, aligned);
    }
}

unsafe fn fill_typed<T: Copy>(dict: *const u8, value: u32, dst: *mut u8, count: usize) {
    // SAFETY: caller validated `value < dict_len` and `dst` holds `count` aligned writable `T` slots.
    unsafe {
        let v = *dict.cast::<T>().add(value as usize);
        let out = std::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<T>>(), count);
        out.fill(MaybeUninit::new(v));
    }
}

unsafe fn gather_typed<T: Copy>(
    dict: *const u8,
    _dict_len: usize,
    _prepared: &lut::PreparedLut,
    indices: &[u32],
    dst: *mut u8,
    _prefetch: bool,
    _aligned: bool,
) {
    // SAFETY: caller guarantees every index `< dict_len` and `dst` holds aligned writable `T` slots.
    unsafe {
        let base = dict.cast::<T>();
        let out = dst.cast::<MaybeUninit<T>>();
        for (idx, &k) in indices.iter().enumerate() {
            out.add(idx).write(MaybeUninit::new(*base.add(k as usize)));
        }
    }
}

/// Flushes `keys_buf[..batch_len]` to `dst` at `*dst_pos`, checking bounds once
/// via `batch_max`.
fn flush_sparse_keys(
    ops: &SelectOps,
    keys_buf: &[u32; 64],
    batch_len: &mut usize,
    batch_max: &mut u32,
    dst: *mut u8,
    dst_pos: &mut usize,
) -> Result<()> {
    let n = *batch_len;
    if n == 0 {
        return Ok(());
    }
    check_max(*batch_max, ops.dict_len)?;
    // SAFETY: every key in `keys_buf[..n]` is `<= *batch_max < ops.dict_len`,
    // and `*dst_pos + n` stays within the caller-reserved capacity.
    unsafe {
        (ops.gather)(
            ops.dict,
            ops.dict_len,
            &ops.prepared,
            &keys_buf[..n],
            dst.add(*dst_pos * ops.elem_size),
            ops.prefetch,
            ops.aligned,
        );
    }
    *dst_pos += n;
    *batch_len = 0;
    *batch_max = 0;
    Ok(())
}

/// Selectively decodes values from a `bit_width`-bit (`1 <= bit_width <= 32`)
/// bit-packed run for rows selected by `mask` starting at `mask_base`, writing
/// into `dst` and returning the number of values written.
#[expect(
    clippy::too_many_arguments,
    reason = "internal kernel reusing caller stack buffers"
)]
fn select_packed(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    len: usize,
    mask: WordMask<'_>,
    mask_base: usize,
    ops: &SelectOps,
    block: &mut [u32; BLOCK],
    compact_buf: &mut [u32; BLOCK + 64],
    keys_buf: &mut [u32; 64],
    dst: *mut u8,
) -> Result<usize> {
    const SPARSE_THRESH: u32 = 12;
    const FLUSH_LEN: usize = 48;

    let bw = usize::from(bit_width);
    debug_assert!((1..=32).contains(&bw));
    let src_stream = slice.stream();
    let mask_w = low_bits(u32::from(bit_width));
    let max_byte = (offset + len - 1).saturating_mul(bw) >> 3;
    let all_fast = src_stream.len() >= 8 && max_byte <= src_stream.len() - 8;

    let mut pos = 0usize;
    let mut dst_pos = 0usize;
    let mut batch_len = 0usize;
    let mut batch_max = 0u32;

    while pos < len {
        let (w, width) = mask.word_at_bounded(mask_base + pos, len - pos);
        if w == 0 {
            pos += width;
            continue;
        }
        let pop = w.count_ones();
        if pop <= SPARSE_THRESH {
            if batch_len + (pop as usize) > keys_buf.len() {
                flush_sparse_keys(
                    ops,
                    keys_buf,
                    &mut batch_len,
                    &mut batch_max,
                    dst,
                    &mut dst_pos,
                )?;
            }
            let mut bits = w;
            if all_fast {
                let ptr = src_stream.as_ptr();
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let bit = (offset + pos + i) * bw;
                    let byte = bit >> 3;
                    let shift = (bit & 7) as u32;
                    // SAFETY: `pos + i < len`, so `byte <= max_byte <= src_stream.len() - 8`,
                    // and `shift + bw <= 7 + 32 = 39 <= 64`.
                    let raw = u64::from_le(unsafe { ptr.add(byte).cast::<u64>().read_unaligned() });
                    let k = ((raw >> shift) & mask_w) as u32;
                    keys_buf[batch_len] = k;
                    batch_max = batch_max.max(k);
                    batch_len += 1;
                }
            } else {
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let bit = (offset + pos + i) * bw;
                    let byte = bit >> 3;
                    let shift = (bit & 7) as u32;
                    let raw = read_u64_le(src_stream, byte);
                    let k = ((raw >> shift) & mask_w) as u32;
                    keys_buf[batch_len] = k;
                    batch_max = batch_max.max(k);
                    batch_len += 1;
                }
            }
            if batch_len >= FLUSH_LEN {
                flush_sparse_keys(
                    ops,
                    keys_buf,
                    &mut batch_len,
                    &mut batch_max,
                    dst,
                    &mut dst_pos,
                )?;
            }
            pos += width;
        } else {
            flush_sparse_keys(
                ops,
                keys_buf,
                &mut batch_len,
                &mut batch_max,
                dst,
                &mut dst_pos,
            )?;
            let mut dense_words = [(0u64, 0usize); 4];
            dense_words[0] = (w, width);
            let mut n_dense = 1usize;
            let mut chunk_rows = width;
            let mut chunk_sel = pop as usize;
            while n_dense < dense_words.len() && pos + chunk_rows < len && chunk_rows < BLOCK {
                let rem_chunk = (len - (pos + chunk_rows)).min(BLOCK - chunk_rows);
                let (nw, nwidth) = mask.word_at_bounded(mask_base + pos + chunk_rows, rem_chunk);
                let npop = nw.count_ones();
                if npop <= SPARSE_THRESH {
                    break;
                }
                dense_words[n_dense] = (nw, nwidth);
                n_dense += 1;
                chunk_rows += nwidth;
                chunk_sel += npop as usize;
            }
            let max = unpack_stream_max(bit_width, slice, offset + pos, &mut block[..chunk_rows]);
            if chunk_sel == chunk_rows {
                check_max(max, ops.dict_len)?;
                // SAFETY: every key in `block[..chunk_rows]` is `<= max < ops.dict_len`.
                unsafe {
                    (ops.gather)(
                        ops.dict,
                        ops.dict_len,
                        &ops.prepared,
                        &block[..chunk_rows],
                        dst.add(dst_pos * ops.elem_size),
                        ops.prefetch,
                        ops.aligned,
                    );
                }
            } else {
                let mut out_k = 0usize;
                let mut base = 0usize;
                for &(dw, dwidth) in &dense_words[..n_dense] {
                    let full = low_bits(dwidth as u32);
                    if dw == full {
                        compact_buf[out_k..out_k + dwidth]
                            .copy_from_slice(&block[base..base + dwidth]);
                        out_k += dwidth;
                    } else if dwidth == 64 {
                        let chunk: &[u32; 64] = block[base..base + 64]
                            .try_into()
                            .expect("dwidth == 64 fits in block");
                        out_k += compact_u32_word(dw, chunk, &mut compact_buf[out_k..]);
                    } else {
                        let mut bits = dw;
                        while bits != 0 {
                            let i = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            compact_buf[out_k] = block[base + i];
                            out_k += 1;
                        }
                    }
                    base += dwidth;
                }
                debug_assert_eq!(out_k, chunk_sel);
                if max as usize >= ops.dict_len {
                    check_indices(&compact_buf[..chunk_sel], ops.dict_len)?;
                }
                // SAFETY: every key in `compact_buf[..chunk_sel]` is `< ops.dict_len`.
                unsafe {
                    (ops.gather)(
                        ops.dict,
                        ops.dict_len,
                        &ops.prepared,
                        &compact_buf[..chunk_sel],
                        dst.add(dst_pos * ops.elem_size),
                        ops.prefetch,
                        ops.aligned,
                    );
                }
            }
            dst_pos += chunk_sel;
            pos += chunk_rows;
        }
    }

    flush_sparse_keys(
        ops,
        keys_buf,
        &mut batch_len,
        &mut batch_max,
        dst,
        &mut dst_pos,
    )?;
    Ok(dst_pos)
}

/// Non-generic selective decode driver shared across all element types and widths.
#[inline(never)]
fn select_dict_to(
    indices: &mut HybridDecoder<'_>,
    ops: &SelectOps,
    mask: WordMask<'_>,
    dst: *mut u8,
    selected: usize,
) -> Result<()> {
    let total = mask.len;
    let bit_width = indices.bit_width();
    let mut block = [0u32; BLOCK];
    let mut compact_buf = [0u32; BLOCK + 64];
    let mut keys_buf = [0u32; 64];
    let mut mask_pos = 0usize;
    let mut dst_pos = 0usize;

    while mask_pos < total {
        let rem = total - mask_pos;
        if dst_pos == selected {
            indices.skip(rem)?;
            break;
        }
        let Some(run) = indices.next_run(rem)? else {
            return Err(eof(total));
        };
        let run_len = run.len();
        debug_assert!(run_len <= rem);
        match run {
            Run::Rle { value, len } => {
                let sel_in_run = if mask_pos == 0 && len == total {
                    selected
                } else {
                    mask.count_range(mask_pos, len)
                };
                if sel_in_run > 0 {
                    check_max(value, ops.dict_len)?;
                    // SAFETY: `value < ops.dict_len` and `dst_pos + sel_in_run <= selected`.
                    unsafe {
                        (ops.fill)(
                            ops.dict,
                            value,
                            dst.add(dst_pos * ops.elem_size),
                            sel_in_run,
                        );
                    }
                    dst_pos += sel_in_run;
                }
            }
            Run::BitPacked { data, offset, len } => {
                if !(1..=32).contains(&bit_width) {
                    return Err(ParquetError::general_fmt(format_args!(
                        "invalid RLE bit width {bit_width}"
                    )));
                }
                // SAFETY: `dst_pos <= selected`.
                let written = select_packed(
                    bit_width,
                    data,
                    offset,
                    len,
                    mask,
                    mask_pos,
                    ops,
                    &mut block,
                    &mut compact_buf,
                    &mut keys_buf,
                    unsafe { dst.add(dst_pos * ops.elem_size) },
                )?;
                dst_pos += written;
            }
        }
        mask_pos += run_len;
    }

    debug_assert_eq!(dst_pos, selected);
    Ok(())
}

/// Validates `mask_words` and computes how many entries are selected, skipping
/// `indices` immediately when zero rows match.
#[inline(never)]
fn prepare_mask<'a>(
    indices: &mut HybridDecoder<'_>,
    mask_words: &'a [u64],
    mask_bit_offset: usize,
    len: usize,
    known_selected: Option<usize>,
) -> Result<Option<(WordMask<'a>, usize)>> {
    let mask = WordMask::try_new(mask_words, mask_bit_offset, len)?;
    if len == 0 {
        return Ok(None);
    }
    let selected = match known_selected {
        Some(k) => {
            debug_assert_eq!(k, mask.count_range(0, len));
            k
        }
        None => mask.count_range(0, len),
    };
    if selected == 0 {
        indices.skip(len)?;
        return Ok(None);
    }
    Ok(Some((mask, selected)))
}

/// Non-generic width dispatcher compiled once inside `par1-kernel`.
///
/// # Safety
///
/// `width` must be one of `1, 2, 4, 8, 12, 16, 32`. `dict` must be readable for
/// `dict_len * width` bytes (initialized bytes if `allow_lut` is true), and
/// `dst` must be writable for `selected * width` bytes.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal non-generic width dispatcher for selective dictionary gather"
)]
unsafe fn select_width_to(
    width: usize,
    indices: &mut HybridDecoder<'_>,
    dict: *const u8,
    dict_len: usize,
    allow_lut: bool,
    aligned: bool,
    mask: WordMask<'_>,
    dst: *mut u8,
    selected: usize,
) -> Result<()> {
    let prepared = if allow_lut && matches!(width, 1 | 2 | 4 | 8) && dict_len > 0 {
        // SAFETY: `allow_lut` guarantees padding-free initialized dictionary bytes.
        let bytes = unsafe { std::slice::from_raw_parts(dict, dict_len * width) };
        lut::PreparedLut::prepare_bytes(bytes, width, dict_len)
    } else {
        lut::PreparedLut::none()
    };
    let (fill, gather): (FillFn, GatherFn) = match width {
        1 => (fill_unit::<u8>, gather_unit_prefetch::<u8>),
        2 => (fill_unit::<u16>, gather_unit_prefetch::<u16>),
        4 => (fill_unit::<u32>, gather_unit_prefetch::<u32>),
        8 => (fill_unit::<u64>, gather_unit_prefetch::<u64>),
        12 => (fill_unit::<[u8; 12]>, gather_unit_prefetch::<[u8; 12]>),
        16 => (fill_unit::<u128>, gather_unit_prefetch::<u128>),
        32 => (fill_unit::<[u128; 2]>, gather_unit_prefetch::<[u128; 2]>),
        _ => unreachable!("unsupported erased width {width}"),
    };
    let ops = SelectOps {
        dict,
        dict_len,
        elem_size: width,
        prepared,
        prefetch: dict_len.saturating_mul(width) > 128 * 1024,
        aligned,
        fill,
        gather,
    };
    select_dict_to(indices, &ops, mask, dst, selected)
}

#[cold]
#[inline(never)]
fn select_fallback_to<T: Copy>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    mask: WordMask<'_>,
    dst: *mut u8,
    selected: usize,
) -> Result<()> {
    let ops = SelectOps {
        dict: dict.as_ptr().cast::<u8>(),
        dict_len: dict.len(),
        elem_size: size_of::<T>(),
        prepared: lut::PreparedLut::none(),
        prefetch: false,
        aligned: true,
        fill: fill_typed::<T>,
        gather: gather_typed::<T>,
    };
    select_dict_to(indices, &ops, mask, dst, selected)
}

/// Appends the values selected by the `len` bits starting at `mask_bit_offset`
/// in `mask_words` from the next `len` dense indices of `indices` to `out`,
/// returning the number of selected values appended.
#[inline]
pub(super) fn select_slice<T: Copy + 'static>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    mask_words: &[u64],
    mask_bit_offset: usize,
    len: usize,
    known_selected: Option<usize>,
    out: &mut Vec<T>,
) -> Result<usize> {
    let Some((mask, selected)) =
        prepare_mask(indices, mask_words, mask_bit_offset, len, known_selected)?
    else {
        return Ok(0);
    };
    reserve(out, selected)?;
    let start = out.len();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    if is_erased_pod::<T>() {
        // SAFETY: `size_of::<T>()` is in the erased set; `dict` holds `dict.len()`
        // elements; `allow_lut` is true only for padding-free primitives; `dst`
        // has `selected` reserved elements of `size_of::<T>()` bytes.
        unsafe {
            select_width_to(
                size_of::<T>(),
                indices,
                dict.as_ptr().cast::<u8>(),
                dict.len(),
                lut::is_lut_primitive::<T>(),
                is_erased_aligned::<T>(),
                mask,
                dst,
                selected,
            )?;
        }
    } else {
        select_fallback_to(indices, dict, mask, dst, selected)?;
    }
    // SAFETY: `select_dict_to` succeeded, initializing all `selected` slots.
    unsafe { out.set_len(start + selected) };
    Ok(selected)
}

/// Appends `dict[k]` for each position in `0..len` whose bit is set in
/// `mask_words` starting at `mask_bit_offset` (LSB-first), consuming `len`
/// dense indices from `indices` and returning the number of values appended.
///
/// Only selected indices are bounds-checked against `dict.len()`. On error,
/// `out` is left unchanged.
pub fn select_dict_dense<T: Copy + 'static>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    mask_words: &[u64],
    mask_bit_offset: usize,
    len: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    select_slice(indices, dict, mask_words, mask_bit_offset, len, None, out)
}

/// Like [`select_dict_dense`], skipping the upfront popcount scan when the
/// caller already knows `known_selected`.
pub fn select_dict_dense_counted<T: Copy + 'static>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    mask_words: &[u64],
    mask_bit_offset: usize,
    len: usize,
    known_selected: Option<usize>,
    out: &mut Vec<T>,
) -> Result<usize> {
    select_slice(
        indices,
        dict,
        mask_words,
        mask_bit_offset,
        len,
        known_selected,
        out,
    )
}
