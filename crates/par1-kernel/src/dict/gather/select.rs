//! Run-native selective dictionary gather over packed 64-bit selection masks.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};

use crate::bitpack::{BitPackedSlice, low_bits, read_u64_le, unpack_stream_max};
use crate::buffers::reserve;
use crate::rle::{HybridDecoder, Run};
use crate::validity::compact_u32_word;

use super::{BLOCK, Source, check_indices, check_max, eof, gather_to};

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
            return Err(ParquetError::InvalidInput(format!(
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

/// Writes `dict[i]` for each index `i` of `indices` to `dst`, issuing
/// distance-8 software prefetches when `prefetch` is true.
///
/// # Safety
///
/// `prepared` was created from `dict`, `dst.len() == indices.len()`, and every
/// index is below `dict.len()`.
#[inline(always)]
unsafe fn gather_to_prefetch<S: Source + ?Sized>(
    dict: &S,
    prepared: &S::Prepared,
    indices: &[u32],
    dst: &mut [MaybeUninit<S::Out>],
    prefetch: bool,
) {
    debug_assert_eq!(indices.len(), dst.len());
    const DIST: usize = 8;
    if prefetch && indices.len() > DIST {
        let split = indices.len() - DIST;
        for idx in 0..split {
            // SAFETY: `idx + DIST < indices.len()`, every index `< dict.len()`,
            // and `idx < dst.len()`.
            unsafe {
                dict.prefetch_unchecked(*indices.get_unchecked(idx + DIST));
                dst.get_unchecked_mut(idx)
                    .write(dict.get_unchecked(*indices.get_unchecked(idx)));
            }
        }
        for idx in split..indices.len() {
            // SAFETY: `idx < indices.len() == dst.len()` and index `< dict.len()`.
            unsafe {
                dst.get_unchecked_mut(idx)
                    .write(dict.get_unchecked(*indices.get_unchecked(idx)));
            }
        }
    } else {
        // SAFETY: as the caller guarantees.
        unsafe { gather_to(dict, prepared, indices, dst) };
    }
}

/// Flushes `keys_buf[..batch_len]` to `dst[*dst_pos..]`, checking bounds once
/// via `batch_max`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller prepared LUT and stack buffers"
)]
fn flush_sparse_keys<S: Source + ?Sized>(
    dict: &S,
    prepared: &S::Prepared,
    keys_buf: &[u32; 64],
    batch_len: &mut usize,
    batch_max: &mut u32,
    prefetch: bool,
    dst: &mut [MaybeUninit<S::Out>],
    dst_pos: &mut usize,
) -> Result<()> {
    let n = *batch_len;
    if n == 0 {
        return Ok(());
    }
    check_max(*batch_max, dict.len())?;
    // SAFETY: every key in `keys_buf[..n]` is `<= *batch_max < dict.len()`.
    unsafe {
        gather_to_prefetch(
            dict,
            prepared,
            &keys_buf[..n],
            &mut dst[*dst_pos..*dst_pos + n],
            prefetch,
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
///
/// Sparse 64-row mask words (`<= 12` selected bits) extract only the selected
/// keys directly by bit offset into a stack buffer and gather them in batches
/// with distance-8 prefetching on large dictionaries. Dense words coalesce up
/// to `BLOCK` rows and unpack via `unpack_stream_max` (AVX2 on x86_64 when
/// stream slop permits).
#[expect(
    clippy::too_many_arguments,
    reason = "internal kernel reusing caller stack buffers"
)]
fn select_packed<S: Source + ?Sized>(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    len: usize,
    mask: WordMask<'_>,
    mask_base: usize,
    dict: &S,
    prepared: &S::Prepared,
    prefetch: bool,
    block: &mut [u32; BLOCK],
    compact_buf: &mut [u32; BLOCK + 64],
    keys_buf: &mut [u32; 64],
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<usize> {
    /// Maximum set bits in a 64-row word before switching from direct random-bit
    /// extraction to block unpacking.
    const SPARSE_THRESH: u32 = 12;
    /// Flush sparse keys once this many accumulate so prefetch pipelines fill
    /// while leaving room for the next sparse word (`47 + 12 <= 64`).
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
                    dict,
                    prepared,
                    keys_buf,
                    &mut batch_len,
                    &mut batch_max,
                    prefetch,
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
                    dict,
                    prepared,
                    keys_buf,
                    &mut batch_len,
                    &mut batch_max,
                    prefetch,
                    dst,
                    &mut dst_pos,
                )?;
            }
            pos += width;
        } else {
            flush_sparse_keys(
                dict,
                prepared,
                keys_buf,
                &mut batch_len,
                &mut batch_max,
                prefetch,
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
                check_max(max, dict.len())?;
                // SAFETY: every key in `block[..chunk_rows]` is `<= max < dict.len()`.
                unsafe {
                    gather_to_prefetch(
                        dict,
                        prepared,
                        &block[..chunk_rows],
                        &mut dst[dst_pos..dst_pos + chunk_rows],
                        prefetch,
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
                if max as usize >= dict.len() {
                    // Unselected keys may exceed `dict.len()`; validate only
                    // the compacted selected keys so dense matches sparse.
                    check_indices(&compact_buf[..chunk_sel], dict.len())?;
                }
                // SAFETY: every key in `compact_buf[..chunk_sel]` is `< dict.len()`.
                unsafe {
                    gather_to_prefetch(
                        dict,
                        prepared,
                        &compact_buf[..chunk_sel],
                        &mut dst[dst_pos..dst_pos + chunk_sel],
                        prefetch,
                    );
                }
            }
            dst_pos += chunk_sel;
            pos += chunk_rows;
        }
    }

    flush_sparse_keys(
        dict,
        prepared,
        keys_buf,
        &mut batch_len,
        &mut batch_max,
        prefetch,
        dst,
        &mut dst_pos,
    )?;
    Ok(dst_pos)
}

/// Writes the values selected by `mask` from the next `mask.len` indices of
/// `indices` directly into `dst`; on success every element of `dst` is written.
fn select_dict_to<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    mask: WordMask<'_>,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let total = mask.len;
    let bit_width = indices.bit_width();
    let prepared = dict.prepare();
    let prefetch = dict.table_bytes() > 128 * 1024;
    let mut block = [0u32; BLOCK];
    let mut compact_buf = [0u32; BLOCK + 64];
    let mut keys_buf = [0u32; 64];
    let mut mask_pos = 0usize;
    let mut dst_pos = 0usize;

    while mask_pos < total {
        let rem = total - mask_pos;
        if dst_pos == dst.len() {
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
                    dst.len()
                } else {
                    mask.count_range(mask_pos, len)
                };
                if sel_in_run > 0 {
                    let v = dict.get(value)?;
                    dst[dst_pos..dst_pos + sel_in_run].fill(MaybeUninit::new(v));
                    dst_pos += sel_in_run;
                }
            }
            Run::BitPacked { data, offset, len } => {
                if !(1..=32).contains(&bit_width) {
                    return Err(ParquetError::General(format!(
                        "invalid RLE bit width {bit_width}"
                    )));
                }
                let written = select_packed(
                    bit_width,
                    data,
                    offset,
                    len,
                    mask,
                    mask_pos,
                    dict,
                    &prepared,
                    prefetch,
                    &mut block,
                    &mut compact_buf,
                    &mut keys_buf,
                    &mut dst[dst_pos..],
                )?;
                dst_pos += written;
            }
        }
        mask_pos += run_len;
    }

    debug_assert_eq!(dst_pos, dst.len());
    Ok(())
}

/// Appends the values selected by the `len` bits starting at `mask_bit_offset`
/// in `mask_words` from the next `len` dense indices of `indices` to `out`,
/// returning the number of selected values appended.
///
/// When `known_selected` is `Some(k)`, skips the upfront `WordMask::count_range`
/// scan (caller guarantees `k` equals the exact popcount of `mask_words` over
/// `mask_bit_offset..mask_bit_offset + len`).
pub(super) fn select_dict_dense_with<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    mask_words: &[u64],
    mask_bit_offset: usize,
    len: usize,
    known_selected: Option<usize>,
    out: &mut Vec<S::Out>,
) -> Result<usize> {
    let mask = WordMask::try_new(mask_words, mask_bit_offset, len)?;
    if len == 0 {
        return Ok(0);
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
        return Ok(0);
    }
    reserve(out, selected)?;
    let start = out.len();
    select_dict_to(
        indices,
        dict,
        mask,
        &mut out.spare_capacity_mut()[..selected],
    )?;
    // SAFETY: `select_dict_to` succeeded, so it initialized every slot in
    // `out.spare_capacity_mut()[..selected]`.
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
    select_dict_dense_with(indices, dict, mask_words, mask_bit_offset, len, None, out)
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
    select_dict_dense_with(
        indices,
        dict,
        mask_words,
        mask_bit_offset,
        len,
        known_selected,
        out,
    )
}
