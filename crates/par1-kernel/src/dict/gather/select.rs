//! Run-native selective dictionary gather over packed 64-bit selection masks.

use par1_format::errors::{ParquetError, Result};
use par1_ir::Pod;
use par1_ir::bit::{WordMask, low_bits};

use crate::bitpack::{BitPackedSlice, unpack_stream};
use crate::buffers::{InitCursor, is_erased_width, try_extend_with};
use crate::byte_sink::DictViewSink;
use crate::compact::compact_u32_word;
use crate::rle::{BoundHybrid, Run};

use super::{BLOCK, eof, is_lut_width};
use crate::gather_table::lut;
use crate::gather_table::table::GatherTable;

/// Type-erased element fill and batch gather sink invoked once per RLE run
/// or per 48–256-key bit-packed batch.
trait SelectSink {
    fn fill_run(&mut self, value: u32, count: usize) -> Result<()>;
    fn gather_keys(&mut self, keys: &[u32]) -> Result<()>;
}

struct ErasedSink<'a, 'b, 'c, U: Pod> {
    table: GatherTable<'a, U>,
    prepared: lut::PreparedLut,
    prefetch: bool,
    out: &'b mut InitCursor<'c, U>,
}

impl<U: Pod> SelectSink for ErasedSink<'_, '_, '_, U> {
    fn fill_run(&mut self, value: u32, count: usize) -> Result<()> {
        let v = *self.table.get(value)?;
        self.out.write_fill_fast(count, v);
        Ok(())
    }

    fn gather_keys(&mut self, keys: &[u32]) -> Result<()> {
        self.table
            .gather_lut_or_scalar(keys, &self.prepared, self.prefetch, self.out)
    }
}

struct FallbackSink<'a, 'b, 'c, T: Copy> {
    table: GatherTable<'a, T>,
    out: &'b mut InitCursor<'c, T>,
}

impl<T: Copy> SelectSink for FallbackSink<'_, '_, '_, T> {
    fn fill_run(&mut self, value: u32, count: usize) -> Result<()> {
        let v = *self.table.get(value)?;
        self.out.write_fill_fast(count, v);
        Ok(())
    }

    fn gather_keys(&mut self, keys: &[u32]) -> Result<()> {
        self.table.gather_checked(keys, self.out)
    }
}

/// Flushes `keys_buf[..*batch_len]` through `sink` and resets `*batch_len`.
#[inline(always)]
fn flush_sparse_keys(
    sink: &mut dyn SelectSink,
    keys_buf: &[u32; 64],
    batch_len: &mut usize,
    written: &mut usize,
) -> Result<()> {
    let n = *batch_len;
    if n == 0 {
        return Ok(());
    }
    sink.gather_keys(&keys_buf[..n])?;
    *written += n;
    *batch_len = 0;
    Ok(())
}

/// Selectively decodes values from a `bit_width`-bit (`1 <= bit_width <= 32`)
/// bit-packed run for rows selected by `mask` starting at `mask_base`, writing
/// through `sink` and returning the number of values written.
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
    sink: &mut dyn SelectSink,
    block: &mut [u32; BLOCK],
    compact_buf: &mut [u32; BLOCK + 64],
    keys_buf: &mut [u32; 64],
) -> Result<usize> {
    const SPARSE_THRESH: u32 = 12;
    const FLUSH_LEN: usize = 48;

    if len == 0 {
        return Ok(0);
    }
    debug_assert!((1..=32).contains(&bit_width));

    let mut pos = 0usize;
    let mut written = 0usize;
    let mut batch_len = 0usize;

    while pos < len {
        let (w, width) = mask.word_at_bounded(mask_base + pos, len - pos);
        if w == 0 {
            pos += width;
            continue;
        }
        let pop = w.count_ones();
        if pop <= SPARSE_THRESH {
            if batch_len + (pop as usize) > keys_buf.len() {
                flush_sparse_keys(sink, keys_buf, &mut batch_len, &mut written)?;
            }
            let Ok(()) = slice.for_each_selected::<std::convert::Infallible>(
                bit_width,
                offset + pos,
                w,
                |_, k| {
                    keys_buf[batch_len] = k;
                    batch_len += 1;
                    Ok(())
                },
            );
            if batch_len >= FLUSH_LEN {
                flush_sparse_keys(sink, keys_buf, &mut batch_len, &mut written)?;
            }
            pos += width;
        } else {
            flush_sparse_keys(sink, keys_buf, &mut batch_len, &mut written)?;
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
            unpack_stream(bit_width, slice, offset + pos, &mut block[..chunk_rows]);
            if chunk_sel == chunk_rows {
                sink.gather_keys(&block[..chunk_rows])?;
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
                sink.gather_keys(&compact_buf[..chunk_sel])?;
            }
            written += chunk_sel;
            pos += chunk_rows;
        }
    }

    flush_sparse_keys(sink, keys_buf, &mut batch_len, &mut written)?;
    Ok(written)
}

/// Non-generic selective decode driver shared across all element types and widths.
#[inline(never)]
fn select_dict_to(
    indices: &mut BoundHybrid<'_>,
    sink: &mut dyn SelectSink,
    mask: WordMask<'_>,
    selected: usize,
) -> Result<()> {
    let total = mask.len();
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
                    sink.fill_run(value, sel_in_run)?;
                    dst_pos += sel_in_run;
                }
            }
            Run::BitPacked { data, offset, len } => {
                if !(1..=32).contains(&bit_width) {
                    return Err(ParquetError::general_fmt(format_args!(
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
                    sink,
                    &mut block,
                    &mut compact_buf,
                    &mut keys_buf,
                )?;
                dst_pos += written;
            }
        }
        mask_pos += run_len;
    }

    debug_assert_eq!(dst_pos, selected);
    Ok(())
}

/// Returns the verified count of selected entries in `mask`, skipping
/// `indices` immediately when zero rows match.
#[inline(never)]
pub(super) fn prepare_mask(indices: &mut BoundHybrid<'_>, mask: WordMask<'_>) -> Result<usize> {
    let len = mask.len();
    if len == 0 {
        return Ok(0);
    }
    let selected = mask.valid_count();
    if selected == 0 {
        indices.skip(len)?;
        return Ok(0);
    }
    Ok(selected)
}

#[inline(never)]
fn select_erased<U: Pod>(
    indices: &mut BoundHybrid<'_>,
    dict: &[U],
    allow_lut: bool,
    mask: WordMask<'_>,
    out: &mut InitCursor<'_, U>,
    selected: usize,
) -> Result<()> {
    let width = size_of::<U>();
    let prepared = if allow_lut && matches!(width, 1 | 2 | 4 | 8) && !dict.is_empty() {
        lut::PreparedLut::prepare_bytes(U::as_pod_bytes(dict), width, dict.len())
    } else {
        lut::PreparedLut::none()
    };
    let mut sink = ErasedSink {
        table: GatherTable::new(dict),
        prepared,
        prefetch: dict.len().saturating_mul(width) > 128 * 1024,
        out,
    };
    select_dict_to(indices, &mut sink, mask, selected)
}

/// Non-generic width dispatcher compiled once inside `par1-kernel`.
#[inline(never)]
fn select_width_to(
    width: usize,
    indices: &mut BoundHybrid<'_>,
    dict_bytes: &[u8],
    allow_lut: bool,
    mask: WordMask<'_>,
    out: &mut InitCursor<'_, u8>,
    selected: usize,
) -> Result<()> {
    macro_rules! go {
        ($w:literal) => {{
            let (dict, _) = dict_bytes.as_chunks::<$w>();
            out.write_unaligned_pod::<[u8; $w], _>(|dst| {
                select_erased(indices, dict, allow_lut && $w <= 8, mask, dst, selected)
            })
        }};
    }
    match width {
        1 => out.write_unaligned_pod::<u8, _>(|dst| {
            select_erased(indices, dict_bytes, allow_lut, mask, dst, selected)
        }),
        2 => go!(2),
        4 => go!(4),
        8 => go!(8),
        12 => go!(12),
        16 => go!(16),
        32 => go!(32),
        _ => unreachable!("unsupported erased width {width}"),
    }
}

#[cold]
#[inline(never)]
fn select_fallback_to<T: Copy>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    mask: WordMask<'_>,
    out: &mut InitCursor<'_, T>,
    selected: usize,
) -> Result<()> {
    let mut sink = FallbackSink {
        table: GatherTable::new(dict),
        out,
    };
    select_dict_to(indices, &mut sink, mask, selected)
}

/// Appends the values selected by `mask` from the next `mask.len()` dense
/// indices of `indices` to `out`, returning the number of selected values
/// appended.
#[inline]
pub(super) fn select_slice<T: Pod>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    mask: WordMask<'_>,
    out: &mut Vec<T>,
) -> Result<usize> {
    let selected = prepare_mask(indices, mask)?;
    if selected == 0 {
        return Ok(0);
    }
    try_extend_with(out, selected, |cursor| {
        macro_rules! aligned {
            ($u:ty) => {{
                let d = <$u>::try_from_pod_bytes(T::as_pod_bytes(dict))
                    .expect("aligned Pod slice matches scalar layout");
                cursor.as_pod_cursor::<$u, _>(|dst| {
                    select_erased(indices, d, is_lut_width::<$u>(), mask, dst, selected)
                })?;
            }};
        }
        match (size_of::<T>(), align_of::<T>()) {
            (1, _) => aligned!(u8),
            (2, a) if a >= align_of::<u16>() => aligned!(u16),
            (4, a) if a >= align_of::<u32>() => aligned!(u32),
            (8, a) if a >= align_of::<u64>() => aligned!(u64),
            (16, a) if a >= align_of::<u128>() => aligned!(u128),
            _ if is_erased_width::<T>() => {
                cursor.as_pod_bytes_cursor(|bytes| {
                    select_width_to(
                        size_of::<T>(),
                        indices,
                        T::as_pod_bytes(dict),
                        is_lut_width::<T>(),
                        mask,
                        bytes,
                        selected,
                    )
                })?;
            }
            _ => select_fallback_to(indices, dict, mask, cursor, selected)?,
        }
        Ok(cursor.len())
    })
}

/// Appends `dict[k]` for each position in `0..len` whose bit is set in
/// `mask_words` starting at `mask_bit_offset` (LSB-first), consuming `len`
/// dense indices from `indices` and returning the number of values appended.
///
/// Only selected indices are bounds-checked against `dict.len()`. On error,
/// `out` is left unchanged.
pub fn select_dict_dense<T: Pod>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    mask_words: &[u64],
    mask_bit_offset: usize,
    len: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    let mask = WordMask::try_new(mask_words, mask_bit_offset, len)?;
    select_slice(indices, dict, mask, out)
}

struct DictViewSelectSink<'a, 'b> {
    sink: &'a mut DictViewSink<'b>,
    prefetch: bool,
}

impl SelectSink for DictViewSelectSink<'_, '_> {
    fn fill_run(&mut self, value: u32, count: usize) -> Result<()> {
        self.sink.push_repeated(value, count)
    }

    fn gather_keys(&mut self, keys: &[u32]) -> Result<()> {
        self.sink.gather_keys(keys, self.prefetch)
    }
}

/// Selectively gathers dictionary views for positions set in `mask` into a
/// scoped [`DictViewSink`], returning the number of selected views appended.
#[inline(never)]
pub(super) fn select_views_to_sink(
    indices: &mut BoundHybrid<'_>,
    sink: &mut DictViewSink<'_>,
    mask: WordMask<'_>,
) -> Result<usize> {
    let selected = prepare_mask(indices, mask)?;
    if selected == 0 {
        return Ok(0);
    }
    sink.reserve(selected)?;
    let mut adapter = DictViewSelectSink {
        prefetch: sink.dict_len().saturating_mul(size_of::<u128>()) > 128 * 1024,
        sink,
    };
    select_dict_to(indices, &mut adapter, mask, selected)?;
    Ok(selected)
}

/// Appends `dict[k]` for each position whose bit is set in `mask` (LSB-first),
/// consuming `mask.len()` dense indices from `indices` and returning the number
/// of values appended.
///
/// Reuses any verified set-bit count carried by `mask` without rescanning the
/// bitmap. Only selected indices are bounds-checked against `dict.len()`. On
/// error, `out` is left unchanged.
pub fn select_dict_dense_mask<T: Pod>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    mask: WordMask<'_>,
    out: &mut Vec<T>,
) -> Result<usize> {
    select_slice(indices, dict, mask, out)
}
