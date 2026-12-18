//! Dictionary gather: resolving data-page dictionary indices into column
//! values under the [decoding contract](crate#decoding-contract).
//!
//! A Parquet dictionary-encoded column stores unique values once in a
//! dictionary page and encodes each data page as a stream of `u32` indices
//! (RLE / bit-packed via [`crate::rle::BoundHybrid`]). This module turns those
//! indices back into materialized column buffers across three dictionary
//! layouts:
//!
//! - Fixed-width primitives (`&[T]`): naturally aligned scalars erase to `u8`,
//!   `u16`, `u32`, `u64`, or `u128` (with unaligned byte-array fallbacks for
//!   `2, 4, 8, 12, 16, 32`-byte fixed-length types) so semantic aliases share
//!   compiled kernels with register-wide branchless codegen, using in-register
//!   SIMD shuffle tables (`AVX2` `vpshufb` / `vpermd`, `NEON` `vqtbl*`) for
//!   small dictionaries and fused narrow unpack-and-gather for `W = 1..=8`.
//! - Offset byte arrays ([`OffsetDictionary`]): validated once at dictionary
//!   load time; gathers copy bytes into `(offsets, values)` buffers or an
//!   [`crate::byte_sink::OffsetSink`] and stop at a caller-supplied byte limit
//!   so batches stay bounded.
//! - View byte arrays ([`ViewDictionary`]): holds prebuilt 16-byte `par1-ir`
//!   views pointing into dictionary buffers, sharing the 16-byte gather kernel
//!   and applying any non-zero buffer-index shift in an L1-hot pass.
//!
//! Every entry point comes in two input shapes: fused directly over a
//! [`crate::rle::BoundHybrid`] (`decode_dict*`, plus [`select_dict_dense`],
//! [`select_dict_dense_mask`], [`select_dict_views_dense`], and
//! [`select_dict_views_dense_mask`] for bitmask-selected rows) or over a
//! pre-unpacked `&[u32]` slice (`gather*`).
//!
//! To keep inner loops free of per-element bounds branches:
//!
//! - RLE runs validate the single repeated index once, then fill.
//! - Narrow bit-packed runs (`W = 1..=8`) gather directly through a fixed-size
//!   `&[U; 2^W]` prefix when `dict.len() >= 2^W`, or validate 8-key group
//!   maxima before gathering when `dict.len() < 2^W`.
//! - Wider bit-packed runs unpack a 256-index block and verify
//!   `max < dict.len()` once per block before gathering.
//! - Because a tiny RLE run can encode up to `2^31 - 1` rows, callers must
//!   bound requested counts and validity lengths by their batch size.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::WordMask;
use par1_ir::buffer::IrBuf;
use par1_ir::{BitSlice, Pod};

use crate::bitpack::{BitPackedSlice, Lane};
use crate::buffers::{InitCursor, is_erased_width, reserve, try_extend_with};
pub use crate::byte_sink::ViewDictionary;
use crate::byte_sink::{DictViewSink, ViewSink};
use crate::rle::{BoundHybrid, NarrowSink, Run};
use crate::spread::exact_mask;

mod bytes;
mod select;
#[cfg(test)]
mod tests;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
pub(super) use crate::gather_table::lut::pack_16_u32_to_u8;
pub use bytes::{OffsetDictionary, decode_dict_bytes, decode_dict_bytes_into, gather_bytes};
pub use select::{select_dict_dense, select_dict_dense_mask};

use crate::gather_table::lut;
use crate::gather_table::table::GatherTable;
use crate::gather_table::{check_max, max_index, out_of_range};

/// Returns an error unless every index of `indices` is below `len`.
#[inline]
fn check_indices(indices: &[u32], len: usize) -> Result<()> {
    if indices.is_empty() {
        return Ok(());
    }
    check_max(max_index(indices), len)
}

/// Indices unpacked at a time from a bit-packed run.
const BLOCK: usize = 256;

/// Slots of a validity whose indices are decoded at a time.
const SPACED_BLOCK: usize = 512;

/// Views decoded per L1-resident chunk when shifting long-view buffer indices.
const SHIFT_CHUNK: usize = 1024;

/// Returns `true` when `T`'s byte width matches the in-register SIMD LUT
/// gather kernels (`1, 2, 4, 8` bytes).
#[inline(always)]
pub(super) const fn is_lut_width<T: Pod>() -> bool {
    matches!(size_of::<T>(), 1 | 2 | 4 | 8)
}

#[cold]
#[inline(never)]
fn eof(n: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!("dictionary indices end before {n} values"))
}

#[cold]
#[inline(never)]
fn size_overflow(n: usize, width: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!("{n} values of {width} bytes overflow"))
}

#[inline(always)]
fn prepare_lut_unit<U: Pod>(dict: &[U], allow_lut: bool) -> lut::PreparedLut {
    if !matches!(size_of::<U>(), 1 | 2 | 4 | 8) || !allow_lut || dict.is_empty() {
        return lut::PreparedLut::none();
    }
    lut::PreparedLut::prepare_bytes(U::as_pod_bytes(dict), size_of::<U>(), dict.len())
}

/// Dispatches a narrow bit width `1..=8` with both `W` and `N = 1 << W` as
/// compile-time constants.
macro_rules! with_narrow_width {
    ($bw:expr, ($W:ident, $N:ident) => $body:expr, _ => $other:expr) => {
        match $bw {
            1 => {
                const $W: usize = 1;
                const $N: usize = 2;
                $body
            }
            2 => {
                const $W: usize = 2;
                const $N: usize = 4;
                $body
            }
            3 => {
                const $W: usize = 3;
                const $N: usize = 8;
                $body
            }
            4 => {
                const $W: usize = 4;
                const $N: usize = 16;
                $body
            }
            5 => {
                const $W: usize = 5;
                const $N: usize = 32;
                $body
            }
            6 => {
                const $W: usize = 6;
                const $N: usize = 64;
                $body
            }
            7 => {
                const $W: usize = 7;
                const $N: usize = 128;
                $body
            }
            8 => {
                const $W: usize = 8;
                const $N: usize = 256;
                $body
            }
            _ => $other,
        }
    };
}

/// Gathers aligned 8-value narrow groups directly through a full `2^W`-entry
/// dictionary prefix (`N == 1 << W`), returning the number of decoded values
/// (`groups * 8`).
#[inline(always)]
fn gather_narrow_direct_groups_inline<U: Copy, const W: usize, const N: usize>(
    direct: &[U; N],
    slice: BitPackedSlice<'_>,
    pos: usize,
    len: usize,
    out: &mut InitCursor<'_, U>,
) -> usize {
    const { assert!(W >= 1 && W <= 8 && N == (1usize << W)) };
    let Some(groups) = slice.narrow_groups8::<W>(pos, len) else {
        return 0;
    };
    let n_groups = groups.len();
    let mask = N - 1;
    if W == 1 {
        out.write_bit_select8(n_groups, direct[0], direct[1], |g| groups.load(g) as u8);
    } else {
        let Ok(()) = out.try_write_groups8::<u64, std::convert::Infallible>(
            n_groups,
            |g| Ok(groups.load(g)),
            |&x, i| direct[((x >> (i * W)) as usize) & mask],
        );
    }
    n_groups * 8
}

#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
fn gather_narrow_direct_groups<U: Copy, const W: usize, const N: usize>(
    direct: &[U; N],
    slice: BitPackedSlice<'_>,
    pos: usize,
    len: usize,
    out: &mut InitCursor<'_, U>,
) -> usize {
    gather_narrow_direct_groups_inline::<U, W, N>(direct, slice, pos, len, out)
}

#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
fn gather_narrow_checked_groups<U: Copy, const W: usize>(
    table: GatherTable<'_, U>,
    slice: BitPackedSlice<'_>,
    pos: usize,
    len: usize,
    out: &mut InitCursor<'_, U>,
) -> Result<usize> {
    let Some(groups) = slice.narrow_groups8::<W>(pos, len) else {
        return Ok(0);
    };
    table.gather_narrow_groups(&groups, out)?;
    Ok(groups.len() * 8)
}

/// Scalar narrow tail for unaligned starts, trailing `< 8` values, and
/// odd-width groups without 8 bytes of trailing stream slack.
#[inline(never)]
fn gather_narrow_tail<U: Copy>(
    w: usize,
    slice: BitPackedSlice<'_>,
    pos: usize,
    len: usize,
    dict: &[U],
    out: &mut InitCursor<'_, U>,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let gather = GatherTable::new(dict);
    slice.for_each_narrow_tail(w, pos, len, |k| {
        out.push(*gather.get(k)?);
        Ok(())
    })
}

struct DirectNarrowSink<'a, 'b, 'c, U: Copy, const W: usize, const N: usize> {
    direct: &'a [U; N],
    out: &'b mut InitCursor<'c, U>,
}

impl<U: Copy, const W: usize, const N: usize> NarrowSink<'_>
    for DirectNarrowSink<'_, '_, '_, U, W, N>
{
    #[inline(always)]
    fn rle(&mut self, value: u32, len: usize) -> Result<()> {
        let v = *self
            .direct
            .get(value as usize)
            .ok_or_else(|| out_of_range(value, N))?;
        self.out.write_fill_fast(len, v);
        Ok(())
    }

    #[inline(always)]
    fn packed_aligned(&mut self, data: BitPackedSlice<'_>, len: usize) -> Result<()> {
        let done = if len >= 8 {
            gather_narrow_direct_groups_inline::<U, W, N>(self.direct, data, 0, len, self.out)
        } else {
            0
        };
        if done < len {
            gather_narrow_tail(W, data, done, len - done, self.direct.as_slice(), self.out)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn packed(&mut self, data: BitPackedSlice<'_>, offset: usize, len: usize) -> Result<()> {
        let done = if offset.is_multiple_of(8) && len >= 8 {
            gather_narrow_direct_groups_inline::<U, W, N>(self.direct, data, offset, len, self.out)
        } else {
            0
        };
        if done < len {
            gather_narrow_tail(
                W,
                data,
                offset + done,
                len - done,
                self.direct.as_slice(),
                self.out,
            )?;
        }
        Ok(())
    }
}

struct TableNarrowSink<'a, 'b, 'c, U: Copy, const W: usize> {
    table: GatherTable<'a, U>,
    dict: &'a [U],
    out: &'b mut InitCursor<'c, U>,
}

impl<U: Copy, const W: usize> NarrowSink<'_> for TableNarrowSink<'_, '_, '_, U, W> {
    #[inline(always)]
    fn rle(&mut self, value: u32, len: usize) -> Result<()> {
        let v = *self.table.get(value)?;
        self.out.write_fill_fast(len, v);
        Ok(())
    }

    #[inline(always)]
    fn packed_aligned(&mut self, data: BitPackedSlice<'_>, len: usize) -> Result<()> {
        let done = if let Some(groups) = data.narrow_groups8::<W>(0, len) {
            self.table.gather_narrow_groups(&groups, self.out)?;
            groups.len() * 8
        } else {
            0
        };
        if done < len {
            gather_narrow_tail(W, data, done, len - done, self.dict, self.out)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn packed(&mut self, data: BitPackedSlice<'_>, offset: usize, len: usize) -> Result<()> {
        let done = if let Some(groups) = data.narrow_groups8::<W>(offset, len) {
            self.table.gather_narrow_groups(&groups, self.out)?;
            groups.len() * 8
        } else {
            0
        };
        if done < len {
            gather_narrow_tail(W, data, offset + done, len - done, self.dict, self.out)?;
        }
        Ok(())
    }
}

#[inline(never)]
fn decode_to_narrow_direct<U: Copy, const W: usize, const N: usize>(
    indices: &mut BoundHybrid<'_>,
    direct: &[U; N],
    out: &mut InitCursor<'_, U>,
    n: usize,
) -> Result<()> {
    out.try_write_window(n, |sub| {
        let mut sink = DirectNarrowSink::<U, W, N> { direct, out: sub };
        let complete = indices.drive_narrow_runs::<W>(n, &mut sink)?;
        if !complete {
            return Err(eof(n));
        }
        Ok(())
    })
}

#[inline(never)]
fn decode_to_narrow_checked<U: Copy, const W: usize>(
    indices: &mut BoundHybrid<'_>,
    dict: &[U],
    out: &mut InitCursor<'_, U>,
    n: usize,
) -> Result<()> {
    let table = GatherTable::new(dict);
    out.try_write_window(n, |sub| {
        let mut sink = TableNarrowSink::<U, W> {
            table,
            dict,
            out: sub,
        };
        let complete = indices.drive_narrow_runs::<W>(n, &mut sink)?;
        if !complete {
            return Err(eof(n));
        }
        Ok(())
    })
}

fn decode_to_narrow<U: Copy>(
    indices: &mut BoundHybrid<'_>,
    bit_width: u8,
    dict: &[U],
    out: &mut InitCursor<'_, U>,
    n: usize,
) -> Result<()> {
    with_narrow_width!(
        bit_width,
        (W, N) => {
            if let Some(direct) = dict.first_chunk::<N>() {
                decode_to_narrow_direct::<U, W, N>(indices, direct, out, n)
            } else {
                decode_to_narrow_checked::<U, W>(indices, dict, out, n)
            }
        },
        _ => unreachable!()
    )
}

fn gather_packed_narrow<U: Copy>(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    dict: &[U],
    out: &mut InitCursor<'_, U>,
    k: usize,
) -> Result<()> {
    with_narrow_width!(
        bit_width,
        (W, N) => {
            let done = if offset.is_multiple_of(8) && k >= 8 {
                if let Some(direct) = dict.first_chunk::<N>() {
                    gather_narrow_direct_groups::<U, W, N>(direct, slice, offset, k, out)
                } else {
                    gather_narrow_checked_groups::<U, W>(
                        GatherTable::new(dict),
                        slice,
                        offset,
                        k,
                        out,
                    )?
                }
            } else {
                0
            };
            if done < k {
                gather_narrow_tail(W, slice, offset + done, k - done, dict, out)?;
            }
            Ok(())
        },
        _ => unreachable!()
    )
}

/// Block gather strategy parameterized for [`decode_to_with`]: [`ScalarGather`]
/// (ZST, zero LUT code) or [`LutGather`] (in-register SIMD LUT).
trait BlockGather<U: Copy> {
    fn gather(
        &self,
        table: GatherTable<'_, U>,
        keys: &[u32],
        out: &mut InitCursor<'_, U>,
    ) -> Result<()>;
}

struct ScalarGather;

impl<U: Copy> BlockGather<U> for ScalarGather {
    #[inline(always)]
    fn gather(
        &self,
        table: GatherTable<'_, U>,
        keys: &[u32],
        out: &mut InitCursor<'_, U>,
    ) -> Result<()> {
        table.gather_checked(keys, out)
    }
}

struct LutGather<'a>(&'a lut::PreparedLut);

impl<U: Pod> BlockGather<U> for LutGather<'_> {
    #[inline(always)]
    fn gather(
        &self,
        table: GatherTable<'_, U>,
        keys: &[u32],
        out: &mut InitCursor<'_, U>,
    ) -> Result<()> {
        table.gather_lut_or_scalar(keys, self.0, false, out)
    }
}

/// Decodes `n` values from `indices` into `out` using the erased scalar unit `U`.
#[inline(never)]
fn decode_to_unit<U: Pod>(
    indices: &mut BoundHybrid<'_>,
    dict: &[U],
    allow_lut: bool,
    out: &mut InitCursor<'_, U>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let bit_width = indices.bit_width();
    if matches!(size_of::<U>(), 4 | 8 | 16) && (1..=8).contains(&bit_width) {
        return decode_to_narrow(indices, bit_width, dict, out, n);
    }
    if matches!(size_of::<U>(), 1 | 2) {
        if allow_lut {
            let prepared = prepare_lut_unit(dict, true);
            if prepared.is_active() {
                return decode_to_with(indices, dict, LutGather(&prepared), out, n);
            }
        }
        if (1..=8).contains(&bit_width) {
            return decode_to_narrow(indices, bit_width, dict, out, n);
        }
    }
    decode_to_with(indices, dict, ScalarGather, out, n)
}

#[inline(never)]
fn decode_to_with<U: Copy, G: BlockGather<U>>(
    indices: &mut BoundHybrid<'_>,
    dict: &[U],
    gather: G,
    out: &mut InitCursor<'_, U>,
    n: usize,
) -> Result<()> {
    let table = GatherTable::new(dict);
    let bit_width = indices.bit_width();
    let mut block = [const { MaybeUninit::<u32>::uninit() }; BLOCK];
    out.try_write_window(n, |sub| {
        let complete = indices.for_each_run(n, |run| {
            let k = run.len();
            match run {
                Run::Rle { value, .. } => {
                    let v = *table.get(value)?;
                    sub.write_fill_fast(k, v);
                }
                Run::BitPacked { data, offset, .. } => {
                    gather_packed(
                        bit_width, data, offset, dict, table, &gather, &mut block, sub, k,
                    )?;
                }
            }
            Ok(())
        })?;
        if !complete {
            return Err(eof(n));
        }
        Ok(())
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller unpacked-index block"
)]
fn gather_packed<U: Copy, G: BlockGather<U>>(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    dict: &[U],
    table: GatherTable<'_, U>,
    gather: &G,
    block: &mut [MaybeUninit<u32>; BLOCK],
    out: &mut InitCursor<'_, U>,
    len: usize,
) -> Result<()> {
    if size_of::<U>() < 4 && len < 32 && (1..=8).contains(&bit_width) {
        return gather_packed_narrow(bit_width, slice, offset, dict, out, len);
    }
    let mut done = 0;
    while done < len {
        let chunk_len = (len - done).min(BLOCK);
        let mut cursor = InitCursor::new(&mut block[..chunk_len]);
        let _ = u32::unpack_stream_cursor::<false>(
            bit_width,
            slice,
            offset + done,
            &mut cursor,
            chunk_len,
        );
        let keys = cursor.into_init_exact();
        gather.gather(table, keys, out)?;
        done += chunk_len;
    }
    Ok(())
}

#[inline(never)]
fn gather_unit<U: Pod>(
    dict: &[U],
    allow_lut: bool,
    indices: &[u32],
    out: &mut InitCursor<'_, U>,
) -> Result<()> {
    let table = GatherTable::new(dict);
    if matches!(size_of::<U>(), 1 | 2 | 4 | 8) && allow_lut {
        let prepared = prepare_lut_unit(dict, true);
        table.gather_lut_or_scalar(indices, &prepared, false, out)
    } else {
        table.gather_checked(indices, out)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn decode_spaced_u128_zero(
    indices: &mut BoundHybrid<'_>,
    dict: &[u128],
    validity: &BitSlice<'_>,
    out: &mut InitCursor<'_, u128>,
) -> Result<()> {
    let table = GatherTable::new(dict);
    let len = validity.len();
    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part);
        let count = part.valid_count();
        let _ = indices.decode_u32_slice_max(&mut block[..count])?;
        table.gather_spaced_u128_zero(&block[..count], &part, out)?;
        at += part.len();
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn decode_spaced_bytes16_zero(
    indices: &mut BoundHybrid<'_>,
    dict: &[[u8; 16]],
    validity: &BitSlice<'_>,
    out: &mut InitCursor<'_, [u8; 16]>,
) -> Result<()> {
    let table = GatherTable::new(dict);
    let len = validity.len();
    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part);
        let count = part.valid_count();
        let _ = indices.decode_u32_slice_max(&mut block[..count])?;
        table.gather_spaced_bytes16_zero(&block[..count], &part, out)?;
        at += part.len();
    }
    Ok(())
}

#[inline(never)]
fn decode_spaced_unit<U: Pod + Default>(
    indices: &mut BoundHybrid<'_>,
    dict: &[U],
    validity: &BitSlice<'_>,
    default: U,
    use_vec_scatter: bool,
    out: &mut InitCursor<'_, U>,
) -> Result<()> {
    let len = validity.len();
    #[cfg(target_arch = "x86_64")]
    if matches!(size_of::<U>(), 4 | 8) && use_vec_scatter {
        let mut buf = [const { MaybeUninit::<U>::uninit() }; SPACED_BLOCK];
        let mut at = 0;
        while at < len {
            let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
            let part = exact_mask(&part);
            let count = part.valid_count();
            let mut dense = InitCursor::new(&mut buf[..count]);
            decode_to_unit(indices, dict, false, &mut dense, count)?;
            crate::spread::scatter_dense_cursor(&part, out, U::as_pod_bytes(dense.as_slice()));
            at += part.len();
        }
        return Ok(());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_vec_scatter;

    let table = GatherTable::new(dict);
    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part);
        let count = part.valid_count();
        let _ = indices.decode_u32_slice_max(&mut block[..count])?;
        table.gather_spaced(&block[..count], &part, default, out)?;
        at += part.len();
    }
    Ok(())
}

/// Non-generic width dispatcher for [`gather`], compiled once inside `par1-kernel`.
#[inline(never)]
fn gather_width(
    width: usize,
    dict_bytes: &[u8],
    allow_lut: bool,
    indices: &[u32],
    out: &mut InitCursor<'_, u8>,
) -> Result<()> {
    macro_rules! go {
        ($w:literal) => {{
            let (dict, _) = dict_bytes.as_chunks::<$w>();
            out.write_unaligned_pod::<[u8; $w], _>(|dst| {
                gather_unit(dict, allow_lut && $w <= 8, indices, dst)
            })
        }};
    }
    match width {
        1 => {
            out.write_unaligned_pod::<u8, _>(|dst| gather_unit(dict_bytes, allow_lut, indices, dst))
        }
        2 => go!(2),
        4 => go!(4),
        8 => go!(8),
        12 => go!(12),
        16 => go!(16),
        32 => go!(32),
        _ => unreachable!("unsupported erased width {width}"),
    }
}

/// Non-generic width dispatcher for [`gather_spaced`], compiled once inside `par1-kernel`.
#[inline(never)]
fn gather_spaced_width(
    width: usize,
    dict_bytes: &[u8],
    indices: &[u32],
    validity: &BitSlice<'_>,
    default_bytes: &[u8],
    out: &mut InitCursor<'_, u8>,
) -> Result<()> {
    macro_rules! go {
        ($w:literal) => {{
            let (dict, _) = dict_bytes.as_chunks::<$w>();
            let default: [u8; $w] = default_bytes.try_into().unwrap();
            out.write_unaligned_pod::<[u8; $w], _>(|dst| {
                GatherTable::new(dict).gather_spaced(indices, validity, default, dst)
            })
        }};
    }
    match width {
        1 => out.write_unaligned_pod::<u8, _>(|dst| {
            GatherTable::new(dict_bytes).gather_spaced(indices, validity, default_bytes[0], dst)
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

/// Non-generic width dispatcher for [`decode_dict`], compiled once inside `par1-kernel`.
#[inline(never)]
fn decode_width(
    width: usize,
    indices: &mut BoundHybrid<'_>,
    dict_bytes: &[u8],
    allow_lut: bool,
    out: &mut InitCursor<'_, u8>,
    n: usize,
) -> Result<()> {
    macro_rules! go {
        ($w:literal) => {{
            let (dict, _) = dict_bytes.as_chunks::<$w>();
            out.write_unaligned_pod::<[u8; $w], _>(|dst| {
                decode_to_unit(indices, dict, allow_lut && $w <= 8, dst, n)
            })
        }};
    }
    match width {
        1 => out.write_unaligned_pod::<u8, _>(|dst| {
            decode_to_unit(indices, dict_bytes, allow_lut, dst, n)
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

/// Non-generic width dispatcher for [`decode_dict_spaced`], compiled once inside `par1-kernel`.
#[inline(never)]
fn decode_spaced_width(
    width: usize,
    indices: &mut BoundHybrid<'_>,
    dict_bytes: &[u8],
    validity: &BitSlice<'_>,
    default_bytes: &[u8],
    use_vec_scatter: bool,
    out: &mut InitCursor<'_, u8>,
) -> Result<()> {
    macro_rules! go {
        ($w:literal) => {{
            let (dict, _) = dict_bytes.as_chunks::<$w>();
            let default: [u8; $w] = default_bytes.try_into().unwrap();
            out.write_unaligned_pod::<[u8; $w], _>(|dst| {
                decode_spaced_unit(indices, dict, validity, default, use_vec_scatter, dst)
            })
        }};
    }
    match width {
        1 => out.write_unaligned_pod::<u8, _>(|dst| {
            decode_spaced_unit(indices, dict_bytes, validity, default_bytes[0], false, dst)
        }),
        2 => go!(2),
        4 => go!(4),
        8 => go!(8),
        12 => go!(12),
        16 => {
            let (dict, _) = dict_bytes.as_chunks::<16>();
            let default: [u8; 16] = default_bytes.try_into().unwrap();
            out.write_unaligned_pod::<[u8; 16], _>(|dst| {
                #[cfg(target_arch = "x86_64")]
                if default == [0u8; 16] {
                    return decode_spaced_bytes16_zero(indices, dict, validity, dst);
                }
                decode_spaced_unit(indices, dict, validity, default, false, dst)
            })
        }
        32 => go!(32),
        _ => unreachable!("unsupported erased width {width}"),
    }
}

#[cold]
#[inline(never)]
fn decode_fallback<T: Copy>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    out: &mut InitCursor<'_, T>,
    n: usize,
) -> Result<()> {
    let table = GatherTable::new(dict);
    let mut block = [0u32; BLOCK];
    let mut left = n;
    while left > 0 {
        let step = left.min(BLOCK);
        let _ = indices.decode_u32_slice_max(&mut block[..step])?;
        table.gather_checked(&block[..step], out)?;
        left -= step;
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn decode_spaced_fallback<T: Copy + Default>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    validity: &BitSlice<'_>,
    out: &mut InitCursor<'_, T>,
) -> Result<()> {
    let table = GatherTable::new(dict);
    let len = validity.len();
    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part);
        let count = part.valid_count();
        let _ = indices.decode_u32_slice_max(&mut block[..count])?;
        table.gather_spaced(&block[..count], &part, T::default(), out)?;
        at += part.len();
    }
    Ok(())
}

/// Appends `dict[i]` for each index `i` of `indices` to `out`.
pub fn gather<T: Pod>(dict: &[T], indices: &[u32], out: &mut Vec<T>) -> Result<()> {
    let n = indices.len();
    try_extend_with(out, n, |cursor| {
        macro_rules! aligned {
            ($u:ty) => {{
                let d = <$u>::try_from_pod_bytes(T::as_pod_bytes(dict))
                    .expect("aligned Pod slice matches scalar layout");
                cursor.as_pod_cursor::<$u, _>(|dst| {
                    gather_unit(d, is_lut_width::<$u>(), indices, dst)
                })
            }};
        }
        match (size_of::<T>(), align_of::<T>()) {
            (1, _) => aligned!(u8),
            (2, a) if a >= align_of::<u16>() => aligned!(u16),
            (4, a) if a >= align_of::<u32>() => aligned!(u32),
            (8, a) if a >= align_of::<u64>() => aligned!(u64),
            (16, a) if a >= align_of::<u128>() => aligned!(u128),
            _ if is_erased_width::<T>() => cursor.as_pod_bytes_cursor(|bytes| {
                gather_width(
                    size_of::<T>(),
                    T::as_pod_bytes(dict),
                    is_lut_width::<T>(),
                    indices,
                    bytes,
                )
            }),
            _ => GatherTable::new(dict).gather_checked(indices, cursor),
        }
    })
}

/// Appends one value per slot of `validity` to `out`: `dict[i]` for the next
/// index `i` of `indices` at a valid slot, and `T::default()` at a null slot.
///
/// Returns an error unless `indices` has one index per valid slot, each
/// below `dict.len()`.
pub fn gather_spaced<T: Pod + Default>(
    dict: &[T],
    indices: &[u32],
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    let len = validity.len();
    try_extend_with(out, len, |cursor| {
        let default = T::default();
        let default_bytes = T::as_pod_bytes(std::slice::from_ref(&default));
        macro_rules! aligned {
            ($u:ty) => {{
                let d = <$u>::try_from_pod_bytes(T::as_pod_bytes(dict))
                    .expect("aligned Pod slice matches scalar layout");
                let def = <$u>::read_pod_unaligned(default_bytes);
                cursor.as_pod_cursor::<$u, _>(|dst| {
                    GatherTable::new(d).gather_spaced(indices, validity, def, dst)
                })
            }};
        }
        match (size_of::<T>(), align_of::<T>()) {
            (1, _) => aligned!(u8),
            (2, a) if a >= align_of::<u16>() => aligned!(u16),
            (4, a) if a >= align_of::<u32>() => aligned!(u32),
            (8, a) if a >= align_of::<u64>() => aligned!(u64),
            (16, a) if a >= align_of::<u128>() => aligned!(u128),
            _ if is_erased_width::<T>() => cursor.as_pod_bytes_cursor(|bytes| {
                gather_spaced_width(
                    size_of::<T>(),
                    T::as_pod_bytes(dict),
                    indices,
                    validity,
                    default_bytes,
                    bytes,
                )
            }),
            _ => GatherTable::new(dict).gather_spaced(indices, validity, default, cursor),
        }
    })
}

/// Appends the values that the next `n` indices of `indices` select from
/// `dict` to `out`.
pub fn decode_dict<T: Pod>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    n: usize,
    out: &mut Vec<T>,
) -> Result<()> {
    try_extend_with(out, n, |cursor| {
        macro_rules! aligned {
            ($u:ty) => {{
                let d = <$u>::try_from_pod_bytes(T::as_pod_bytes(dict))
                    .expect("aligned Pod slice matches scalar layout");
                cursor.as_pod_cursor::<$u, _>(|dst| {
                    decode_to_unit(indices, d, is_lut_width::<$u>(), dst, n)
                })
            }};
        }
        match (size_of::<T>(), align_of::<T>()) {
            (1, _) => aligned!(u8),
            (2, a) if a >= align_of::<u16>() => aligned!(u16),
            (4, a) if a >= align_of::<u32>() => aligned!(u32),
            (8, a) if a >= align_of::<u64>() => aligned!(u64),
            (16, a) if a >= align_of::<u128>() => aligned!(u128),
            _ if is_erased_width::<T>() => cursor.as_pod_bytes_cursor(|bytes| {
                decode_width(
                    size_of::<T>(),
                    indices,
                    T::as_pod_bytes(dict),
                    is_lut_width::<T>(),
                    bytes,
                    n,
                )
            }),
            _ => decode_fallback(indices, dict, cursor, n),
        }
    })
}

/// Appends one value per slot of `validity` to `out`: the value of `dict` that
/// the next index of `indices` selects at a valid slot, and `T::default()` at
/// a null slot.
pub fn decode_dict_spaced<T: Pod + Default>(
    indices: &mut BoundHybrid<'_>,
    dict: &[T],
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    let len = validity.len();
    try_extend_with(out, len, |cursor| {
        let default = T::default();
        let default_bytes = T::as_pod_bytes(std::slice::from_ref(&default));
        #[cfg(target_arch = "x86_64")]
        let use_vec_scatter =
            align_of::<T>() >= size_of::<T>() && crate::spread::spreads_vectors::<T>();
        #[cfg(not(target_arch = "x86_64"))]
        let use_vec_scatter = false;
        macro_rules! aligned {
            ($u:ty, $vec_scatter:expr) => {{
                let d = <$u>::try_from_pod_bytes(T::as_pod_bytes(dict))
                    .expect("aligned Pod slice matches scalar layout");
                let def = <$u>::read_pod_unaligned(default_bytes);
                cursor.as_pod_cursor::<$u, _>(|dst| {
                    decode_spaced_unit(indices, d, validity, def, $vec_scatter, dst)
                })
            }};
        }
        match (size_of::<T>(), align_of::<T>()) {
            (1, _) => aligned!(u8, false),
            (2, a) if a >= align_of::<u16>() => aligned!(u16, false),
            (4, a) if a >= align_of::<u32>() => aligned!(u32, use_vec_scatter),
            (8, a) if a >= align_of::<u64>() => aligned!(u64, use_vec_scatter),
            (16, a) if a >= align_of::<u128>() => {
                let d = u128::try_from_pod_bytes(T::as_pod_bytes(dict))
                    .expect("aligned Pod slice matches scalar layout");
                let def = u128::read_pod_unaligned(default_bytes);
                cursor.as_pod_cursor::<u128, _>(|dst| {
                    #[cfg(target_arch = "x86_64")]
                    if def == 0 {
                        return decode_spaced_u128_zero(indices, d, validity, dst);
                    }
                    decode_spaced_unit(indices, d, validity, def, false, dst)
                })
            }
            _ if is_erased_width::<T>() => cursor.as_pod_bytes_cursor(|bytes| {
                decode_spaced_width(
                    size_of::<T>(),
                    indices,
                    T::as_pod_bytes(dict),
                    validity,
                    default_bytes,
                    use_vec_scatter,
                    bytes,
                )
            }),
            _ => decode_spaced_fallback(indices, dict, validity, cursor),
        }
    })
}

/// Appends the values that the next `n` indices of `indices` select from
/// `dict`, the values of `width` bytes of a `FIXED_LEN_BYTE_ARRAY` dictionary
/// back to back, to `out`, the values buffer of a `FixedSizeBinary` array.
///
/// The usual widths (1, 2, 4, 8, 12, 16 and 32 bytes) share the fixed-width
/// kernels, the others decode a block of indices at a time. Returns an error
/// if `width` is 0.
pub fn decode_dict_fixed(
    indices: &mut BoundHybrid<'_>,
    dict: &[u8],
    width: usize,
    n: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    match width {
        0 => Err(ParquetError::invalid_input("fixed-size values of 0 bytes")),
        1 | 2 | 4 | 8 | 12 | 16 | 32 => {
            let bytes = n
                .checked_mul(width)
                .ok_or_else(|| size_overflow(n, width))?;
            try_extend_with(out, bytes, |cursor| {
                decode_width(
                    width,
                    indices,
                    dict,
                    matches!(width, 1 | 2 | 4 | 8),
                    cursor,
                    n,
                )
            })
        }
        w => {
            let entries = dict.len() / w;
            let bytes = n.checked_mul(w).ok_or_else(|| size_overflow(n, w))?;
            reserve(out, bytes)?;
            let len = out.len();
            let mut block = [0u32; BLOCK];
            let mut left = n;
            while left > 0 {
                let step = left.min(BLOCK);
                let keys = &mut block[..step];
                if let Err(e) = indices
                    .decode_u32_slice_max(keys)
                    .and_then(|_| check_max(max_index(keys), entries))
                {
                    out.truncate(len);
                    return Err(e);
                }
                for &i in keys.iter() {
                    let at = i as usize * w;
                    out.extend_from_slice(&dict[at..at + w]);
                }
                left -= step;
            }
            Ok(())
        }
    }
}

impl ViewDictionary {
    /// Decodes `n` PLAIN byte-array dictionary entries from `page` directly
    /// into a validated [`ViewDictionary`] without a second validation pass.
    ///
    /// Retains `page` in [`Self::buffers`] only when at least one entry exceeds
    /// the 12-byte inline limit.
    pub fn from_plain_buffer(page: IrBuf<u8>, n: usize, utf8: bool) -> Result<Self> {
        crate::plain::decode_bytes::decode_view_dictionary(page, n, utf8)
    }
}

/// Checks whether shifting long views of `dict` by `shift` fits in `u32` and
/// returns `true` when views actually need shifting.
#[inline]
fn check_view_shift(dict: &ViewDictionary, shift: u32) -> Result<bool> {
    if shift == 0 || dict.buffers().is_empty() {
        return Ok(false);
    }
    if dict.buffers().len() as u64 + u64::from(shift) > 1 << 32 {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "buffer index of a dictionary view plus {shift} overflows u32"
        )));
    }
    Ok(true)
}

/// Adds `shift` to the buffer index of every non-inline (`len > 12`) view in
/// `views`. Null views (`0u128`) have `len == 0` and stay untouched.
fn shift_views(views: &mut [u128], shift: u32) {
    let delta = u128::from(shift) << 64;
    for v in views {
        let x = *v;
        if x as u32 > 12 {
            // Caller verified via `check_view_shift` that `buf_idx + shift < 2^32`.
            *v = x + delta;
        }
    }
}

/// Appends the views `dict[i]` for each index `i` of `indices` to `out`,
/// adding `shift` to the buffer index of each view that is not inline.
pub fn gather_views(
    dict: &ViewDictionary,
    indices: &[u32],
    shift: u32,
    out: &mut Vec<u128>,
) -> Result<()> {
    let needs_shift = check_view_shift(dict, shift)?;
    let start = out.len();
    gather(dict.views(), indices, out)?;
    if needs_shift {
        shift_views(&mut out[start..], shift);
    }
    Ok(())
}

/// Appends the views of `dict` that the next `n` indices of `indices` select
/// to `out`, their buffer indices shifted as in [`gather_views`].
pub fn decode_dict_views(
    indices: &mut BoundHybrid<'_>,
    dict: &ViewDictionary,
    shift: u32,
    n: usize,
    out: &mut Vec<u128>,
) -> Result<()> {
    let needs_shift = check_view_shift(dict, shift)?;
    if !needs_shift {
        return decode_dict(indices, dict.views(), n, out);
    }
    reserve(out, n)?;
    let orig = out.len();
    let mut left = n;
    while left > 0 {
        let step = left.min(SHIFT_CHUNK);
        let cur = out.len();
        if let Err(e) = decode_dict(indices, dict.views(), step, out) {
            out.truncate(orig);
            return Err(e);
        }
        shift_views(&mut out[cur..cur + step], shift);
        left -= step;
    }
    Ok(())
}

/// Appends one view per slot of `validity` to `out`: the view of `dict` that
/// the next index of `indices` selects, shifted as in [`gather_views`], at a
/// valid slot, and the empty view at a null slot.
pub fn decode_dict_views_spaced(
    indices: &mut BoundHybrid<'_>,
    dict: &ViewDictionary,
    shift: u32,
    validity: &BitSlice<'_>,
    out: &mut Vec<u128>,
) -> Result<()> {
    let needs_shift = check_view_shift(dict, shift)?;
    let start = out.len();
    decode_dict_spaced(indices, dict.views(), validity, out)?;
    if needs_shift {
        shift_views(&mut out[start..], shift);
    }
    Ok(())
}

/// Appends the views of `dict` (shifted as in [`gather_views`]) for each
/// position in `0..len` whose bit is set in `mask_words` starting at
/// `mask_bit_offset` (LSB-first), consuming `len` dense indices from `indices`
/// and returning the number of views appended.
pub fn select_dict_views_dense(
    indices: &mut BoundHybrid<'_>,
    dict: &ViewDictionary,
    shift: u32,
    mask_words: &[u64],
    mask_bit_offset: usize,
    len: usize,
    out: &mut Vec<u128>,
) -> Result<usize> {
    let mask = WordMask::try_new(mask_words, mask_bit_offset, len)?;
    select_dict_views_dense_mask(indices, dict, shift, mask, out)
}

/// Appends the views of `dict` (shifted as in [`gather_views`]) for each
/// position whose bit is set in `mask` (LSB-first), consuming `mask.len()`
/// dense indices from `indices` and returning the number of views appended.
pub fn select_dict_views_dense_mask(
    indices: &mut BoundHybrid<'_>,
    dict: &ViewDictionary,
    shift: u32,
    mask: WordMask<'_>,
    out: &mut Vec<u128>,
) -> Result<usize> {
    let needs_shift = check_view_shift(dict, shift)?;
    let start = out.len();
    let selected = select::select_slice(indices, dict.views(), mask, out)?;
    if needs_shift && selected > 0 {
        shift_views(&mut out[start..start + selected], shift);
    }
    Ok(selected)
}

struct ViewNarrowSink<'a, 'b, const W: usize, const N: usize> {
    sink: &'a mut DictViewSink<'b>,
}

impl<const W: usize, const N: usize> NarrowSink<'_> for ViewNarrowSink<'_, '_, W, N> {
    #[inline(always)]
    fn rle(&mut self, value: u32, len: usize) -> Result<()> {
        self.sink.push_repeated(value, len)
    }

    #[inline(always)]
    fn packed_aligned(&mut self, data: BitPackedSlice<'_>, len: usize) -> Result<()> {
        self.sink.gather_narrow::<W, N>(data, 0, len)
    }

    #[inline(never)]
    fn packed(&mut self, data: BitPackedSlice<'_>, offset: usize, len: usize) -> Result<()> {
        self.sink.gather_narrow::<W, N>(data, offset, len)
    }
}

#[inline(never)]
fn decode_views_to_sink(
    indices: &mut BoundHybrid<'_>,
    sink: &mut DictViewSink<'_>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    sink.reserve(n)?;
    let bit_width = indices.bit_width();
    if (1..=8).contains(&bit_width) {
        with_narrow_width!(
            bit_width,
            (W, N) => {
                let mut narrow = ViewNarrowSink::<W, N> { sink };
                let complete = indices.drive_narrow_runs::<W>(n, &mut narrow)?;
                if !complete {
                    return Err(eof(n));
                }
                return Ok(());
            },
            _ => unreachable!()
        );
    }
    let mut block = [const { MaybeUninit::<u32>::uninit() }; BLOCK];
    let complete = indices.for_each_run(n, |run| {
        let k = run.len();
        match run {
            Run::Rle { value, .. } => sink.push_repeated(value, k),
            Run::BitPacked { data, offset, .. } => {
                let mut done = 0;
                while done < k {
                    let step = (k - done).min(BLOCK);
                    let mut cursor = InitCursor::new(&mut block[..step]);
                    let _ = u32::unpack_stream_cursor::<false>(
                        bit_width,
                        data,
                        offset + done,
                        &mut cursor,
                        step,
                    );
                    sink.gather_keys(cursor.into_init_exact(), false)?;
                    done += step;
                }
                Ok(())
            }
        }
    })?;
    if !complete {
        return Err(eof(n));
    }
    Ok(())
}

#[inline(never)]
fn decode_views_spaced_to_sink(
    indices: &mut BoundHybrid<'_>,
    sink: &mut DictViewSink<'_>,
    validity: &BitSlice<'_>,
) -> Result<()> {
    let len = validity.len();
    if len == 0 {
        return Ok(());
    }
    sink.reserve(len)?;
    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part);
        let count = part.valid_count();
        let _ = indices.decode_u32_slice_max(&mut block[..count])?;
        sink.gather_spaced(&block[..count], &part)?;
        at += part.len();
    }
    Ok(())
}

/// Decodes `n` dictionary-encoded views directly into a sealed [`ViewSink`],
/// returning the base slot index assigned to `dict`'s backing buffers.
pub fn decode_dict_views_into(
    indices: &mut BoundHybrid<'_>,
    dict: &ViewDictionary,
    n: usize,
    cached_base: Option<u32>,
    sink: &mut ViewSink,
) -> Result<u32> {
    let ((), base) =
        sink.with_dict_sink(dict, cached_base, |s| decode_views_to_sink(indices, s, n))?;
    Ok(base)
}

/// Decodes dictionary-encoded views spaced across `validity` directly into a
/// sealed [`ViewSink`], returning the base slot index assigned to `dict`.
pub fn decode_dict_views_spaced_into(
    indices: &mut BoundHybrid<'_>,
    dict: &ViewDictionary,
    validity: &BitSlice<'_>,
    cached_base: Option<u32>,
    sink: &mut ViewSink,
) -> Result<u32> {
    let ((), base) = sink.with_dict_sink(dict, cached_base, |s| {
        decode_views_spaced_to_sink(indices, s, validity)
    })?;
    Ok(base)
}

/// Selectively decodes dictionary-encoded views matching `mask` directly into
/// a sealed [`ViewSink`], returning `(emitted_count, base_slot)`.
pub fn select_dict_views_dense_mask_into(
    indices: &mut BoundHybrid<'_>,
    dict: &ViewDictionary,
    mask: WordMask<'_>,
    cached_base: Option<u32>,
    sink: &mut ViewSink,
) -> Result<(usize, u32)> {
    sink.with_dict_sink(dict, cached_base, |s| {
        select::select_views_to_sink(indices, s, mask)
    })
}
