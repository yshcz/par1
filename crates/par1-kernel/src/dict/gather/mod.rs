//! Dictionary gather: resolving data-page dictionary indices into column
//! values under the [decoding contract](crate#decoding-contract).
//!
//! A Parquet dictionary-encoded column stores unique values once in a
//! dictionary page and encodes each data page as a stream of `u32` indices
//! (RLE / bit-packed via [`HybridDecoder`]). This module turns those indices
//! back into materialized column buffers across three dictionary layouts:
//!
//! - **Fixed-width primitives** (`&[T]`): erased by scalar byte width
//!   (`u8`, `u16`, `u32`, `u64`, `[u8; 12]`, `u128`, `[u128; 2]`) inside
//!   `par1-kernel` for padding-free types so semantic aliases share compiled
//!   kernels without sacrificing register-wide branchless codegen, using
//!   in-register SIMD shuffle tables (`lut`: AVX2 `vpshufb`/`vpermd`, NEON
//!   `vqtbl*`) for small dictionaries and fused narrow unpack-and-gather for
//!   `W = 1..=8`.
//! - **Offset byte arrays** ([`OffsetDictionary`]): validated once at
//!   dictionary load time; gathers copy bytes into `(offsets, values)` buffers
//!   and stop at a caller-supplied byte limit so batches stay bounded.
//! - **View byte arrays** ([`ViewDictionary`]): holds prebuilt 16-byte Arrow
//!   views pointing into dictionary buffers, sharing the `u128` gather kernel
//!   and applying any non-zero buffer-index shift in an L1-hot pass.
//!
//! Every entry point comes in two input shapes — fused directly over a
//! [`HybridDecoder`] (`decode_dict*`, plus `select_dict_*` in `select` for
//! bitmask-selected rows) or over a pre-unpacked `&[u32]` slice (`gather*`).
//!
//! To keep inner loops branch- and bounds-check-free without losing safety:
//! - RLE runs validate the single repeated index once, then fill.
//! - Bit-packed runs unpack a 256-index block while tracking its maximum key,
//!   check `max < dict.len()` once per block, and then gather unchecked.
//! - Because a tiny RLE run can encode up to `2^31 - 1` rows, callers must
//!   bound requested counts and validity lengths by their batch size.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::WordMask;
use par1_ir::buffer::IrBuf;
use par1_ir::{BitSlice, Pod};

use crate::bitpack::{BitPackedSlice, Lane, read_u64_le, with_bit_width};
use crate::buffers::{is_erased_aligned, is_erased_width, reserve};
use crate::rle::{HybridDecoder, NarrowRun, Run};
use crate::spread::{checked_dense, exact_mask, scatter, scatter_with_default};

mod bytes;
mod lut;
mod select;
#[cfg(test)]
mod tests;

pub use bytes::{OffsetDictionary, decode_dict_bytes, gather_bytes};
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
pub(super) use lut::pack_16_u32_to_u8;
pub use select::{select_dict_dense, select_dict_dense_mask};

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
fn out_of_range(index: u32, len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "dictionary index {index} out of a dictionary of {len} values"
    ))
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

/// Returns an error unless `max`, the largest of some indices, is below `len`.
#[inline(always)]
fn check_max(max: u32, len: usize) -> Result<()> {
    if max as usize >= len {
        return Err(out_of_range(max, len));
    }
    Ok(())
}

/// The largest of `indices`, 0 if there are none.
#[inline]
fn max_index(indices: &[u32]) -> u32 {
    // A fold without a branch, which vectorizes, unlike `Iterator::max`
    indices.iter().fold(0, |m, &i| m.max(i))
}

/// Returns an error unless every index of `indices` is below `len`.
#[inline]
fn check_indices(indices: &[u32], len: usize) -> Result<()> {
    if indices.is_empty() {
        return Ok(());
    }
    check_max(max_index(indices), len)
}

/// Borrowed slice of dictionary indices verified strictly below `dict_len`.
#[derive(Clone, Copy)]
struct CheckedKeys<'a> {
    keys: &'a [u32],
    dict_len: usize,
}

impl<'a> CheckedKeys<'a> {
    /// Checks that every index in `keys` is strictly below `dict_len`.
    #[inline(always)]
    fn try_new(keys: &'a [u32], dict_len: usize) -> Result<Self> {
        check_indices(keys, dict_len)?;
        Ok(Self { keys, dict_len })
    }

    /// Decodes the next `block.len()` indices from `indices` into `block`,
    /// verifying that every decoded index is strictly below `dict_len`.
    #[inline(never)]
    fn decode_block(
        indices: &mut HybridDecoder<'_>,
        dict_len: usize,
        block: &'a mut [u32],
    ) -> Result<Self> {
        let max = indices.decode_u32_slice_max(block)?;
        // The maximum of no index is 0, which an empty dictionary does not hold.
        if !block.is_empty() {
            check_max(max, dict_len)?;
        }
        Ok(Self {
            keys: block,
            dict_len,
        })
    }

    /// Unpacks `slot.len()` bit-packed indices into `slot`, verifying
    /// `max < dict_len` when `CHECK_MAX` is `true` (or `(1 << bit_width) <= dict_len`
    /// when `CHECK_MAX` is `false`), and returns the verified slice witness.
    #[inline(always)]
    fn unpack_block<const CHECK_MAX: bool>(
        bit_width: u8,
        slice: BitPackedSlice<'_>,
        offset: usize,
        dict_len: usize,
        slot: &'a mut [MaybeUninit<u32>],
    ) -> Result<Self> {
        if !CHECK_MAX {
            assert!(bit_width < 32 && (1usize << bit_width) <= dict_len);
        }
        let max = u32::unpack_stream_uninit::<CHECK_MAX>(bit_width, slice, offset, slot);
        if CHECK_MAX && !slot.is_empty() {
            check_max(max, dict_len)?;
        }
        // SAFETY: [local] `unpack_stream_uninit` initialized all `slot.len()`
        // entries, and either `max < dict_len` or `(1 << bit_width) <= dict_len`
        // was verified above.
        #[expect(unsafe_code)]
        let keys = unsafe { std::slice::from_raw_parts(slot.as_ptr().cast::<u32>(), slot.len()) };
        Ok(Self { keys, dict_len })
    }

    #[inline(always)]
    fn as_slice(self) -> &'a [u32] {
        self.keys
    }

    #[inline(always)]
    fn len(self) -> usize {
        self.keys.len()
    }

    #[inline(always)]
    fn dict_len(self) -> usize {
        self.dict_len
    }

    #[inline(always)]
    fn slice_from(self, start: usize) -> Self {
        Self {
            keys: &self.keys[start..],
            dict_len: self.dict_len,
        }
    }
}

/// Reads `dict[i]` unaligned after checking `i < dict_len`.
///
/// # Safety
///
/// `dict` must be readable for `dict_len` initialized unaligned `U` elements.
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn get_unit<U: Copy>(dict: *const U, dict_len: usize, i: u32) -> Result<U> {
    check_max(i, dict_len)?;
    // SAFETY: [local] `i < dict_len`.
    Ok(unsafe { dict.add(i as usize).read_unaligned() })
}

#[inline(always)]
#[expect(unsafe_code)]
unsafe fn fill_unit<U: Copy>(dst: *mut U, count: usize, value: U) {
    // SAFETY: [caller] caller guarantees `dst` is writable for `count` unaligned `U` values.
    unsafe {
        if size_of::<U>() == 8 {
            if count >= 4 {
                let quad = [value; 4];
                let mut i = 0;
                while i + 4 < count {
                    dst.add(i).cast::<[U; 4]>().write_unaligned(quad);
                    i += 4;
                }
                dst.add(count - 4).cast::<[U; 4]>().write_unaligned(quad);
            } else if count >= 2 {
                dst.write_unaligned(value);
                dst.add(1).write_unaligned(value);
                dst.add(count - 1).write_unaligned(value);
            } else if count == 1 {
                dst.write_unaligned(value);
            }
            return;
        }
        if size_of::<U>() == 4 {
            if count >= 8 {
                let oct = [value; 8];
                let mut i = 0;
                while i + 8 < count {
                    dst.add(i).cast::<[U; 8]>().write_unaligned(oct);
                    i += 8;
                }
                dst.add(count - 8).cast::<[U; 8]>().write_unaligned(oct);
            } else if count >= 4 {
                let quad = [value; 4];
                dst.cast::<[U; 4]>().write_unaligned(quad);
                dst.add(count - 4).cast::<[U; 4]>().write_unaligned(quad);
            } else if count >= 2 {
                dst.write_unaligned(value);
                dst.add(1).write_unaligned(value);
                dst.add(count - 1).write_unaligned(value);
            } else if count == 1 {
                dst.write_unaligned(value);
            }
            return;
        }
        if size_of::<U>() == 16 {
            if count >= 2 {
                let pair = [value; 2];
                let mut i = 0;
                while i + 2 < count {
                    dst.add(i).cast::<[U; 2]>().write_unaligned(pair);
                    i += 2;
                }
                dst.add(count - 2).cast::<[U; 2]>().write_unaligned(pair);
            } else if count == 1 {
                dst.write_unaligned(value);
            }
            return;
        }
        for i in 0..count {
            dst.add(i).write_unaligned(value);
        }
    }
}

#[inline(never)]
#[expect(unsafe_code)]
unsafe fn gather_scalar_aligned<U: Copy>(dict: &[U], indices: &[u32], dst: &mut [MaybeUninit<U>]) {
    debug_assert_eq!(indices.len(), dst.len());
    for (d, &i) in dst.iter_mut().zip(indices) {
        // SAFETY: [caller] caller guarantees every index in `indices` is strictly below `dict.len()`.
        d.write(unsafe { *dict.get_unchecked(i as usize) });
    }
}

#[cold]
#[inline(never)]
#[expect(unsafe_code)]
unsafe fn gather_scalar_unaligned<U: Copy>(dict: *const U, indices: &[u32], dst: *mut U) {
    for (idx, &k) in indices.iter().enumerate() {
        // SAFETY: [caller] caller guarantees `k < dict_len` and `dst` is writable for `indices.len()` values.
        unsafe {
            dst.add(idx)
                .write_unaligned(dict.add(k as usize).read_unaligned());
        }
    }
}

#[inline(always)]
#[expect(unsafe_code)]
unsafe fn gather_scalar_unit<U: Copy>(
    dict: *const U,
    dict_len: usize,
    indices: &[u32],
    dst: *mut U,
    aligned: bool,
) {
    if align_of::<U>() == 1 || aligned {
        debug_assert!(dict.is_aligned() && dst.is_aligned());
        // SAFETY: [caller] caller guarantees `dict` and `dst` are non-null, aligned to `U`
        // (or `align_of::<U>() == 1`), disjoint, initialized for `dict_len` /
        // writable for `indices.len()` elements, and all indices are `< dict_len`.
        unsafe {
            gather_scalar_aligned(
                std::slice::from_raw_parts(dict, dict_len),
                indices,
                std::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<U>>(), indices.len()),
            );
        }
        return;
    }
    // SAFETY: [caller] forwarded from caller.
    unsafe { gather_scalar_unaligned(dict, indices, dst) };
}

#[inline(always)]
#[expect(unsafe_code)]
unsafe fn prepare_lut_unit<U: Copy>(
    dict: *const U,
    dict_len: usize,
    allow_lut: bool,
) -> lut::PreparedLut {
    if !matches!(size_of::<U>(), 1 | 2 | 4 | 8) || !allow_lut || dict_len == 0 {
        return lut::PreparedLut::none();
    }
    // SAFETY: [local] `allow_lut` is only set for padding-free initialized elements.
    let bytes = unsafe { std::slice::from_raw_parts(dict.cast::<u8>(), dict_len * size_of::<U>()) };
    lut::PreparedLut::prepare_bytes(bytes, size_of::<U>(), dict_len)
}

/// Block gather strategy parameterized for [`decode_to_with`]: [`ScalarGather`]
/// (ZST, zero LUT code) or [`LutGather`] (`W = 1..=6` in-register SIMD LUT).
trait BlockGather<U: Copy> {
    /// Writes `dict[i]` for each index `i` of `keys` to `dst`.
    ///
    /// # Safety
    ///
    /// `dict` is readable for `keys.dict_len()` initialized unaligned `U`
    /// elements, and `dst` is writable for `keys.len()` unaligned `U` elements.
    #[expect(unsafe_code)]
    unsafe fn gather(&self, dict: *const U, keys: CheckedKeys<'_>, dst: *mut U);
}

struct ScalarGather {
    aligned: bool,
}

impl<U: Copy> BlockGather<U> for ScalarGather {
    #[inline(always)]
    #[expect(unsafe_code)]
    unsafe fn gather(&self, dict: *const U, keys: CheckedKeys<'_>, dst: *mut U) {
        // SAFETY: [caller] `CheckedKeys` guarantees every index is `< keys.dict_len()`.
        unsafe { gather_scalar_unit(dict, keys.dict_len(), keys.as_slice(), dst, self.aligned) };
    }
}

struct LutGather<'a> {
    lut: &'a lut::PreparedLut,
    aligned: bool,
}

impl<U: Copy> BlockGather<U> for LutGather<'_> {
    #[inline(always)]
    #[expect(unsafe_code)]
    unsafe fn gather(&self, dict: *const U, keys: CheckedKeys<'_>, dst: *mut U) {
        // SAFETY: [caller] `dst` is writable for `keys.len() * size_of::<U>()` bytes.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.cast::<MaybeUninit<u8>>(),
                keys.len() * size_of::<U>(),
            )
        };
        let done = lut::gather_prepared_bytes(self.lut, size_of::<U>(), keys.as_slice(), dst_bytes);
        if done < keys.len() {
            let tail = keys.slice_from(done);
            // SAFETY: [caller] `CheckedKeys` guarantees every index is `< dict_len` and `dst` holds `keys.len()` values.
            unsafe {
                gather_scalar_unit(
                    dict,
                    tail.dict_len(),
                    tail.as_slice(),
                    dst.add(done),
                    self.aligned,
                )
            };
        }
    }
}

/// Loads the `W` (`1..=8`) bytes of one 8-value bit-packed group starting at
/// `byte` into the low `8 * W` bits of a `u64`, using exact fixed-width loads
/// for power-of-two widths and a single unaligned `u64` overread for odd widths.
///
/// # Safety
///
/// For `W` in `{1, 2, 4, 8}`, `ptr.add(byte)` must be readable for `W` bytes.
/// For `W` in `{3, 5, 6, 7}`, `ptr.add(byte)` must be readable for 8 bytes.
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn load_group8_u64_unchecked<const W: usize>(ptr: *const u8, byte: usize) -> u64 {
    debug_assert!((1..=8).contains(&W));
    // SAFETY: [caller] caller bounds `byte` against the backing stream length for `W`.
    unsafe {
        let p = ptr.add(byte);
        match W {
            1 => u64::from(p.read()),
            2 => u64::from(u16::from_le(p.cast::<u16>().read_unaligned())),
            4 => u64::from(u32::from_le(p.cast::<u32>().read_unaligned())),
            _ => u64::from_le(p.cast::<u64>().read_unaligned()),
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal specialized narrow tail loop taking raw dictionary pointers"
)]
#[expect(unsafe_code)]
unsafe fn gather_packed_narrow_tail_loop<U: Copy, const CHECKED: bool, const FAST_LOAD: bool>(
    w: usize,
    data: &[u8],
    stream_ptr: *const u8,
    pos: usize,
    dict: *const U,
    dict_len: usize,
    dst: *mut U,
    len: usize,
) -> Result<()> {
    let mask = (1u64 << w) - 1;
    let mut bit = pos * w;
    for i in 0..len {
        let word = if FAST_LOAD {
            // SAFETY: [caller] caller proved `(bit >> 3) + 8 <= stream.len()` and
            // `bit + w <= data.len() * 8` for every `i in 0..len`.
            u64::from_le(unsafe { stream_ptr.add(bit >> 3).cast::<u64>().read_unaligned() })
        } else {
            read_u64_le(data, bit >> 3)
        };
        let k = ((word >> (bit & 7)) & mask) as u32;
        if CHECKED {
            // SAFETY: [local] `dict` is readable for `dict_len` entries.
            let v = unsafe { get_unit(dict, dict_len, k)? };
            // SAFETY: [local] `dst` is writable for `len` entries and `i < len`.
            unsafe { dst.add(i).write_unaligned(v) };
        } else {
            // SAFETY: [local] `!CHECKED` guarantees `(1 << w) <= dict_len` and `i < len`.
            unsafe {
                dst.add(i)
                    .write_unaligned(dict.add(k as usize).read_unaligned());
            }
        }
        bit += w;
    }
    Ok(())
}

/// Runtime-width scalar narrow gather used for unaligned starts, trailing
/// `< 8` values, and odd-width groups without 8 bytes of stream slack.
///
/// # Safety
///
/// `dict` must be readable for `dict_len` initialized unaligned `U` elements,
/// and `dst` must be writable for `len` unaligned `U` elements.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal type-erased gather helper taking unpacked raw slice parts"
)]
#[expect(unsafe_code)]
unsafe fn gather_packed_narrow_tail<U: Copy>(
    w: usize,
    slice: BitPackedSlice<'_>,
    pos: usize,
    dict: *const U,
    dict_len: usize,
    dst: *mut U,
    len: usize,
    checked: bool,
) -> Result<()> {
    debug_assert!((1..=8).contains(&w));
    if len == 0 {
        return Ok(());
    }
    let data = slice.data();
    let stream = slice.stream();
    let stream_ptr = stream.as_ptr();
    let fast_load = pos
        .checked_add(len - 1)
        .and_then(|last| last.checked_mul(w))
        .is_some_and(|last_bit| {
            last_bit
                .checked_add(w)
                .is_some_and(|end_bit| end_bit.div_ceil(8) <= data.len())
                && (last_bit >> 3)
                    .checked_add(8)
                    .is_some_and(|end_byte| end_byte <= stream.len())
        });
    // SAFETY: [caller] forwarded from caller; `fast_load` proves bounds for unchecked 8-byte reads.
    unsafe {
        match (checked, fast_load) {
            (false, true) => gather_packed_narrow_tail_loop::<U, false, true>(
                w, data, stream_ptr, pos, dict, dict_len, dst, len,
            ),
            (true, true) => gather_packed_narrow_tail_loop::<U, true, true>(
                w, data, stream_ptr, pos, dict, dict_len, dst, len,
            ),
            (false, false) => gather_packed_narrow_tail_loop::<U, false, false>(
                w, data, stream_ptr, pos, dict, dict_len, dst, len,
            ),
            (true, false) => gather_packed_narrow_tail_loop::<U, true, false>(
                w, data, stream_ptr, pos, dict, dict_len, dst, len,
            ),
        }
    }
}

/// Direct single-pass unpack-and-gather for aligned 8-value groups of narrow
/// bit widths (`W = 1..=8`), returning the number of decoded values (`groups * 8`).
///
/// # Safety
///
/// `pos` must be a multiple of 8, `dict` must be readable for `dict_len`
/// initialized unaligned `U` elements, and `dst` must be writable for `len`
/// unaligned `U` elements. When `!CHECKED`, `(1 << W) <= dict_len`.
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn gather_packed_narrow_groups_inline<U: Copy, const W: usize, const CHECKED: bool>(
    slice: BitPackedSlice<'_>,
    pos: usize,
    dict: *const U,
    dict_len: usize,
    dst: *mut U,
    len: usize,
) -> Result<usize> {
    debug_assert!((1..=8).contains(&W));
    debug_assert!(pos.is_multiple_of(8));
    let data = slice.data();
    let stream = slice.stream();
    let first_byte = (pos / 8).saturating_mul(W);
    let max_groups = (len / 8).min(data.len().saturating_sub(first_byte) / W);
    let groups = if matches!(W, 1 | 2 | 4 | 8) {
        max_groups
    } else if let Some(rem) = stream.len().saturating_sub(first_byte).checked_sub(8) {
        max_groups.min(rem / W + 1)
    } else {
        0
    };
    if groups == 0 {
        return Ok(0);
    }

    let ptr = stream.as_ptr();
    if W == 1 && !CHECKED {
        // SAFETY: [local] `!CHECKED` guarantees `(1 << 1) <= dict_len`.
        let (v0, v1) = unsafe { (dict.read_unaligned(), dict.add(1).read_unaligned()) };
        for g in 0..groups {
            // SAFETY: [local] `first_byte + g < data.len() <= stream.len()` and `g * 8 + 7 < len`.
            unsafe {
                let b = ptr.add(first_byte + g).read();
                let d = dst.add(g * 8);
                d.write_unaligned(if (b & 0x01) != 0 { v1 } else { v0 });
                d.add(1)
                    .write_unaligned(if (b & 0x02) != 0 { v1 } else { v0 });
                d.add(2)
                    .write_unaligned(if (b & 0x04) != 0 { v1 } else { v0 });
                d.add(3)
                    .write_unaligned(if (b & 0x08) != 0 { v1 } else { v0 });
                d.add(4)
                    .write_unaligned(if (b & 0x10) != 0 { v1 } else { v0 });
                d.add(5)
                    .write_unaligned(if (b & 0x20) != 0 { v1 } else { v0 });
                d.add(6)
                    .write_unaligned(if (b & 0x40) != 0 { v1 } else { v0 });
                d.add(7)
                    .write_unaligned(if (b & 0x80) != 0 { v1 } else { v0 });
            }
        }
    } else {
        let mask = (1u64 << W) - 1;
        for g in 0..groups {
            // SAFETY: [local] `groups` bounds `first_byte + g * W` so `W` (or 8 for odd `W`)
            // bytes remain inside `stream`, and the low `W` bytes lie inside `data`.
            let x = unsafe { load_group8_u64_unchecked::<W>(ptr, first_byte + g * W) };
            let k0 = (x & mask) as u32;
            let k1 = ((x >> W) & mask) as u32;
            let k2 = ((x >> (2 * W)) & mask) as u32;
            let k3 = ((x >> (3 * W)) & mask) as u32;
            let k4 = ((x >> (4 * W)) & mask) as u32;
            let k5 = ((x >> (5 * W)) & mask) as u32;
            let k6 = ((x >> (6 * W)) & mask) as u32;
            let k7 = ((x >> (7 * W)) & mask) as u32;
            if CHECKED {
                if W == 2 {
                    let oob = match dict_len {
                        0 => 1,
                        1 => x,
                        2 => x & 0xAAAA,
                        3 => x & (x >> 1) & 0x5555,
                        _ => 0,
                    };
                    if oob != 0 {
                        let m = k0.max(k1).max(k2).max(k3).max(k4).max(k5).max(k6).max(k7);
                        return Err(out_of_range(m, dict_len));
                    }
                } else if W == 1 {
                    if dict_len == 0 || (dict_len == 1 && x != 0) {
                        return Err(out_of_range(u32::from(x != 0), dict_len));
                    }
                } else {
                    let m = k0.max(k1).max(k2).max(k3).max(k4).max(k5).max(k6).max(k7);
                    check_max(m, dict_len)?;
                }
            }
            // SAFETY: [local] if `CHECKED`, `max(k0..=k7) < dict_len`;
            // otherwise `(1 << W) <= dict_len`.
            unsafe {
                let d = dst.add(g * 8);
                let v0 = dict.add(k0 as usize).read_unaligned();
                let v1 = dict.add(k1 as usize).read_unaligned();
                let v2 = dict.add(k2 as usize).read_unaligned();
                let v3 = dict.add(k3 as usize).read_unaligned();
                let (v4, v5, v6, v7) = if size_of::<U>() <= 8 {
                    let hi = (
                        dict.add(k4 as usize).read_unaligned(),
                        dict.add(k5 as usize).read_unaligned(),
                        dict.add(k6 as usize).read_unaligned(),
                        dict.add(k7 as usize).read_unaligned(),
                    );
                    d.write_unaligned(v0);
                    d.add(1).write_unaligned(v1);
                    d.add(2).write_unaligned(v2);
                    d.add(3).write_unaligned(v3);
                    hi
                } else {
                    d.write_unaligned(v0);
                    d.add(1).write_unaligned(v1);
                    d.add(2).write_unaligned(v2);
                    d.add(3).write_unaligned(v3);
                    (
                        dict.add(k4 as usize).read_unaligned(),
                        dict.add(k5 as usize).read_unaligned(),
                        dict.add(k6 as usize).read_unaligned(),
                        dict.add(k7 as usize).read_unaligned(),
                    )
                };
                d.add(4).write_unaligned(v4);
                d.add(5).write_unaligned(v5);
                d.add(6).write_unaligned(v6);
                d.add(7).write_unaligned(v7);
            }
        }
    }
    Ok(groups * 8)
}

#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
#[expect(unsafe_code)]
unsafe fn gather_packed_narrow_groups<U: Copy, const W: usize, const CHECKED: bool>(
    slice: BitPackedSlice<'_>,
    pos: usize,
    dict: *const U,
    dict_len: usize,
    dst: *mut U,
    len: usize,
) -> Result<usize> {
    // SAFETY: [caller] forwarded from caller.
    unsafe {
        gather_packed_narrow_groups_inline::<U, W, CHECKED>(slice, pos, dict, dict_len, dst, len)
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal narrow unpack-and-gather helper taking raw slice and dictionary parts"
)]
#[expect(unsafe_code)]
unsafe fn gather_packed_narrow<U: Copy>(
    bit_width: u8,
    data: BitPackedSlice<'_>,
    offset: usize,
    dict: *const U,
    dict_len: usize,
    dst: *mut U,
    k: usize,
    checked: bool,
) -> Result<()> {
    let done = if offset.is_multiple_of(8) && k >= 8 {
        if checked {
            with_bit_width!(
                bit_width,
                [1 2 3 4 5 6 7 8],
                // SAFETY: [caller] forwarded from caller.
                W => unsafe {
                    gather_packed_narrow_groups::<U, W, true>(
                        data, offset, dict, dict_len, dst, k,
                    )?
                },
                _ => unreachable!()
            )
        } else {
            with_bit_width!(
                bit_width,
                [1 2 3 4 5 6 7 8],
                // SAFETY: [local] `!checked` guarantees `(1 << W) <= dict_len`.
                W => unsafe {
                    gather_packed_narrow_groups::<U, W, false>(
                        data, offset, dict, dict_len, dst, k,
                    )?
                },
                _ => unreachable!()
            )
        }
    } else {
        0
    };
    if done < k {
        // SAFETY: [local] `done <= k` and `dst.add(done)` has `k - done` writable slots.
        unsafe {
            gather_packed_narrow_tail(
                usize::from(bit_width),
                data,
                offset + done,
                dict,
                dict_len,
                dst.add(done),
                k - done,
                checked,
            )?;
        }
    }
    Ok(())
}

#[inline(never)]
#[expect(unsafe_code)]
unsafe fn decode_to_narrow_width<U: Copy, const W: usize, const CHECKED: bool>(
    indices: &mut HybridDecoder<'_>,
    dict: *const U,
    dict_len: usize,
    mut dst: *mut U,
    n: usize,
) -> Result<()> {
    let complete = indices.for_each_narrow_run::<W>(n, |run| {
        let k = match run {
            NarrowRun::Rle { value, len } => {
                let v = if CHECKED {
                    // SAFETY: [local] `dict` holds `dict_len` readable entries.
                    unsafe { get_unit(dict, dict_len, value)? }
                } else {
                    debug_assert!((value as usize) < dict_len);
                    // SAFETY: [local] `for_each_narrow_run::<W>` enforces `value < (1 << W) <= dict_len`.
                    unsafe { dict.add(value as usize).read_unaligned() }
                };
                // SAFETY: [local] total emitted `len` across callbacks is at most `n`.
                unsafe { fill_unit(dst, len, v) };
                len
            }
            NarrowRun::PackedAligned { data, len } => {
                let done = if len >= 8 {
                    // SAFETY: [caller] `offset == 0` is a multiple of 8; forwarded from caller.
                    unsafe {
                        gather_packed_narrow_groups_inline::<U, W, CHECKED>(
                            data, 0, dict, dict_len, dst, len,
                        )?
                    }
                } else {
                    0
                };
                if done < len {
                    // SAFETY: [local] `done <= len` and `dst.add(done)` has `len - done` writable slots.
                    unsafe {
                        gather_packed_narrow_tail(
                            W,
                            data,
                            done,
                            dict,
                            dict_len,
                            dst.add(done),
                            len - done,
                            CHECKED,
                        )?;
                    }
                }
                len
            }
            NarrowRun::Packed { data, offset, len } => {
                let done = if offset.is_multiple_of(8) && len >= 8 {
                    // SAFETY: [caller] forwarded from caller.
                    unsafe {
                        gather_packed_narrow_groups_inline::<U, W, CHECKED>(
                            data, offset, dict, dict_len, dst, len,
                        )?
                    }
                } else {
                    0
                };
                if done < len {
                    // SAFETY: [local] `done <= len` and `dst.add(done)` has `len - done` writable slots.
                    unsafe {
                        gather_packed_narrow_tail(
                            W,
                            data,
                            offset + done,
                            dict,
                            dict_len,
                            dst.add(done),
                            len - done,
                            CHECKED,
                        )?;
                    }
                }
                len
            }
        };
        // SAFETY: [local] total emitted `len` across callbacks is at most `n`.
        dst = unsafe { dst.add(k) };
        Ok(())
    })?;
    if !complete {
        return Err(eof(n));
    }
    Ok(())
}

#[expect(unsafe_code)]
unsafe fn decode_to_narrow<U: Copy>(
    indices: &mut HybridDecoder<'_>,
    bit_width: u8,
    dict: *const U,
    dict_len: usize,
    dst: *mut U,
    n: usize,
) -> Result<()> {
    if (1usize << bit_width) > dict_len {
        with_bit_width!(
            bit_width,
            [1 2 3 4 5 6 7 8],
            // SAFETY: [caller] forwarded from caller.
            W => unsafe { decode_to_narrow_width::<U, W, true>(indices, dict, dict_len, dst, n) },
            _ => unreachable!()
        )
    } else {
        with_bit_width!(
            bit_width,
            [1 2 3 4 5 6 7 8],
            // SAFETY: [local] `(1 << W) <= dict_len`.
            W => unsafe { decode_to_narrow_width::<U, W, false>(indices, dict, dict_len, dst, n) },
            _ => unreachable!()
        )
    }
}

/// Decodes `n` values from `indices` into `dst` using the erased scalar unit `U`.
#[inline(never)]
#[expect(unsafe_code)]
unsafe fn decode_to_unit<U: Copy>(
    indices: &mut HybridDecoder<'_>,
    dict: *const U,
    dict_len: usize,
    allow_lut: bool,
    aligned: bool,
    dst: *mut U,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let bit_width = indices.bit_width();
    if matches!(size_of::<U>(), 4 | 8 | 16) && (1..=8).contains(&bit_width) {
        // SAFETY: [caller] forwarded from caller.
        return unsafe { decode_to_narrow(indices, bit_width, dict, dict_len, dst, n) };
    }
    if matches!(size_of::<U>(), 1 | 2) {
        if allow_lut {
            // SAFETY: [local] `allow_lut` guarantees initialized padding-free bytes.
            let prepared = unsafe { prepare_lut_unit(dict, dict_len, true) };
            if prepared.is_active() {
                // SAFETY: [caller] forwarded from caller.
                return unsafe {
                    decode_to_with(
                        indices,
                        dict,
                        dict_len,
                        LutGather {
                            lut: &prepared,
                            aligned,
                        },
                        dst,
                        n,
                    )
                };
            }
        }
        if (1..=8).contains(&bit_width) {
            // SAFETY: [caller] forwarded from caller.
            return unsafe { decode_to_narrow(indices, bit_width, dict, dict_len, dst, n) };
        }
    }
    // SAFETY: [caller] forwarded from caller.
    unsafe { decode_to_with(indices, dict, dict_len, ScalarGather { aligned }, dst, n) }
}

#[inline(never)]
#[expect(unsafe_code)]
unsafe fn decode_to_with<U: Copy, G: BlockGather<U>>(
    indices: &mut HybridDecoder<'_>,
    dict: *const U,
    dict_len: usize,
    gather: G,
    mut dst: *mut U,
    n: usize,
) -> Result<()> {
    let bit_width = indices.bit_width();
    let mut block = [const { MaybeUninit::<u32>::uninit() }; BLOCK];
    let mut left = n;
    while left > 0 {
        let Some(run) = indices.next_run(left)? else {
            return Err(eof(n));
        };
        let k = run.len().min(left);
        match run {
            Run::Rle { value, .. } => {
                // SAFETY: [caller] `dict` is readable for `dict_len` entries.
                let v = unsafe { get_unit(dict, dict_len, value)? };
                // SAFETY: [caller] `dst` is writable for `left >= k` entries.
                unsafe { fill_unit(dst, k, v) };
            }
            Run::BitPacked { data, offset, .. } => {
                // SAFETY: [caller] forwarded from caller.
                unsafe {
                    gather_packed(
                        bit_width, data, offset, dict, dict_len, &gather, &mut block, dst, k,
                    )?;
                }
            }
        }
        // SAFETY: [local] `k <= left`.
        dst = unsafe { dst.add(k) };
        left -= k;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller unpacked-index block"
)]
#[expect(unsafe_code)]
unsafe fn gather_packed<U: Copy, G: BlockGather<U>>(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    dict: *const U,
    dict_len: usize,
    gather: &G,
    block: &mut [MaybeUninit<u32>; BLOCK],
    dst: *mut U,
    len: usize,
) -> Result<()> {
    let guaranteed_in_bounds = bit_width < 32 && (1usize << bit_width) <= dict_len;
    if size_of::<U>() < 4 && len < 32 && (1..=8).contains(&bit_width) {
        // SAFETY: [caller] forwarded from caller.
        return unsafe {
            gather_packed_narrow(
                bit_width,
                slice,
                offset,
                dict,
                dict_len,
                dst,
                len,
                !guaranteed_in_bounds,
            )
        };
    }
    let mut done = 0;
    if guaranteed_in_bounds {
        while done < len {
            let chunk_len = (len - done).min(BLOCK);
            let slot = &mut block[..chunk_len];
            let keys = CheckedKeys::unpack_block::<false>(
                bit_width,
                slice,
                offset + done,
                dict_len,
                slot,
            )?;
            // SAFETY: [local] `keys` is verified `< dict_len`, and `dst.add(done)` has `chunk_len` writable slots.
            unsafe { gather.gather(dict, keys, dst.add(done)) };
            done += chunk_len;
        }
    } else {
        while done < len {
            let chunk_len = (len - done).min(BLOCK);
            let slot = &mut block[..chunk_len];
            let keys =
                CheckedKeys::unpack_block::<true>(bit_width, slice, offset + done, dict_len, slot)?;
            // SAFETY: [local] `keys` is verified `< dict_len`, and `dst.add(done)` has `chunk_len` writable slots.
            unsafe { gather.gather(dict, keys, dst.add(done)) };
            done += chunk_len;
        }
    }
    Ok(())
}

#[expect(unsafe_code)]
unsafe fn gather_unit<U: Copy>(
    dict: *const U,
    allow_lut: bool,
    aligned: bool,
    keys: CheckedKeys<'_>,
    dst: *mut U,
) {
    let done = if matches!(size_of::<U>(), 1 | 2 | 4 | 8) && allow_lut {
        // SAFETY: [caller] `allow_lut` guarantees initialized padding-free bytes; `dst` is writable.
        let (prepared, dst_bytes) = unsafe {
            (
                prepare_lut_unit(dict, keys.dict_len(), true),
                std::slice::from_raw_parts_mut(
                    dst.cast::<MaybeUninit<u8>>(),
                    keys.len() * size_of::<U>(),
                ),
            )
        };
        lut::gather_prepared_bytes(&prepared, size_of::<U>(), keys.as_slice(), dst_bytes)
    } else {
        0
    };
    if done < keys.len() {
        let tail = keys.slice_from(done);
        // SAFETY: [caller] `CheckedKeys` guarantees every index is `< dict_len` and `dst` holds `keys.len()` values.
        unsafe {
            gather_scalar_unit(
                dict,
                tail.dict_len(),
                tail.as_slice(),
                dst.add(done),
                aligned,
            )
        };
    }
}

#[expect(unsafe_code)]
unsafe fn gather_spaced_unit<U: Copy>(
    dict: *const U,
    keys: CheckedKeys<'_>,
    validity: &BitSlice<'_>,
    default: U,
    dst: *mut U,
) {
    // SAFETY: [caller] `align_of::<U>() == 1` and `dst` is writable for `validity.len()` values.
    let out =
        unsafe { std::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<U>>(), validity.len()) };
    let indices = keys.as_slice();
    scatter_with_default(validity, out, default, |k| {
        // SAFETY: [caller] `CheckedKeys` guarantees every index in `indices` is `< dict_len`,
        // and caller verified `validity.valid_count() == indices.len()`.
        unsafe {
            dict.add(*indices.get_unchecked(k) as usize)
                .read_unaligned()
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal type-erased spaced decoder taking unpacked dictionary and mask parts"
)]
#[expect(unsafe_code)]
unsafe fn decode_spaced_unit<U: Copy>(
    indices: &mut HybridDecoder<'_>,
    dict: *const U,
    dict_len: usize,
    allow_lut: bool,
    validity: &BitSlice<'_>,
    default: U,
    use_vec_scatter: bool,
    dst: *mut U,
) -> Result<()> {
    let len = validity.len();
    #[cfg(target_arch = "x86_64")]
    if matches!(size_of::<U>(), 4 | 8) && use_vec_scatter {
        let _ = allow_lut;
        let mut buf = [const { MaybeUninit::<U>::uninit() }; SPACED_BLOCK];
        let mut at = 0;
        while at < len {
            let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
            let part = exact_mask(&part);
            let part_len = part.len();
            let count = part.valid_count();
            let dense = buf.as_mut_ptr().cast::<U>();
            // SAFETY: [local] `buf` holds `SPACED_BLOCK >= count` aligned `U` slots,
            // and `use_vec_scatter` requires `dict` to be aligned for `U`.
            let dense_bytes = unsafe {
                decode_to_unit(indices, dict, dict_len, false, true, dense, count)?;
                std::slice::from_raw_parts(dense.cast::<u8>(), count * size_of::<U>())
            };
            if size_of::<U>() == 4 {
                // SAFETY: [caller] `dst` holds `len` 4-byte values (`align_of::<[u8; 4]>() == 1`).
                let out = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst.add(at).cast::<MaybeUninit<[u8; 4]>>(),
                        part_len,
                    )
                };
                crate::spread::scatter_dense(&part, out, dense_bytes);
            } else {
                // SAFETY: [caller] `dst` holds `len` 8-byte values (`align_of::<[u8; 8]>() == 1`).
                let out = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst.add(at).cast::<MaybeUninit<[u8; 8]>>(),
                        part_len,
                    )
                };
                crate::spread::scatter_dense(&part, out, dense_bytes);
            }
            at += part_len;
        }
        return Ok(());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (allow_lut, use_vec_scatter);

    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part);
        let keys = CheckedKeys::decode_block(indices, dict_len, &mut block[..part.valid_count()])?;
        let keys = keys.as_slice();
        #[cfg(target_arch = "x86_64")]
        if size_of::<U>() == 16
            // SAFETY: [local] `default` is initialized and `size_of::<U>() == 16`.
            && unsafe { std::ptr::from_ref(&default).cast::<u128>().read_unaligned() == 0 }
        {
            let dict16 = dict.cast::<core::arch::x86_64::__m128i>();
            // SAFETY: [caller] `dst` is writable for `len` 16-byte values (`align_of::<[u8; 16]>() == 1`).
            let out16 = unsafe {
                std::slice::from_raw_parts_mut(
                    dst.add(at).cast::<MaybeUninit<[u8; 16]>>(),
                    part.len(),
                )
            };
            crate::spread::scatter_u128_zero(&part, out16, |k| {
                // SAFETY: [caller] `CheckedKeys` verified every index is `< dict_len`.
                unsafe {
                    core::arch::x86_64::_mm_loadu_si128(dict16.add(*keys.get_unchecked(k) as usize))
                }
            });
            at += part.len();
            continue;
        }
        // SAFETY: [caller] `align_of::<U>() == 1` and `dst` is writable for `len` values.
        let out = unsafe {
            std::slice::from_raw_parts_mut(dst.add(at).cast::<MaybeUninit<U>>(), part.len())
        };
        scatter_with_default(&part, out, default, |k| {
            // SAFETY: [caller] `CheckedKeys` verified every index is `< dict_len`.
            unsafe { dict.add(*keys.get_unchecked(k) as usize).read_unaligned() }
        });
        at += part.len();
    }
    Ok(())
}

/// Non-generic width dispatcher for [`gather`], compiled once inside `par1-kernel`.
#[inline(never)]
#[expect(unsafe_code)]
unsafe fn gather_width(
    width: usize,
    dict: *const u8,
    allow_lut: bool,
    aligned: bool,
    keys: CheckedKeys<'_>,
    dst: *mut u8,
) {
    // SAFETY: [caller] caller validated `width` matches `U`, `aligned` reflects
    // `align_of::<T>() >= align_of::<U>()`, and buffer byte sizes match.
    unsafe {
        match width {
            1 => gather_unit::<u8>(dict, allow_lut, true, keys, dst),
            2 => gather_unit::<u16>(dict.cast(), allow_lut, aligned, keys, dst.cast()),
            4 => gather_unit::<u32>(dict.cast(), allow_lut, aligned, keys, dst.cast()),
            8 => gather_unit::<u64>(dict.cast(), allow_lut, aligned, keys, dst.cast()),
            12 => gather_unit::<[u8; 12]>(dict.cast(), false, true, keys, dst.cast()),
            16 => gather_unit::<u128>(dict.cast(), false, aligned, keys, dst.cast()),
            32 => gather_unit::<[u128; 2]>(dict.cast(), false, aligned, keys, dst.cast()),
            _ => unreachable!("unsupported erased width {width}"),
        }
    }
}

/// Non-generic width dispatcher for [`gather_spaced`], compiled once inside `par1-kernel`.
#[inline(never)]
#[expect(unsafe_code)]
unsafe fn gather_spaced_width(
    width: usize,
    dict: *const u8,
    keys: CheckedKeys<'_>,
    validity: &BitSlice<'_>,
    default: *const u8,
    dst: *mut u8,
) {
    macro_rules! go {
        ($u:ty) => {
            // SAFETY: [caller] caller validated `width == size_of::<$u>()` and buffer byte sizes.
            unsafe {
                gather_spaced_unit::<$u>(
                    dict.cast(),
                    keys,
                    validity,
                    default.cast::<$u>().read_unaligned(),
                    dst.cast(),
                )
            }
        };
    }
    match width {
        1 => go!(u8),
        2 => go!([u8; 2]),
        4 => go!([u8; 4]),
        8 => go!([u8; 8]),
        12 => go!([u8; 12]),
        16 => go!([u8; 16]),
        32 => go!([u8; 32]),
        _ => unreachable!("unsupported erased width {width}"),
    }
}

/// Non-generic width dispatcher for [`decode_dict`], compiled once inside `par1-kernel`.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal non-generic width dispatcher for dictionary decoding"
)]
#[expect(unsafe_code)]
unsafe fn decode_width(
    width: usize,
    indices: &mut HybridDecoder<'_>,
    dict: *const u8,
    dict_len: usize,
    allow_lut: bool,
    aligned: bool,
    dst: *mut u8,
    n: usize,
) -> Result<()> {
    // SAFETY: [caller] caller validated `width` matches `U`, `aligned` reflects
    // `align_of::<T>() >= align_of::<U>()`, and buffer byte sizes match.
    unsafe {
        match width {
            1 => decode_to_unit::<u8>(indices, dict, dict_len, allow_lut, true, dst, n),
            2 => decode_to_unit::<u16>(
                indices,
                dict.cast(),
                dict_len,
                allow_lut,
                aligned,
                dst.cast(),
                n,
            ),
            4 => decode_to_unit::<u32>(
                indices,
                dict.cast(),
                dict_len,
                allow_lut,
                aligned,
                dst.cast(),
                n,
            ),
            8 => decode_to_unit::<u64>(
                indices,
                dict.cast(),
                dict_len,
                allow_lut,
                aligned,
                dst.cast(),
                n,
            ),
            12 => decode_to_unit::<[u8; 12]>(
                indices,
                dict.cast(),
                dict_len,
                false,
                true,
                dst.cast(),
                n,
            ),
            16 => decode_to_unit::<u128>(
                indices,
                dict.cast(),
                dict_len,
                false,
                aligned,
                dst.cast(),
                n,
            ),
            32 => decode_to_unit::<[u128; 2]>(
                indices,
                dict.cast(),
                dict_len,
                false,
                aligned,
                dst.cast(),
                n,
            ),
            _ => unreachable!("unsupported erased width {width}"),
        }
    }
}

/// Non-generic width dispatcher for [`decode_dict_spaced`], compiled once inside `par1-kernel`.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal non-generic width dispatcher for spaced dictionary decoding"
)]
#[expect(unsafe_code)]
unsafe fn decode_spaced_width(
    width: usize,
    indices: &mut HybridDecoder<'_>,
    dict: *const u8,
    dict_len: usize,
    allow_lut: bool,
    validity: &BitSlice<'_>,
    default: *const u8,
    use_vec_scatter: bool,
    dst: *mut u8,
) -> Result<()> {
    macro_rules! go {
        ($u:ty) => {
            // SAFETY: [caller] caller validated `width == size_of::<$u>()` and buffer byte sizes.
            unsafe {
                decode_spaced_unit::<$u>(
                    indices,
                    dict.cast(),
                    dict_len,
                    allow_lut,
                    validity,
                    default.cast::<$u>().read_unaligned(),
                    use_vec_scatter,
                    dst.cast(),
                )
            }
        };
    }
    match width {
        1 => go!(u8),
        2 => go!([u8; 2]),
        4 => go!([u8; 4]),
        8 => go!([u8; 8]),
        12 => go!([u8; 12]),
        16 => go!([u8; 16]),
        32 => go!([u8; 32]),
        _ => unreachable!("unsupported erased width {width}"),
    }
}

#[cold]
#[inline(never)]
#[expect(unsafe_code)]
fn gather_fallback<T: Copy>(dict: &[T], keys: CheckedKeys<'_>, dst: &mut [MaybeUninit<T>]) {
    debug_assert_eq!(dict.len(), keys.dict_len());
    for (d, &i) in dst.iter_mut().zip(keys.as_slice()) {
        // SAFETY: [local] `CheckedKeys` verified `i < dict.len()`.
        d.write(unsafe { *dict.get_unchecked(i as usize) });
    }
}

#[cold]
#[inline(never)]
#[expect(unsafe_code)]
fn decode_fallback<T: Copy>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    dst: &mut [MaybeUninit<T>],
) -> Result<()> {
    let mut block = [0u32; BLOCK];
    for chunk in dst.chunks_mut(BLOCK) {
        let keys = CheckedKeys::decode_block(indices, dict.len(), &mut block[..chunk.len()])?;
        for (d, &k) in chunk.iter_mut().zip(keys.as_slice()) {
            // SAFETY: [local] `CheckedKeys` verified `k < dict.len()`.
            d.write(unsafe { *dict.get_unchecked(k as usize) });
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn decode_spaced_fallback<T: Copy + Default>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    validity: &BitSlice<'_>,
    dst: &mut [MaybeUninit<T>],
) -> Result<()> {
    let len = validity.len();
    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part);
        let keys =
            CheckedKeys::decode_block(indices, dict.len(), &mut block[..part.valid_count()])?;
        let slot = keys.as_slice();
        scatter(&part, &mut dst[at..at + part.len()], |k| {
            dict[slot[k] as usize]
        });
        at += part.len();
    }
    Ok(())
}

/// Appends `dict[i]` for each index `i` of `indices` to `out`.
#[expect(unsafe_code)]
pub fn gather<T: Pod>(dict: &[T], indices: &[u32], out: &mut Vec<T>) -> Result<()> {
    let n = indices.len();
    reserve(out, n)?;
    let keys = CheckedKeys::try_new(indices, dict.len())?;
    let len = out.len();
    if is_erased_width::<T>() {
        // SAFETY: [local] `T: Pod` guarantees padding-free layout matching `size_of::<T>()`,
        // `CheckedKeys` verified every index is `< dict.len()`, and `out` has `n` spare slots.
        unsafe {
            gather_width(
                size_of::<T>(),
                dict.as_ptr().cast::<u8>(),
                is_lut_width::<T>(),
                is_erased_aligned::<T>(),
                keys,
                out.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
            );
        }
    } else {
        gather_fallback(dict, keys, &mut out.spare_capacity_mut()[..n]);
    }
    // SAFETY: [local] gather initialized the `n` values after `len`.
    unsafe { out.set_len(len + n) };
    Ok(())
}

/// Appends one value per slot of `validity` to `out`: `dict[i]` for the next
/// index `i` of `indices` at a valid slot, and `T::default()` at a null slot.
///
/// Returns an error unless `indices` has one index per valid slot, each
/// below `dict.len()`.
#[expect(unsafe_code)]
pub fn gather_spaced<T: Pod + Default>(
    dict: &[T],
    indices: &[u32],
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    let len = validity.len();
    reserve(out, len)?;
    let validity = &checked_dense(validity, indices.len())?;
    let keys = CheckedKeys::try_new(indices, dict.len())?;
    let start = out.len();
    if is_erased_width::<T>() {
        let default = T::default();
        // SAFETY: [local] `T: Pod` guarantees padding-free initialized bytes,
        // `CheckedKeys` verified every index is `< dict.len()`, and `out` has `len` spare slots.
        unsafe {
            gather_spaced_width(
                size_of::<T>(),
                dict.as_ptr().cast::<u8>(),
                keys,
                validity,
                (&raw const default).cast::<u8>(),
                out.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
            );
        }
    } else {
        let slice = keys.as_slice();
        scatter(validity, &mut out.spare_capacity_mut()[..len], |k| {
            dict[slice[k] as usize]
        });
    }
    // SAFETY: [local] scatter initialized the `len` slots after `start`.
    unsafe { out.set_len(start + len) };
    Ok(())
}

/// Appends the values that the next `n` indices of `indices` select from
/// `dict` to `out`.
#[expect(unsafe_code)]
pub fn decode_dict<T: Pod>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    n: usize,
    out: &mut Vec<T>,
) -> Result<()> {
    reserve(out, n)?;
    let len = out.len();
    if is_erased_width::<T>() {
        // SAFETY: [local] `T: Pod` guarantees padding-free layout matching `size_of::<T>()`,
        // and `out` has `n` spare slots.
        unsafe {
            decode_width(
                size_of::<T>(),
                indices,
                dict.as_ptr().cast::<u8>(),
                dict.len(),
                is_lut_width::<T>(),
                is_erased_aligned::<T>(),
                out.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                n,
            )?;
        }
    } else {
        decode_fallback(indices, dict, &mut out.spare_capacity_mut()[..n])?;
    }
    // SAFETY: [local] decode initialized the `n` values after `len`.
    unsafe { out.set_len(len + n) };
    Ok(())
}

/// Appends one value per slot of `validity` to `out`: the value of `dict` that
/// the next index of `indices` selects at a valid slot, and `T::default()` at
/// a null slot.
#[expect(unsafe_code)]
pub fn decode_dict_spaced<T: Pod + Default>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    let len = validity.len();
    reserve(out, len)?;
    let start = out.len();
    if is_erased_width::<T>() {
        let default = T::default();
        #[cfg(target_arch = "x86_64")]
        let use_vec_scatter = is_erased_aligned::<T>() && crate::spread::spreads_vectors::<T>();
        #[cfg(not(target_arch = "x86_64"))]
        let use_vec_scatter = false;
        // SAFETY: [local] `T: Pod` guarantees padding-free initialized bytes,
        // `out` has `len` spare slots, and `use_vec_scatter` requires `is_erased_aligned::<T>()`.
        unsafe {
            decode_spaced_width(
                size_of::<T>(),
                indices,
                dict.as_ptr().cast::<u8>(),
                dict.len(),
                is_lut_width::<T>(),
                validity,
                (&raw const default).cast::<u8>(),
                use_vec_scatter,
                out.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
            )?;
        }
    } else {
        decode_spaced_fallback(
            indices,
            dict,
            validity,
            &mut out.spare_capacity_mut()[..len],
        )?;
    }
    // SAFETY: [local] spaced decode initialized the `len` slots after `start`.
    unsafe { out.set_len(start + len) };
    Ok(())
}

/// Appends the values that the next `n` indices of `indices` select from
/// `dict`, the values of `width` bytes of a `FIXED_LEN_BYTE_ARRAY` dictionary
/// back to back, to `out`, the values buffer of a `FixedSizeBinary` array.
///
/// The usual widths (1, 2, 4, 8, 12, 16 and 32 bytes) share the fixed-width
/// kernels, the others decode a block of indices at a time. Returns an error
/// if `width` is 0.
#[expect(unsafe_code)]
pub fn decode_dict_fixed(
    indices: &mut HybridDecoder<'_>,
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
            reserve(out, bytes)?;
            let len = out.len();
            let entries = dict.len() / width;
            // SAFETY: [local] `dict` holds `entries * width` initialized bytes and `out`
            // has `bytes = n * width` spare bytes.
            unsafe {
                decode_width(
                    width,
                    indices,
                    dict.as_ptr(),
                    entries,
                    matches!(width, 1 | 2 | 4 | 8),
                    false,
                    out.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                    n,
                )?;
                out.set_len(len + bytes);
            }
            Ok(())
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
                let keys = match CheckedKeys::decode_block(indices, entries, &mut block[..step]) {
                    Ok(keys) => keys,
                    Err(e) => {
                        out.truncate(len);
                        return Err(e);
                    }
                };
                for &i in keys.as_slice() {
                    // Below `entries`, so `(i + 1) * w <= dict.len()`
                    let at = i as usize * w;
                    out.extend_from_slice(&dict[at..at + w]);
                }
                left -= step;
            }
            Ok(())
        }
    }
}

/// A dictionary of byte arrays stored as validated views into buffers.
#[derive(Debug, Clone)]
pub struct ViewDictionary {
    views: Vec<u128>,
    buffers: Vec<IrBuf<u8>>,
    utf8: bool,
}

impl ViewDictionary {
    /// Decodes `n` PLAIN byte-array dictionary entries from `page` directly
    /// into a validated [`ViewDictionary`] without a second validation pass.
    ///
    /// Retains `page` in [`Self::buffers`] only when at least one entry exceeds
    /// the 12-byte inline limit.
    pub fn from_plain_buffer(page: IrBuf<u8>, n: usize, utf8: bool) -> Result<Self> {
        let mut views = Vec::new();
        let (_, long) =
            crate::plain::decode_bytes::decode_views_long(page.bytes(), n, utf8, 0, 0, &mut views)?;
        let buffers = if long { vec![page] } else { Vec::new() };
        Ok(Self {
            views,
            buffers,
            utf8,
        })
    }

    fn validate_views(views: &[u128], buffers: &[IrBuf<u8>], utf8: bool) -> Result<()> {
        let slices: Vec<&[u8]> = buffers.iter().map(IrBuf::bytes).collect();
        for (i, &v) in views.iter().enumerate() {
            let len = v as u32 as usize;
            let ok = if len <= 12 {
                let pad_ok = len == 12 || v >> (32 + 8 * len) == 0;
                pad_ok
                    && (!utf8 || {
                        let inline = (v >> 32).to_le_bytes();
                        std::str::from_utf8(&inline[..len]).is_ok()
                    })
            } else {
                let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                slices
                    .get(b)
                    .and_then(|buf| buf.get(at..at.checked_add(len)?))
                    .is_some_and(|value| {
                        value[..4] == ((v >> 32) as u32).to_le_bytes()
                            && (!utf8 || std::str::from_utf8(value).is_ok())
                    })
            };
            if !ok {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "dictionary view {i} is invalid for its {} buffers",
                    buffers.len()
                )));
            }
        }
        Ok(())
    }

    /// Builds a dictionary of `views` into `buffers`. Inline views must
    /// have zeros past the value. Long views must fit in their buffer
    /// and start with the stored prefix.
    pub fn try_new(views: Vec<u128>, buffers: Vec<IrBuf<u8>>) -> Result<Self> {
        Self::validate_views(&views, &buffers, false)?;
        Ok(Self {
            views,
            buffers,
            utf8: false,
        })
    }

    /// Builds a UTF-8-validated dictionary of `views` into `buffers`, checking
    /// every view layout and UTF-8 byte sequence.
    pub fn try_new_utf8(views: Vec<u128>, buffers: Vec<IrBuf<u8>>) -> Result<Self> {
        Self::validate_views(&views, &buffers, true)?;
        Ok(Self {
            views,
            buffers,
            utf8: true,
        })
    }

    /// Whether every entry in this dictionary has been validated as UTF-8.
    #[inline]
    pub fn is_utf8(&self) -> bool {
        self.utf8
    }

    /// Number of entries in the dictionary.
    pub fn len(&self) -> usize {
        self.views.len()
    }

    /// Whether the dictionary has no entries.
    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    /// Byte view descriptors for each dictionary entry.
    pub fn views(&self) -> &[u128] {
        &self.views
    }

    /// Takes ownership of the descriptors and their shared data buffers.
    pub fn into_parts(self) -> (Vec<u128>, Vec<IrBuf<u8>>) {
        (self.views, self.buffers)
    }

    /// The data buffers the views point into.
    pub fn buffers(&self) -> &[IrBuf<u8>] {
        &self.buffers
    }
}

/// Checks whether shifting long views of `dict` by `shift` fits in `u32` and
/// returns `true` when views actually need shifting.
#[inline]
fn check_view_shift(dict: &ViewDictionary, shift: u32) -> Result<bool> {
    if shift == 0 || dict.buffers.is_empty() {
        return Ok(false);
    }
    if dict.buffers.len() as u64 + u64::from(shift) > 1 << 32 {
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
/// adding `shift` to the buffer index of each view that is not inline: the
/// position of the first dictionary buffer among the buffers of the output
/// array.
pub fn gather_views(
    dict: &ViewDictionary,
    indices: &[u32],
    shift: u32,
    out: &mut Vec<u128>,
) -> Result<()> {
    let needs_shift = check_view_shift(dict, shift)?;
    let start = out.len();
    gather(&dict.views, indices, out)?;
    if needs_shift {
        shift_views(&mut out[start..], shift);
    }
    Ok(())
}

/// Appends the views of `dict` that the next `n` indices of `indices` select
/// to `out`, their buffer indices shifted as in [`gather_views`].
#[expect(unsafe_code)]
pub fn decode_dict_views(
    indices: &mut HybridDecoder<'_>,
    dict: &ViewDictionary,
    shift: u32,
    n: usize,
    out: &mut Vec<u128>,
) -> Result<()> {
    let needs_shift = check_view_shift(dict, shift)?;
    if !needs_shift {
        return decode_dict(indices, &dict.views, n, out);
    }
    reserve(out, n)?;
    let orig = out.len();
    let mut left = n;
    while left > 0 {
        let step = left.min(SHIFT_CHUNK);
        let cur = out.len();
        let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u128>();
        // SAFETY: [local] `reserve(out, n)` guarantees `step <= left` spare `u128` slots.
        if let Err(e) = unsafe {
            decode_to_unit::<u128>(
                indices,
                dict.views.as_ptr(),
                dict.views.len(),
                false,
                true,
                dst,
                step,
            )
        } {
            out.truncate(orig);
            return Err(e);
        }
        // SAFETY: [local] `decode_to_unit` initialized all `step` views.
        unsafe { out.set_len(cur + step) };
        shift_views(&mut out[cur..cur + step], shift);
        left -= step;
    }
    Ok(())
}

/// Appends one view per slot of `validity` to `out`: the view of `dict` that
/// the next index of `indices` selects, shifted as in [`gather_views`], at a
/// valid slot, and the empty view at a null slot.
#[expect(unsafe_code)]
pub fn decode_dict_views_spaced(
    indices: &mut HybridDecoder<'_>,
    dict: &ViewDictionary,
    shift: u32,
    validity: &BitSlice<'_>,
    out: &mut Vec<u128>,
) -> Result<()> {
    let needs_shift = check_view_shift(dict, shift)?;
    let len = validity.len();
    reserve(out, len)?;
    let start = out.len();
    // SAFETY: [local] `reserve(out, len)` guarantees `len` spare `u128` slots.
    unsafe {
        decode_spaced_unit::<u128>(
            indices,
            dict.views.as_ptr(),
            dict.views.len(),
            false,
            validity,
            0,
            false,
            out.spare_capacity_mut().as_mut_ptr().cast(),
        )?;
        out.set_len(start + len);
    }
    if needs_shift {
        shift_views(&mut out[start..], shift);
    }
    Ok(())
}

/// Appends the views of `dict` (shifted as in [`gather_views`]) for each
/// position in `0..len` whose bit is set in `mask_words` starting at
/// `mask_bit_offset` (LSB-first), consuming `len` dense indices from `indices`
/// and returning the number of views appended.
///
/// Only selected indices are bounds-checked against `dict.len()`. On error,
/// `out` is left unchanged.
pub fn select_dict_views_dense(
    indices: &mut HybridDecoder<'_>,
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
///
/// Reuses any verified set-bit count carried by `mask` without rescanning the
/// bitmap. Only selected indices are bounds-checked against `dict.len()`. On
/// error, `out` is left unchanged.
pub fn select_dict_views_dense_mask(
    indices: &mut HybridDecoder<'_>,
    dict: &ViewDictionary,
    shift: u32,
    mask: WordMask<'_>,
    out: &mut Vec<u128>,
) -> Result<usize> {
    let needs_shift = check_view_shift(dict, shift)?;
    let start = out.len();
    let selected = select::select_slice(indices, &dict.views, mask, out)?;
    if needs_shift && selected > 0 {
        shift_views(&mut out[start..start + selected], shift);
    }
    Ok(selected)
}
