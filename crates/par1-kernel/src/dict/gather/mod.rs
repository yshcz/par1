//! Dictionary gather: resolving data-page dictionary indices into column
//! values under the [decoding contract](crate#decoding-contract).
//!
//! A Parquet dictionary-encoded column stores unique values once in a
//! dictionary page and encodes each data page as a stream of `u32` indices
//! (RLE / bit-packed via [`HybridDecoder`]). This module turns those indices
//! back into materialized column buffers across three dictionary layouts:
//!
//! - **Fixed-width primitives** (`&[T]`): copied straight by value, using
//!   in-register SIMD shuffle tables (`lut`: AVX2 `vpshufb`/`vpermd`, NEON
//!   `vqtbl*`) for small dictionaries and scalar gather for larger ones.
//! - **Offset byte arrays** ([`OffsetDictionary`]): validated once at
//!   dictionary load time; gathers copy bytes into `(offsets, values)` buffers
//!   and stop at a caller-supplied byte limit so batches stay bounded.
//! - **View byte arrays** ([`ViewDictionary`]): holds prebuilt 16-byte Arrow
//!   views pointing into dictionary buffers, so gathering copies 16 bytes per
//!   row without touching variable-length payloads.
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
use par1_ir::Mask;
use par1_ir::buffer::SharedBuffer;

use crate::bitpack::{BitPackedSlice, Lane, read_u64_le, with_bit_width};
use crate::buffers::{as_uninit, reserve};
use crate::rle::{HybridDecoder, Run};
use crate::spread::{checked_dense, exact_mask, scatter};

mod bytes;
mod lut;
mod select;
#[cfg(test)]
mod tests;

pub use bytes::{OffsetDictionary, decode_dict_bytes, gather_bytes};
pub use select::{select_dict_dense, select_dict_dense_counted};

/// Indices unpacked at a time from a bit-packed run.
const BLOCK: usize = 256;

/// Slots of a validity whose indices are decoded at a time.
const SPACED_BLOCK: usize = 512;

fn out_of_range(index: u32, len: usize) -> ParquetError {
    ParquetError::General(format!(
        "dictionary index {index} out of a dictionary of {len} values"
    ))
}

fn eof(n: usize) -> ParquetError {
    ParquetError::EOF(format!("dictionary indices end before {n} values"))
}

#[cold]
fn size_overflow(n: usize, width: usize) -> ParquetError {
    ParquetError::General(format!("{n} values of {width} bytes overflow"))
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

/// A dictionary that indices select values from.
trait Source {
    type Out: Copy;
    type Prepared;

    fn len(&self) -> usize;

    /// Prepares reusable lookup state (such as pre-deinterleaved SIMD LUTs)
    /// once per decode or selective gather call.
    fn prepare(&self) -> Self::Prepared;

    /// Whether this source type can ever produce an active SIMD LUT.
    /// Constant-folded per monomorphized `Self`.
    #[inline(always)]
    fn may_use_lut() -> bool {
        false
    }

    /// Whether `prepared` holds an active SIMD LUT for `self`.
    #[inline(always)]
    fn is_prepared_active(_prepared: &Self::Prepared) -> bool {
        false
    }

    /// Total byte footprint of the dictionary table, used to decide whether to
    /// issue software prefetches ahead of sparse gathers.
    #[inline(always)]
    fn table_bytes(&self) -> usize {
        self.len().saturating_mul(size_of::<Self::Out>())
    }

    /// Prefetches dictionary entry `i` into L1 cache.
    ///
    /// # Safety
    ///
    /// `i` is below `self.len()`.
    unsafe fn prefetch_unchecked(&self, i: u32);

    /// The value at `i`.
    ///
    /// # Safety
    ///
    /// `i` is below `self.len()`.
    unsafe fn get_unchecked(&self, i: u32) -> Self::Out;

    /// The value at `i`, or an error if `i` is out of range.
    #[inline(always)]
    fn get(&self, i: u32) -> Result<Self::Out> {
        check_max(i, self.len())?;
        // SAFETY: `i < self.len()`
        Ok(unsafe { self.get_unchecked(i) })
    }

    /// Writes `self[i]` for each index `i` of `indices` to `dst`, using
    /// prepared SIMD LUTs when active or tight inline scalar gather.
    ///
    /// # Safety
    ///
    /// `prepared` was created from `self`, every index in `indices` is
    /// strictly below `self.len()`, and `dst.len() == indices.len()`.
    #[inline(always)]
    unsafe fn gather_slice(
        &self,
        _prepared: &Self::Prepared,
        indices: &[u32],
        dst: &mut [MaybeUninit<Self::Out>],
    ) {
        // SAFETY: as the caller guarantees.
        unsafe { gather_scalar_inline(self, indices, dst) };
    }
}

/// Tight inline scalar gather with no prefetch or manual unroll overhead.
///
/// # Safety
///
/// Every index in `indices` is strictly below `dict.len()`, and
/// `dst.len() == indices.len()`.
#[inline(always)]
unsafe fn gather_scalar_inline<S: Source + ?Sized>(
    dict: &S,
    indices: &[u32],
    dst: &mut [MaybeUninit<S::Out>],
) {
    debug_assert_eq!(indices.len(), dst.len());
    for (d, &i) in dst.iter_mut().zip(indices) {
        // SAFETY: `i < dict.len()` by caller contract.
        d.write(unsafe { dict.get_unchecked(i) });
    }
}

impl<T: Copy + 'static> Source for [T] {
    type Out = T;
    type Prepared = lut::PreparedLut;

    #[inline(always)]
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    #[inline]
    fn prepare(&self) -> lut::PreparedLut {
        lut::PreparedLut::prepare(self)
    }

    #[inline(always)]
    fn may_use_lut() -> bool {
        lut::is_lut_primitive::<T>()
    }

    #[inline(always)]
    fn is_prepared_active(prepared: &lut::PreparedLut) -> bool {
        lut::is_lut_primitive::<T>() && prepared.is_active()
    }

    #[inline(always)]
    unsafe fn prefetch_unchecked(&self, i: u32) {
        // SAFETY: as the caller guarantees
        super::prefetch(unsafe { <[T]>::get_unchecked(self, i as usize) });
    }

    #[inline(always)]
    unsafe fn get_unchecked(&self, i: u32) -> T {
        // SAFETY: as the caller guarantees
        *unsafe { <[T]>::get_unchecked(self, i as usize) }
    }

    #[inline(always)]
    unsafe fn gather_slice(
        &self,
        prepared: &lut::PreparedLut,
        indices: &[u32],
        dst: &mut [MaybeUninit<T>],
    ) {
        // SAFETY: caller guarantees `prepared` matches `self`, every index
        // `< self.len()`, and `dst.len() == indices.len()`.
        if unsafe { lut::try_gather_small_lut(self, prepared, indices, dst) } {
            return;
        }
        // SAFETY: as above.
        unsafe { gather_scalar_inline(self, indices, dst) };
    }
}

/// The views of a [`ViewDictionary`], each long one's buffer index plus
/// `shift`, which cannot overflow.
struct Shifted<'a> {
    views: &'a [u128],
    shift: u32,
}

impl<'a> Shifted<'a> {
    fn new(dict: &'a ViewDictionary, shift: u32) -> Result<Self> {
        // A long view's buffer index is below the number of buffers
        if !dict.buffers.is_empty() && dict.buffers.len() as u64 + u64::from(shift) > 1 << 32 {
            return Err(ParquetError::InvalidInput(format!(
                "buffer index of a dictionary view plus {shift} overflows u32"
            )));
        }
        Ok(Self {
            views: &dict.views,
            shift,
        })
    }
}

impl Source for Shifted<'_> {
    type Out = u128;
    type Prepared = ();

    #[inline(always)]
    fn len(&self) -> usize {
        self.views.len()
    }

    #[inline(always)]
    fn prepare(&self) {}

    #[inline(always)]
    unsafe fn prefetch_unchecked(&self, i: u32) {
        // SAFETY: as the caller guarantees
        super::prefetch(unsafe { self.views.get_unchecked(i as usize) });
    }

    #[inline(always)]
    unsafe fn get_unchecked(&self, i: u32) -> u128 {
        // SAFETY: as the caller guarantees
        let v = *unsafe { self.views.get_unchecked(i as usize) };
        // No carry out of the buffer index, as `new` checked
        let long = u128::from(v as u32 > 12);
        v + ((long * u128::from(self.shift)) << 64)
    }
}

/// Writes `dict[i]` for each index `i` of `indices` to `dst`, as long.
///
/// # Safety
///
/// `prepared` was created from `dict`, every index is below `dict.len()`, and
/// `dst.len() == indices.len()`.
#[inline(always)]
unsafe fn gather_to<S: Source + ?Sized>(
    dict: &S,
    prepared: &S::Prepared,
    indices: &[u32],
    dst: &mut [MaybeUninit<S::Out>],
) {
    // SAFETY: as the caller guarantees.
    unsafe { dict.gather_slice(prepared, indices, dst) };
}

/// Appends `dict[i]` for each index `i` of `indices` to `out`.
fn gather_with<S: Source + ?Sized>(dict: &S, indices: &[u32], out: &mut Vec<S::Out>) -> Result<()> {
    check_indices(indices, dict.len())?;
    let n = indices.len();
    reserve(out, n)?;
    let prepared = dict.prepare();
    // SAFETY: `prepared` came from `dict` and every index is below `dict.len()`.
    unsafe { gather_to(dict, &prepared, indices, &mut out.spare_capacity_mut()[..n]) };
    // SAFETY: the gather initialized the `n` values after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(())
}

/// Appends one value per slot of `validity` to `out`: `dict[i]` for the next
/// index `i` of `indices` at a valid slot, and `S::Out::default()` at a null slot.
fn gather_spaced_with<S: Source + ?Sized>(
    dict: &S,
    indices: &[u32],
    validity: &Mask<'_>,
    out: &mut Vec<S::Out>,
) -> Result<()>
where
    S::Out: Default,
{
    let validity = &checked_dense(validity, indices.len())?;
    check_indices(indices, dict.len())?;
    let len = validity.len();
    reserve(out, len)?;
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<S::Out>();
    // SAFETY: the reserve makes `dst` writable for `len` values; `scatter`
    // reads indices below `valid == indices.len()`, each below `dict.len()`
    unsafe {
        scatter(validity, dst, |k| {
            dict.get_unchecked(*indices.get_unchecked(k))
        });
        out.set_len(out.len() + len);
    }
    Ok(())
}

/// Block gather strategy parameterized across [`decode_to_scalar`] (ZST,
/// zero LUT code) and [`decode_to_lut`] (`W = 1..=6` in-register SIMD LUT).
trait BlockGather<S: Source + ?Sized> {
    /// Writes `dict[i]` for each index `i` of `indices` to `dst`.
    ///
    /// # Safety
    ///
    /// Every index in `indices` is strictly below `dict.len()`, and
    /// `dst.len() == indices.len()`.
    unsafe fn gather(&self, dict: &S, indices: &[u32], dst: &mut [MaybeUninit<S::Out>]);
}

/// Zero-sized scalar gather strategy emitting no LUT dispatch or table state.
struct ScalarGather;

impl<S: Source + ?Sized> BlockGather<S> for ScalarGather {
    #[inline(always)]
    unsafe fn gather(&self, dict: &S, indices: &[u32], dst: &mut [MaybeUninit<S::Out>]) {
        // SAFETY: as the caller guarantees.
        unsafe { gather_scalar_inline(dict, indices, dst) };
    }
}

/// In-register SIMD LUT gather strategy holding a prepared table.
struct LutGather<'a, P>(&'a P);

impl<S: Source + ?Sized> BlockGather<S> for LutGather<'_, S::Prepared> {
    #[inline(always)]
    unsafe fn gather(&self, dict: &S, indices: &[u32], dst: &mut [MaybeUninit<S::Out>]) {
        // SAFETY: caller guarantees `self.0` was created from `dict`, every
        // index is `< dict.len()`, and `dst.len() == indices.len()`.
        unsafe { gather_to(dict, self.0, indices, dst) };
    }
}

/// Loads the `W` (`1..=8`) bytes of one 8-value bit-packed group starting at
/// `byte` into the low `8 * W` bits of a `u64`, using exact fixed-width loads
/// for power-of-two widths and bounded stream overread for odd widths.
///
/// Precondition: `byte + W <= data.len() <= stream.len()` and `data` is the
/// prefix `&stream[..data.len()]`.
#[inline(always)]
fn load_group8_u64<const W: usize>(data: &[u8], stream: &[u8], byte: usize) -> u64 {
    debug_assert!((1..=8).contains(&W));
    debug_assert!(byte + W <= data.len());
    match W {
        1 => u64::from(data[byte]),
        2 => u64::from(u16::from_le_bytes([data[byte], data[byte + 1]])),
        4 => u64::from(u32::from_le_bytes([
            data[byte],
            data[byte + 1],
            data[byte + 2],
            data[byte + 3],
        ])),
        8 => u64::from_le_bytes([
            data[byte],
            data[byte + 1],
            data[byte + 2],
            data[byte + 3],
            data[byte + 4],
            data[byte + 5],
            data[byte + 6],
            data[byte + 7],
        ]),
        _ => read_u64_le(stream, byte),
    }
}

/// Direct single-pass unpack-and-gather for narrow bit widths (`W = 1..=8`),
/// avoiding intermediate `u32` stack buffers and out-of-line bitpack dispatch.
#[inline(always)]
fn gather_packed_narrow<S: Source + ?Sized, const W: usize, const CHECKED: bool>(
    slice: BitPackedSlice<'_>,
    offset: usize,
    dict: &S,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    debug_assert!((1..=8).contains(&W));
    let data = slice.data();
    let stream = slice.stream();
    let dict_len = dict.len();
    let mask = (1u64 << W) - 1;
    let mut pos = offset;
    let mut rest = dst;

    if pos.is_multiple_of(8) && rest.len() >= 8 {
        let first_byte = (pos / 8).saturating_mul(W);
        let groups = (rest.len() / 8).min(data.len().saturating_sub(first_byte) / W);
        if groups > 0 {
            let (body, tail) = rest.split_at_mut(groups * 8);
            if W == 1 && !CHECKED {
                // SAFETY: `!CHECKED` guarantees `(1 << 1) <= dict.len()`.
                let (v0, v1) = unsafe { (dict.get_unchecked(0), dict.get_unchecked(1)) };
                for (g, d) in body.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let b = data[first_byte + g];
                    d[0].write(if (b & 0x01) != 0 { v1 } else { v0 });
                    d[1].write(if (b & 0x02) != 0 { v1 } else { v0 });
                    d[2].write(if (b & 0x04) != 0 { v1 } else { v0 });
                    d[3].write(if (b & 0x08) != 0 { v1 } else { v0 });
                    d[4].write(if (b & 0x10) != 0 { v1 } else { v0 });
                    d[5].write(if (b & 0x20) != 0 { v1 } else { v0 });
                    d[6].write(if (b & 0x40) != 0 { v1 } else { v0 });
                    d[7].write(if (b & 0x80) != 0 { v1 } else { v0 });
                }
            } else {
                for (g, d) in body.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let x = load_group8_u64::<W>(data, stream, first_byte + g * W);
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
                                let m = k0.max(k1).max(k2.max(k3)).max(k4.max(k5).max(k6.max(k7)));
                                return Err(out_of_range(m, dict_len));
                            }
                        } else if W == 1 {
                            if dict_len == 0 || (dict_len == 1 && x != 0) {
                                return Err(out_of_range(u32::from(x != 0), dict_len));
                            }
                        } else {
                            let m = k0.max(k1).max(k2.max(k3)).max(k4.max(k5).max(k6.max(k7)));
                            check_max(m, dict_len)?;
                        }
                    }
                    // SAFETY: if `CHECKED`, `max(k0..=k7) < dict_len`;
                    // otherwise `(1 << W) <= dict_len`.
                    unsafe {
                        d[0].write(dict.get_unchecked(k0));
                        d[1].write(dict.get_unchecked(k1));
                        d[2].write(dict.get_unchecked(k2));
                        d[3].write(dict.get_unchecked(k3));
                        d[4].write(dict.get_unchecked(k4));
                        d[5].write(dict.get_unchecked(k5));
                        d[6].write(dict.get_unchecked(k6));
                        d[7].write(dict.get_unchecked(k7));
                    }
                }
            }
            pos += groups * 8;
            rest = tail;
        }
    }

    for (i, d) in rest.iter_mut().enumerate() {
        let bit = (pos + i) * W;
        let k = ((read_u64_le(data, bit >> 3) >> (bit & 7)) & mask) as u32;
        if CHECKED {
            d.write(dict.get(k)?);
        } else {
            // SAFETY: `!CHECKED` guarantees `(1 << W) <= dict.len()`.
            d.write(unsafe { dict.get_unchecked(k) });
        }
    }
    Ok(())
}

/// Decodes dictionary-encoded values with a compile-time narrow bit width
/// (`W = 1..=8`), hoisting both width dispatch and bounds-check elimination
/// outside the run loop.
fn decode_to_narrow<S: Source + ?Sized, const W: usize>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    if (1usize << W) <= dict.len() {
        decode_to_narrow_loop::<S, W, false>(indices, dict, dst)
    } else {
        decode_to_narrow_loop::<S, W, true>(indices, dict, dst)
    }
}

fn decode_to_narrow_loop<S: Source + ?Sized, const W: usize, const CHECKED: bool>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let n = dst.len();
    let mut rest = dst;
    while !rest.is_empty() {
        let Some(run) = indices.next_run(rest.len())? else {
            return Err(eof(n));
        };
        let k = run.len().min(rest.len());
        let (d, tail) = std::mem::take(&mut rest).split_at_mut(k);
        match run {
            Run::Rle { value, .. } => d.fill(MaybeUninit::new(dict.get(value)?)),
            Run::BitPacked { data, offset, .. } => {
                gather_packed_narrow::<S, W, CHECKED>(data, offset, dict, d)?;
            }
        }
        rest = tail;
    }
    Ok(())
}

/// Writes the values that the next `dst.len()` indices of `indices` select to
/// `dst`; on success every element of `dst` is written.
#[inline]
fn decode_to<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let bit_width = indices.bit_width();
    if size_of::<S::Out>() >= 4 && (1..=8).contains(&bit_width) {
        return with_bit_width!(
            bit_width,
            [1 2 3 4 5 6 7 8],
            W => decode_to_narrow::<S, W>(indices, dict, dst),
            _ => unreachable!()
        );
    }
    if !S::may_use_lut() {
        return decode_to_scalar(indices, dict, dst);
    }
    let prepared = dict.prepare();
    if S::is_prepared_active(&prepared) {
        decode_to_lut(indices, dict, &prepared, dst)
    } else {
        decode_to_scalar(indices, dict, dst)
    }
}

/// Decodes dictionary-encoded values with an active SIMD LUT.
fn decode_to_lut<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    prepared: &S::Prepared,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let n = dst.len();
    let bit_width = indices.bit_width();
    let mut block = [const { MaybeUninit::<u32>::uninit() }; BLOCK];
    let gather = LutGather(prepared);
    let mut rest = dst;
    while !rest.is_empty() {
        let Some(run) = indices.next_run(rest.len())? else {
            return Err(eof(n));
        };

        let k = run.len().min(rest.len());
        let (d, tail) = std::mem::take(&mut rest).split_at_mut(k);
        match run {
            Run::Rle { value, .. } => d.fill(MaybeUninit::new(dict.get(value)?)),
            Run::BitPacked { data, offset, .. } => {
                gather_packed(bit_width, data, offset, dict, &gather, &mut block, d)?
            }
        }

        rest = tail;
    }

    Ok(())
}

/// Decodes dictionary-encoded values without SIMD LUT code, keeping the inner
/// loop compact with inline scalar gather.
fn decode_to_scalar<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let n = dst.len();
    let bit_width = indices.bit_width();
    let mut block = [const { MaybeUninit::<u32>::uninit() }; BLOCK];
    let mut rest = dst;
    while !rest.is_empty() {
        let Some(run) = indices.next_run(rest.len())? else {
            return Err(eof(n));
        };

        let k = run.len().min(rest.len());
        let (d, tail) = std::mem::take(&mut rest).split_at_mut(k);
        match run {
            Run::Rle { value, .. } => d.fill(MaybeUninit::new(dict.get(value)?)),
            Run::BitPacked { data, offset, .. } => {
                gather_packed(bit_width, data, offset, dict, &ScalarGather, &mut block, d)?
            }
        }

        rest = tail;
    }

    Ok(())
}

/// Unpacks `bit_width`-bit indices from `slice` in L1-hot [`BLOCK`] chunks via
/// the shared non-generic bitpack decoder, hoisting the bounds check when the
/// bit width guarantees every index fits in `dict`, and gathers into `dst`.
fn gather_packed<S: Source + ?Sized, G: BlockGather<S>>(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    dict: &S,
    gather: &G,
    block: &mut [MaybeUninit<u32>; BLOCK],
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let guaranteed_in_bounds = bit_width < 32 && (1usize << bit_width) <= dict.len();
    if dst.len() < 32 && (1..=8).contains(&bit_width) {
        return if guaranteed_in_bounds {
            with_bit_width!(
                bit_width,
                [1 2 3 4 5 6 7 8],
                W => gather_packed_narrow::<S, W, false>(slice, offset, dict, dst),
                _ => unreachable!()
            )
        } else {
            with_bit_width!(
                bit_width,
                [1 2 3 4 5 6 7 8],
                W => gather_packed_narrow::<S, W, true>(slice, offset, dict, dst),
                _ => unreachable!()
            )
        };
    }
    if guaranteed_in_bounds {
        for (c, chunk) in dst.chunks_mut(BLOCK).enumerate() {
            let slot = &mut block[..chunk.len()];
            let at = offset + c * BLOCK;
            u32::unpack_stream_uninit::<false>(bit_width, slice, at, slot);
            // SAFETY: `unpack_stream_uninit` initialized every element of `slot`.
            let indices =
                unsafe { std::slice::from_raw_parts(slot.as_ptr().cast::<u32>(), slot.len()) };
            // SAFETY: `bit_width < 32 && (1 << bit_width) <= dict.len()`, so
            // every index is below `dict.len()`.
            unsafe { gather.gather(dict, indices, chunk) };
        }
    } else {
        for (c, chunk) in dst.chunks_mut(BLOCK).enumerate() {
            let slot = &mut block[..chunk.len()];
            let at = offset + c * BLOCK;
            let max = u32::unpack_stream_uninit::<true>(bit_width, slice, at, slot);
            check_max(max, dict.len())?;
            // SAFETY: `unpack_stream_uninit` initialized every element of `slot`.
            let indices =
                unsafe { std::slice::from_raw_parts(slot.as_ptr().cast::<u32>(), slot.len()) };
            // SAFETY: every index is at most `max`, below `dict.len()`.
            unsafe { gather.gather(dict, indices, chunk) };
        }
    }
    Ok(())
}

/// Appends the values that the next `n` indices of `indices` select to `out`.
fn decode_with<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    n: usize,
    out: &mut Vec<S::Out>,
) -> Result<()> {
    reserve(out, n)?;
    let len = out.len();
    decode_to(indices, dict, &mut out.spare_capacity_mut()[..n])?;
    // SAFETY: `decode_to` succeeded, so it wrote the `n` values after the
    // first `len`
    unsafe { out.set_len(len + n) };
    Ok(())
}

/// Writes the next `block.len()` indices of `indices` to `block`, or returns
/// an error unless each is below `len`.
#[inline(always)]
fn decode_checked_block(
    indices: &mut HybridDecoder<'_>,
    len: usize,
    block: &mut [u32],
) -> Result<()> {
    // SAFETY: `decode_to` writes only initialized values
    let max = indices.decode_to::<u32, true>(unsafe { as_uninit(block) })?;
    // The maximum of no index is 0, which an empty dictionary does not hold
    if !block.is_empty() {
        check_max(max, len)?;
    }
    Ok(())
}

/// Appends one value per slot of `validity` to `out`: the value that the next
/// index of `indices` selects at a valid slot, and `S::Out::default()` at a
/// null slot.
fn decode_spaced_with<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    validity: &Mask<'_>,
    out: &mut Vec<S::Out>,
) -> Result<()>
where
    S::Out: Default,
{
    let len = validity.len();
    reserve(out, len)?;
    let start = out.len();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<S::Out>();
    #[cfg(target_arch = "x86_64")]
    if crate::spread::spreads_vectors::<S::Out>() {
        // SAFETY: `dst` is writable for the `len` slots after the reserve
        unsafe { decode_dense_spaced(indices, dict, validity, dst)? };
        // SAFETY: the decode initialized the `len` slots after the length
        unsafe { out.set_len(start + len) };
        return Ok(());
    }
    let mut block = [0u32; SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part)?;
        let block = &mut block[..part.valid_count()];
        decode_checked_block(indices, dict.len(), block)?;
        // SAFETY: `dst` is writable for the `len` slots after the reserve, of
        // which `part` covers `at..at + part.len()`; `scatter` reads indices
        // below `part.valid_count() == block.len()`, each within `dict`
        unsafe {
            scatter(&part, dst.add(at), |k| {
                dict.get_unchecked(*block.get_unchecked(k))
            });
        }
        at += part.len();
    }

    // SAFETY: the loop initialized the `len` slots after the length
    unsafe { out.set_len(start + len) };
    Ok(())
}

/// [`decode_spaced_with`] a block of slots at a time: the values of its
/// valid slots decoded to a buffer as [`decode_to`] does (an RLE run of
/// indices a fill), then spread to `dst`, which beats gathering at each
/// valid slot where [`crate::spread::scatter_dense`] spreads a vector at a time.
///
/// # Safety
///
/// `dst` is writable for `validity.len()` values; on success every one is
/// written.
#[cfg(target_arch = "x86_64")]
unsafe fn decode_dense_spaced<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    validity: &Mask<'_>,
    dst: *mut S::Out,
) -> Result<()>
where
    S::Out: Default,
{
    let len = validity.len();
    let mut buf = [const { MaybeUninit::<S::Out>::uninit() }; SPACED_BLOCK];
    let mut at = 0;
    let bit_width = indices.bit_width();
    if size_of::<S::Out>() >= 4 && (1..=8).contains(&bit_width) {
        return with_bit_width!(
            bit_width,
            [1 2 3 4 5 6 7 8],
            W => {
                if (1usize << W) <= dict.len() {
                    while at < len {
                        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
                        let part = exact_mask(&part)?;
                        let dense = &mut buf[..part.valid_count()];
                        decode_to_narrow_loop::<S, W, false>(indices, dict, dense)?;
                        // SAFETY: `dst` is writable for `len` slots, of which `part`
                        // covers `at..at + part.len()`; `decode_to_narrow_loop` wrote
                        // every slot of `dense`.
                        unsafe {
                            crate::spread::scatter_dense(&part, dst.add(at), dense.as_ptr().cast());
                        }
                        at += part.len();
                    }
                } else {
                    while at < len {
                        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
                        let part = exact_mask(&part)?;
                        let dense = &mut buf[..part.valid_count()];
                        decode_to_narrow_loop::<S, W, true>(indices, dict, dense)?;
                        // SAFETY: as above.
                        unsafe {
                            crate::spread::scatter_dense(&part, dst.add(at), dense.as_ptr().cast());
                        }
                        at += part.len();
                    }
                }
                Ok(())
            },
            _ => unreachable!()
        );
    }
    if S::may_use_lut() {
        let prepared = dict.prepare();
        if S::is_prepared_active(&prepared) {
            while at < len {
                let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
                let part = exact_mask(&part)?;
                let dense = &mut buf[..part.valid_count()];
                decode_to_lut(indices, dict, &prepared, dense)?;
                // SAFETY: `dst` is writable for the `len` slots, of which `part`
                // covers `at..at + part.len()`; `decode_to_lut` wrote the
                // `part.valid_count()` dense values.
                unsafe { crate::spread::scatter_dense(&part, dst.add(at), dense.as_ptr().cast()) };
                at += part.len();
            }
            return Ok(());
        }
    }
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part)?;
        let dense = &mut buf[..part.valid_count()];
        decode_to_scalar(indices, dict, dense)?;
        // SAFETY: `dst` is writable for the `len` slots, of which `part`
        // covers `at..at + part.len()`; `decode_to_scalar` wrote the
        // `part.valid_count()` dense values.
        unsafe { crate::spread::scatter_dense(&part, dst.add(at), dense.as_ptr().cast()) };
        at += part.len();
    }
    Ok(())
}

/// Appends `dict[i]` for each index `i` of `indices` to `out`.
pub fn gather<T: Copy + 'static>(dict: &[T], indices: &[u32], out: &mut Vec<T>) -> Result<()> {
    gather_with(dict, indices, out)
}

/// Appends one value per slot of `validity` to `out`: `dict[i]` for the next
/// index `i` of `indices` at a valid slot, and `T::default()` at a null slot.
///
/// Returns an error unless `indices` has one index per valid slot, each
/// below `dict.len()`.
pub fn gather_spaced<T: Copy + Default + 'static>(
    dict: &[T],
    indices: &[u32],
    validity: &Mask<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    gather_spaced_with(dict, indices, validity, out)
}

/// Appends the values that the next `n` indices of `indices` select from
/// `dict` to `out`.
pub fn decode_dict<T: Copy + 'static>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    n: usize,
    out: &mut Vec<T>,
) -> Result<()> {
    decode_with(indices, dict, n, out)
}

/// Appends one value per slot of `validity` to `out`: the value of `dict` that
/// the next index of `indices` selects at a valid slot, and `T::default()` at
/// a null slot.
pub fn decode_dict_spaced<T: Copy + Default + 'static>(
    indices: &mut HybridDecoder<'_>,
    dict: &[T],
    validity: &Mask<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    decode_spaced_with(indices, dict, validity, out)
}

/// Appends the values that the next `n` indices of `indices` select from
/// `dict`, the values of `width` bytes of a `FIXED_LEN_BYTE_ARRAY` dictionary
/// back to back, to `out`, the values buffer of a `FixedSizeBinary` array.
///
/// The usual widths (2, 4, 8, 12, 16 and 32 bytes) gather as fixed-size
/// arrays, the others a block of indices at a time. Returns an error if
/// `width` is 0.
pub fn decode_dict_fixed(
    indices: &mut HybridDecoder<'_>,
    dict: &[u8],
    width: usize,
    n: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    fn arrays<const N: usize>(
        indices: &mut HybridDecoder<'_>,
        dict: &[u8],
        n: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let bytes = n.checked_mul(N).ok_or_else(|| size_overflow(n, N))?;
        reserve(out, bytes)?;
        let len = out.len();
        let dst = out
            .spare_capacity_mut()
            .as_mut_ptr()
            .cast::<MaybeUninit<[u8; N]>>();
        // SAFETY: the reserve makes the spare capacity hold `bytes = n * N`
        // bytes, which are `n` arrays of `N` bytes, of alignment 1
        let dst = unsafe { std::slice::from_raw_parts_mut(dst, n) };
        decode_to(indices, dict.as_chunks::<N>().0, dst)?;
        // SAFETY: `decode_to` succeeded, so it wrote the `bytes` after `len`
        unsafe { out.set_len(len + bytes) };
        Ok(())
    }

    match width {
        0 => Err(ParquetError::InvalidInput(
            "fixed-size values of 0 bytes".to_string(),
        )),
        2 => arrays::<2>(indices, dict, n, out),
        4 => arrays::<4>(indices, dict, n, out),
        8 => arrays::<8>(indices, dict, n, out),
        12 => arrays::<12>(indices, dict, n, out),
        16 => arrays::<16>(indices, dict, n, out),
        32 => arrays::<32>(indices, dict, n, out),
        w => {
            let entries = dict.len() / w;
            let bytes = n.checked_mul(w).ok_or_else(|| size_overflow(n, w))?;
            reserve(out, bytes)?;
            let len = out.len();
            let mut block = [0u32; BLOCK];
            let mut left = n;
            while left > 0 {
                let block = &mut block[..left.min(BLOCK)];
                if let Err(e) = decode_checked_block(indices, entries, block) {
                    out.truncate(len);
                    return Err(e);
                }
                for &i in &*block {
                    // Below `entries`, so `(i + 1) * w <= dict.len()`
                    let at = i as usize * w;
                    out.extend_from_slice(&dict[at..at + w]);
                }
                left -= block.len();
            }
            Ok(())
        }
    }
}

/// A dictionary of byte arrays stored as validated views into buffers.
#[derive(Debug, Clone)]
pub struct ViewDictionary {
    views: Vec<u128>,
    buffers: Vec<SharedBuffer>,
}

impl ViewDictionary {
    /// Decodes `n` PLAIN byte-array dictionary entries from `page` directly
    /// into a validated [`ViewDictionary`] without a second validation pass.
    ///
    /// Retains `page` in [`Self::buffers`] only when at least one entry exceeds
    /// the 12-byte inline limit.
    pub fn from_plain_buffer(page: SharedBuffer, n: usize, utf8: bool) -> Result<Self> {
        let mut views = Vec::new();
        let (_, long) =
            crate::plain::decode_bytes::decode_views_long(page.bytes(), n, utf8, 0, 0, &mut views)?;
        let buffers = if long { vec![page] } else { Vec::new() };
        Ok(Self { views, buffers })
    }

    /// Builds a dictionary of `views` into `buffers`. Inline views must
    /// have zeros past the value. Long views must fit in their buffer
    /// and start with the stored prefix.
    pub fn try_new(views: Vec<u128>, buffers: Vec<SharedBuffer>) -> Result<Self> {
        let slices: Vec<&[u8]> = buffers.iter().map(SharedBuffer::bytes).collect();
        for (i, &v) in views.iter().enumerate() {
            let len = v as u32;
            let ok = if len <= 12 {
                len == 12 || v >> (32 + 8 * len) == 0
            } else {
                let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                slices
                    .get(b)
                    .and_then(|buf| buf.get(at..at.checked_add(len as usize)?))
                    .is_some_and(|value| value[..4] == ((v >> 32) as u32).to_le_bytes())
            };
            if !ok {
                return Err(ParquetError::InvalidInput(format!(
                    "dictionary view {i} is invalid for its {} buffers",
                    buffers.len()
                )));
            }
        }
        Ok(Self { views, buffers })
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
    pub fn into_parts(self) -> (Vec<u128>, Vec<SharedBuffer>) {
        (self.views, self.buffers)
    }

    /// The data buffers the views point into.
    pub fn buffers(&self) -> &[SharedBuffer] {
        &self.buffers
    }
}

/// The views of `dict` as they are, if shifting them by `shift` changes
/// none: by 0, or when no view points into a buffer.
#[inline]
fn unshifted(dict: &ViewDictionary, shift: u32) -> Option<&[u128]> {
    (shift == 0 || dict.buffers.is_empty()).then_some(&dict.views[..])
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
    match unshifted(dict, shift) {
        Some(views) => gather_with(views, indices, out),
        None => gather_with(&Shifted::new(dict, shift)?, indices, out),
    }
}

/// Appends the views of `dict` that the next `n` indices of `indices` select
/// to `out`, their buffer indices shifted as in [`gather_views`].
pub fn decode_dict_views(
    indices: &mut HybridDecoder<'_>,
    dict: &ViewDictionary,
    shift: u32,
    n: usize,
    out: &mut Vec<u128>,
) -> Result<()> {
    match unshifted(dict, shift) {
        Some(views) => decode_with(indices, views, n, out),
        None => decode_with(indices, &Shifted::new(dict, shift)?, n, out),
    }
}

/// Appends one view per slot of `validity` to `out`: the view of `dict` that
/// the next index of `indices` selects, shifted as in [`gather_views`], at a
/// valid slot, and the empty view at a null slot.
pub fn decode_dict_views_spaced(
    indices: &mut HybridDecoder<'_>,
    dict: &ViewDictionary,
    shift: u32,
    validity: &Mask<'_>,
    out: &mut Vec<u128>,
) -> Result<()> {
    match unshifted(dict, shift) {
        Some(views) => decode_spaced_with(indices, views, validity, out),
        None => decode_spaced_with(indices, &Shifted::new(dict, shift)?, validity, out),
    }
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
    select_dict_views_dense_counted(
        indices,
        dict,
        shift,
        mask_words,
        mask_bit_offset,
        len,
        None,
        out,
    )
}

/// Like [`select_dict_views_dense`], skipping the upfront popcount scan when
/// the caller already knows `known_selected`.
#[expect(
    clippy::too_many_arguments,
    reason = "kernel mirror of select_dict_views_dense with optional precomputed count"
)]
pub fn select_dict_views_dense_counted(
    indices: &mut HybridDecoder<'_>,
    dict: &ViewDictionary,
    shift: u32,
    mask_words: &[u64],
    mask_bit_offset: usize,
    len: usize,
    known_selected: Option<usize>,
    out: &mut Vec<u128>,
) -> Result<usize> {
    match unshifted(dict, shift) {
        Some(views) => select::select_dict_dense_with(
            indices,
            views,
            mask_words,
            mask_bit_offset,
            len,
            known_selected,
            out,
        ),
        None => select::select_dict_dense_with(
            indices,
            &Shifted::new(dict, shift)?,
            mask_words,
            mask_bit_offset,
            len,
            known_selected,
            out,
        ),
    }
}
