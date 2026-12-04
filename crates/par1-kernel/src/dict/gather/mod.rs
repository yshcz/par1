//! Dictionary gather: the values of a decoded dictionary page selected by the
//! indices of a data page, appended to column buffers under the
//! [decoding contract](crate#decoding-contract).
//!
//! The fused kernels [`decode_dict`], [`decode_dict_spaced`],
//! [`decode_dict_views`], [`decode_dict_views_spaced`] and [`decode_dict_bytes`]
//! read the indices from a [`HybridDecoder`] and append the values they select:
//! an RLE run is one bounds check and a fill, and a bit-packed run is unpacked
//! a block at a time with its maximum computed in the same pass, checked
//! against the dictionary length, then gathered without a check per value.
//! [`gather`], [`gather_spaced`], [`gather_views`] and [`gather_bytes`] do the
//! same for a slice of indices, with one maximum over the slice.
//!
//! A dictionary of fixed-width values is a slice. A dictionary of byte arrays
//! is checked once, when it is built from the dictionary page: an
//! [`OffsetDictionary`], offsets into one values buffer, gathers to offsets and
//! values by copying bytes. A [`ViewDictionary`] holds views into data
//! buffers and gathers by copying 16 bytes a value. A gather to offsets
//! takes as many values as fit a byte limit and the offset type, so a
//! reader can cut batches by size.
//!
//! An RLE run of a few bytes selects up to `2^31 - 1` values, so callers bound
//! the counts they ask for, and the length of a validity, by their batch size.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Mask;
use par1_ir::buffer::SharedBuffer;

#[cfg(target_arch = "x86_64")]
use crate::bitpack::avx2::{self, MAX_WIDTH};
use crate::bitpack::{
    BitPackedSlice, Lanes, Whole32, unpack_into, unpack32, unpack32_with, with_bit_width,
};
use crate::buffers::{as_uninit, reserve};
use crate::rle::{HybridDecoder, Run};
use crate::spread::{checked_dense, exact_mask, scatter};

mod bytes;
mod select;
#[cfg(test)]
mod tests;

pub use bytes::{OffsetDictionary, decode_dict_bytes, gather_bytes};
pub use select::select_dict_dense;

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

    fn len(&self) -> usize;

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
}

impl<T: Copy> Source for [T] {
    type Out = T;

    #[inline(always)]
    fn len(&self) -> usize {
        <[T]>::len(self)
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

    #[inline(always)]
    fn len(&self) -> usize {
        self.views.len()
    }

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
/// Every index is below `dict.len()`.
#[inline(always)]
unsafe fn gather_to<S: Source + ?Sized>(
    dict: &S,
    indices: &[u32],
    dst: &mut [MaybeUninit<S::Out>],
) {
    for (d, &i) in dst.iter_mut().zip(indices) {
        // SAFETY: as the caller guarantees
        d.write(unsafe { dict.get_unchecked(i) });
    }
}

/// Appends `dict[i]` for each index `i` of `indices` to `out`.
fn gather_with<S: Source + ?Sized>(dict: &S, indices: &[u32], out: &mut Vec<S::Out>) -> Result<()> {
    check_indices(indices, dict.len())?;
    let n = indices.len();
    reserve(out, n)?;
    // SAFETY: every index is below `dict.len()`
    unsafe { gather_to(dict, indices, &mut out.spare_capacity_mut()[..n]) };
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

/// Writes the values that the next `dst.len()` indices of `indices` select to
/// `dst`; on success every element of `dst` is written.
fn decode_to<S: Source + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &S,
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let n = dst.len();
    let bit_width = indices.bit_width();
    let mut block = [0u32; BLOCK];
    let mut rest = dst;
    while !rest.is_empty() {
        let Some(run) = indices.next_run(rest.len())? else {
            return Err(eof(n));
        };

        let k = run.len().min(rest.len());
        let (d, tail) = std::mem::take(&mut rest).split_at_mut(k);
        match run {
            Run::Rle { value, .. } => d.fill(MaybeUninit::new(dict.get(value)?)),
            Run::BitPacked { data, offset, .. } => with_bit_width!(
                bit_width,
                [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32],
                W => gather_packed::<W, S>(data, offset, dict, &mut block, d)?,
                _ => gather_blocks(bit_width, data.data(), offset, dict, &mut block, d)?
            ),
        }

        rest = tail;
    }

    Ok(())
}

/// Writes the values that the indices `offset..offset + dst.len()` of the
/// `W`-bit indices packed in `slice` select to `dst`: from the first at a
/// multiple of 8, a group of 32 indices at a time, unpacked straight to the
/// gather.
///
/// Up to 12 bits, the groups of a block are unpacked to `block` on the stack
/// first (which vectorizes), checked with one maximum and gathered from
/// there; wider, each group is unpacked and checked in registers and gathered
/// at once, which keeps more loads of a dictionary too large for the L1 cache
/// in flight. The threshold between the two was chosen by measurement. On
/// x86_64 with AVX2, the groups of up to 25 bits are unpacked to `block` 8
/// at a time ([`crate::bitpack::avx2`]), which beats both.
///
/// The indices before the first group and after the last (fewer than 32
/// each) are unpacked with the group of 32 that holds them, read from
/// `slice.stream()`, when it has its bytes.
#[inline(always)]
fn gather_packed<const W: usize, S: Source + ?Sized>(
    slice: BitPackedSlice<'_>,
    offset: usize,
    dict: &S,
    block: &mut [u32; BLOCK],
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let data = slice.data();
    let w = Whole32::new::<W>(data, offset, dst.len());
    let (head, rest) = dst.split_at_mut(w.head);
    let (groups, tail) = rest.split_at_mut(32 * w.groups);
    gather_part::<W, S>(slice, offset, dict, block, head)?;
    let mut bytes = w.bytes::<W>();
    // The groups unpacked a vector at a time, when the stream has the 16
    // bytes past them that the loads read
    #[cfg(target_arch = "x86_64")]
    {
        let stream = slice.stream();
        let first = (offset + w.head) / 8 * W;
        if W <= MAX_WIDTH && avx2::unpacks(stream, first, W, 32 * w.groups) {
            for (c, d) in groups.chunks_mut(BLOCK).enumerate() {
                let block = &mut block[..d.len()];
                // SAFETY: AVX2 is available, and `stream` starts where `data`
                // does (enforced by `BitPackedSlice`) with 16 slack bytes past
                // the chunk's groups.
                let max = unsafe {
                    avx2::unpack_max::<W>(stream[first + c * BLOCK / 8 * W..].as_ptr(), block)
                };
                check_max(max, dict.len())?;
                // SAFETY: every index is at most `max`, below `dict.len()`
                unsafe { gather_to(dict, block, d) };
            }
            return gather_part::<W, S>(slice, w.tail_offset, dict, block, tail);
        }
    }
    if W <= 12 {
        for d in groups.chunks_mut(BLOCK) {
            let block = &mut block[..d.len()];
            for (b, src) in block.as_chunks_mut::<32>().0.iter_mut().zip(&mut bytes) {
                unpack32_with::<W>(src, |i, v| b[i] = v);
            }
            check_indices(block, dict.len())?;
            // SAFETY: every index is below `dict.len()`
            unsafe { gather_to(dict, block, d) };
        }
    } else {
        for (d, src) in groups.as_chunks_mut::<32>().0.iter_mut().zip(bytes) {
            let indices = unpack32::<W>(src);
            let mut lanes = Lanes::default();
            lanes.add(&indices);
            check_max(lanes.max(), dict.len())?;
            // SAFETY: every index is at most the maximum, below `dict.len()`
            unsafe { gather_to(dict, &indices, d) };
        }
    }
    gather_part::<W, S>(slice, w.tail_offset, dict, block, tail)
}

/// Writes the values that the fewer than 32 indices `offset..offset +
/// dst.len()` of the `W`-bit indices packed in `slice` select to `dst`, all
/// within the group of 8 of `offset` and the 3 after it. The group of 32 from
/// there is unpacked from `slice.stream()` if it has its bytes; the indices
/// after those of `dst` are not used, nor checked.
#[inline(always)]
fn gather_part<const W: usize, S: Source + ?Sized>(
    slice: BitPackedSlice<'_>,
    offset: usize,
    dict: &S,
    block: &mut [u32; BLOCK],
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let (byte, skip) = ((offset / 8).saturating_mul(W), offset % 8);
    let group = byte
        .checked_add(4 * W)
        .and_then(|end| slice.stream().get(byte..end))
        .filter(|_| skip + dst.len() <= 32);
    let Some(group) = group else {
        return gather_blocks(W as u8, slice.data(), offset, dict, block, dst);
    };
    let unpacked = unpack32::<W>(group);
    let indices = &unpacked[skip..skip + dst.len()];
    check_indices(indices, dict.len())?;
    // SAFETY: every index is below `dict.len()`
    unsafe { gather_to(dict, indices, dst) };
    Ok(())
}

/// [`gather_packed`] at any bit width, a block of indices at a time.
fn gather_blocks<S: Source + ?Sized>(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    dict: &S,
    block: &mut [u32; BLOCK],
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    for (c, chunk) in dst.chunks_mut(BLOCK).enumerate() {
        let block = &mut block[..chunk.len()];
        let at = offset + c * BLOCK;
        let max = unpack_into::<u32, true>(bit_width, data, at, block);
        check_max(max, dict.len())?;
        // SAFETY: every index is at most `max`, the largest `unpack_into`
        // wrote, which is below `dict.len()`
        unsafe { gather_to(dict, block, chunk) };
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
    let mut buf = [MaybeUninit::<S::Out>::uninit(); SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.window(at, (len - at).min(SPACED_BLOCK))?;
        let part = exact_mask(&part)?;
        let dense = &mut buf[..part.valid_count()];
        decode_to(indices, dict, dense)?;
        // SAFETY: `dst` is writable for the `len` slots, of which `part`
        // covers `at..at + part.len()`; `decode_to` wrote the
        // `part.valid_count()` dense values
        unsafe { crate::spread::scatter_dense(&part, dst.add(at), dense.as_ptr().cast()) };
        at += part.len();
    }
    Ok(())
}

/// Appends `dict[i]` for each index `i` of `indices` to `out`.
pub fn gather<T: Copy>(dict: &[T], indices: &[u32], out: &mut Vec<T>) -> Result<()> {
    gather_with(dict, indices, out)
}

/// Appends one value per slot of `validity` to `out`: `dict[i]` for the next
/// index `i` of `indices` at a valid slot, and `T::default()` at a null slot.
///
/// Returns an error unless `indices` has one index per valid slot, each
/// below `dict.len()`.
pub fn gather_spaced<T: Copy + Default>(
    dict: &[T],
    indices: &[u32],
    validity: &Mask<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    gather_spaced_with(dict, indices, validity, out)
}

/// Appends the values that the next `n` indices of `indices` select from
/// `dict` to `out`.
pub fn decode_dict<T: Copy>(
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
pub fn decode_dict_spaced<T: Copy + Default>(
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
    /// Builds a dictionary of `views` into `buffers`. Inline views must
    /// have zeros past the value. Long views must fit in their buffer
    /// and start with the stored prefix.
    pub fn try_new(views: Vec<u128>, buffers: Vec<SharedBuffer>) -> Result<Self> {
        for (i, &v) in views.iter().enumerate() {
            let len = v as u32;
            let ok = if len <= 12 {
                len == 12 || v >> (32 + 8 * len) == 0
            } else {
                let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                buffers
                    .get(b)
                    .and_then(|buf| buf.bytes().get(at..at.checked_add(len as usize)?))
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
    match unshifted(dict, shift) {
        Some(views) => {
            select::select_dict_dense_with(indices, views, mask_words, mask_bit_offset, len, out)
        }
        None => select::select_dict_dense_with(
            indices,
            &Shifted::new(dict, shift)?,
            mask_words,
            mask_bit_offset,
            len,
            out,
        ),
    }
}
