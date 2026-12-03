//! Dictionary gather: the values of a decoded dictionary page selected by the
//! indices of a data page, appended to the buffers of an Arrow array, under the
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
//! values by copying the bytes, and a [`ViewDictionary`], Arrow views into data
//! buffers, gathers to views by copying 16 bytes a value. A gather to offsets
//! takes as many values as fit a byte limit and the offset type, so that a
//! reader can cut batches by size.
//!
//! An RLE run of a few bytes selects up to `2^31 - 1` values, so callers bound
//! the counts they ask for, and the length of a validity, by their batch size.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;
use par1_ir::buffer::SharedBuffer;

#[cfg(target_arch = "x86_64")]
use crate::bitpack::avx2::{self, MAX_WIDTH};
use crate::bitpack::{Lanes, Whole32, unpack_into, unpack32, unpack32_with, with_bit_width};
use crate::buffers::{ByteOut, as_uninit, offset_room, reserve};
use crate::rle::{HybridDecoder, Run};
use crate::spread::{Validity, scatter};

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
    validity: &Validity<'_>,
    out: &mut Vec<S::Out>,
) -> Result<()>
where
    S::Out: Default,
{
    if indices.len() != validity.valid() {
        return Err(ParquetError::InvalidInput(format!(
            "{} dictionary indices for {} valid slots",
            indices.len(),
            validity.valid()
        )));
    }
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
        let Some((run, stream)) = indices.next_run_in_stream(rest.len())? else {
            return Err(eof(n));
        };

        let k = run.len().min(rest.len());
        let (d, tail) = std::mem::take(&mut rest).split_at_mut(k);
        match run {
            Run::Rle { value, .. } => d.fill(MaybeUninit::new(dict.get(value)?)),
            Run::BitPacked { data, offset, .. } => with_bit_width!(
                bit_width,
                [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32],
                W => gather_packed::<W, S>(data, stream, offset, dict, &mut block, d)?,
                _ => gather_blocks(bit_width, data, offset, dict, &mut block, d)?
            ),
        }

        rest = tail;
    }

    Ok(())
}

/// Writes the values that the indices `offset..offset + dst.len()` of the
/// `W`-bit indices packed in `data` select to `dst`: from the first at a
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
/// `stream`, the stream from the start of `data` on, when it has its bytes.
#[inline(always)]
fn gather_packed<const W: usize, S: Source + ?Sized>(
    data: &[u8],
    stream: &[u8],
    offset: usize,
    dict: &S,
    block: &mut [u32; BLOCK],
    dst: &mut [MaybeUninit<S::Out>],
) -> Result<()> {
    let w = Whole32::new::<W>(data, offset, dst.len());
    let (head, rest) = dst.split_at_mut(w.head);
    let (groups, tail) = rest.split_at_mut(32 * w.groups);
    gather_part::<W, S>(data, stream, offset, dict, block, head)?;
    let mut bytes = w.bytes::<W>();
    // The groups unpacked a vector at a time, when the stream has the 16
    // bytes past them that the loads read
    #[cfg(target_arch = "x86_64")]
    let first = (offset + w.head) / 8 * W;
    #[cfg(target_arch = "x86_64")]
    if W <= MAX_WIDTH && avx2::unpacks(stream, first, W, 32 * w.groups) {
        for (c, d) in groups.chunks_mut(BLOCK).enumerate() {
            let block = &mut block[..d.len()];
            // SAFETY: AVX2 is available, and the stream has the bytes of
            // the chunk's groups, from `first` plus those before, and 16
            // more
            let max = unsafe {
                avx2::unpack_max::<W>(stream[first + c * BLOCK / 8 * W..].as_ptr(), block)
            };
            check_max(max, dict.len())?;
            // SAFETY: every index is at most `max`, below `dict.len()`
            unsafe { gather_to(dict, block, d) };
        }
        return gather_part::<W, S>(data, stream, w.tail_offset, dict, block, tail);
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
    gather_part::<W, S>(data, stream, w.tail_offset, dict, block, tail)
}

/// Writes the values that the fewer than 32 indices `offset..offset +
/// dst.len()` of the `W`-bit indices packed in `data` select to `dst`, all
/// within the group of 8 of `offset` and the 3 after it. The group of 32 from
/// there is unpacked from `stream`, of which `data` is the front, if it has
/// its bytes; the indices after those of `dst` are not used, nor checked.
#[inline(always)]
fn gather_part<const W: usize, S: Source + ?Sized>(
    data: &[u8],
    stream: &[u8],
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
        .and_then(|end| stream.get(byte..end))
        .filter(|_| skip + dst.len() <= 32);
    let Some(group) = group else {
        return gather_blocks(W as u8, data, offset, dict, block, dst);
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
    validity: &Validity<'_>,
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
        let part = validity.slice(at, (len - at).min(SPACED_BLOCK));
        let block = &mut block[..part.valid()];
        decode_checked_block(indices, dict.len(), block)?;
        // SAFETY: `dst` is writable for the `len` slots after the reserve, of
        // which `part` covers `at..at + part.len()`; `scatter` reads indices
        // below `part.valid() == block.len()`, each below `dict.len()`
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
    validity: &Validity<'_>,
    dst: *mut S::Out,
) -> Result<()>
where
    S::Out: Default,
{
    let len = validity.len();
    let mut buf = [MaybeUninit::<S::Out>::uninit(); SPACED_BLOCK];
    let mut at = 0;
    while at < len {
        let part = validity.slice(at, (len - at).min(SPACED_BLOCK));
        let dense = &mut buf[..part.valid()];
        decode_to(indices, dict, dense)?;
        // SAFETY: `dst` is writable for the `len` slots, of which `part`
        // covers `at..at + part.len()`; `decode_to` wrote the
        // `part.valid()` dense values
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
    validity: &Validity<'_>,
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
    validity: &Validity<'_>,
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

/// A dictionary of byte array values, the Arrow views `views` into the data
/// buffers `buffers`, whose views are checked once.
#[derive(Debug, Clone)]
pub struct ViewDictionary {
    views: Vec<u128>,
    buffers: Vec<SharedBuffer>,
}

impl ViewDictionary {
    /// The dictionary of `views` into `buffers`, or an error unless every view
    /// is valid for an Arrow view array: an inline view has zeros past its
    /// value, and a long one lies within its buffer and starts with its prefix.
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

    /// Arrow view descriptors for each dictionary entry.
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
    validity: &Validity<'_>,
    out: &mut Vec<u128>,
) -> Result<()> {
    match unshifted(dict, shift) {
        Some(views) => decode_spaced_with(indices, views, validity, out),
        None => decode_spaced_with(indices, &Shifted::new(dict, shift)?, validity, out),
    }
}

/// A dictionary of byte array values, `values[offsets[i]..offsets[i + 1]]`,
/// whose offsets are checked once.
#[derive(Debug, Clone)]
pub struct OffsetDictionary<O: Offset> {
    offsets: Vec<O>,
    values: SharedBuffer,
    /// The length of every value, if they all have the same, of at least
    /// one byte.
    width: Option<usize>,
}

impl<O: Offset> OffsetDictionary<O> {
    /// The dictionary of `offsets` into `values`, such as those
    /// [`crate::plain::decode_bytes::decode_offsets`] decodes from a dictionary
    /// page, or an error unless there is at least one offset and the offsets
    /// ascend within `values`.
    pub fn try_new(offsets: Vec<O>, values: impl Into<SharedBuffer>) -> Result<Self> {
        let values = values.into();
        // A negative offset is above any length as a `usize`
        let first = match &*offsets {
            [a, b, ..] => b.as_usize().wrapping_sub(a.as_usize()),
            _ => 0,
        };
        let (ascending, equal) = offsets.windows(2).fold((true, true), |(ok, eq), w| {
            let (a, b) = (w[0].as_usize(), w[1].as_usize());
            (ok & (a <= b), eq & (b.wrapping_sub(a) == first))
        });
        if !ascending || offsets.last().is_none_or(|o| o.as_usize() > values.len()) {
            return Err(ParquetError::InvalidInput(
                "dictionary offsets out of its values".to_string(),
            ));
        }
        Ok(Self {
            offsets,
            values,
            width: (equal && first > 0).then_some(first),
        })
    }

    /// Number of entries in the dictionary.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Whether the dictionary has no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Offset buffer delimiting each dictionary entry in [`Self::values`].
    pub fn offsets(&self) -> &[O] {
        &self.offsets
    }

    /// Concatenated raw bytes of all dictionary entries.
    pub fn values(&self) -> &[u8] {
        self.values.bytes()
    }

    /// Takes ownership of the offsets and their shared data buffer.
    pub fn into_parts(self) -> (Vec<O>, SharedBuffer) {
        (self.offsets, self.values)
    }

    /// The offsets and the values, as slices that a loop keeps in registers
    /// while it stores bytes, which may alias the fields of `self`.
    #[inline(always)]
    fn parts(&self) -> Parts<'_, O> {
        Parts {
            offsets: &self.offsets,
            values: self.values.bytes(),
        }
    }

    /// The same dictionary as views into its values buffer, the only buffer
    /// of the result, or an error if a value of more than 12 bytes starts past
    /// `u32::MAX`.
    pub fn to_views(&self) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        reserve(&mut views, self.len())?;
        let values = self.values();
        for w in self.offsets.windows(2) {
            let (start, end) = (w[0].as_usize(), w[1].as_usize());
            let v = &values[start..end];
            let view = if v.len() <= 12 {
                let mut b = [0u8; 16];
                b[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());
                b[4..4 + v.len()].copy_from_slice(v);
                u128::from_le_bytes(b)
            } else {
                let (Ok(at), Ok(len)) = (u32::try_from(start), u32::try_from(v.len())) else {
                    return Err(ParquetError::General(format!(
                        "dictionary value at {start} past the u32 offsets of views"
                    )));
                };
                let head = u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                u128::from(len) | (u128::from(head) << 32) | (u128::from(at) << 96)
            };
            views.push(view);
        }
        Ok(ViewDictionary {
            views,
            buffers: vec![self.values.clone()],
        })
    }
}

/// The offsets and values of an [`OffsetDictionary`].
#[derive(Clone, Copy)]
struct Parts<'a, O> {
    offsets: &'a [O],
    values: &'a [u8],
}

impl<O: Offset> Parts<'_, O> {
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The bytes of `values` from the start of value `i`, and its length.
    ///
    /// # Safety
    ///
    /// `i` is below `self.len()`.
    #[inline(always)]
    unsafe fn value_unchecked(&self, i: u32) -> (&[u8], usize) {
        let i = i as usize;
        // SAFETY: `i + 1` is an offset, as the caller guarantees, and the
        // offsets ascend within `values`, as `OffsetDictionary::try_new`
        // checked
        unsafe {
            let start = self.offsets.get_unchecked(i).as_usize();
            let end = self.offsets.get_unchecked(i + 1).as_usize();
            (self.values.get_unchecked(start..), end - start)
        }
    }

    /// [`Self::value_unchecked`], or an error if `i` is out of range.
    #[inline(always)]
    fn value(&self, i: u32) -> Result<(&[u8], usize)> {
        check_max(i, self.len())?;
        // SAFETY: `i < self.len()`
        Ok(unsafe { self.value_unchecked(i) })
    }
}

/// Appends the values of `dict` that the indices of `indices` select to an
/// offsets buffer and a values buffer, copying their bytes, as many as fit: at
/// most `max_bytes` bytes of values in all, and offsets that fit `O`. Returns
/// the number of indices taken, fewer than `indices.len()` only if the next
/// value does not fit.
///
/// `offsets` ends with `values.len()`, or is empty, and then gets that offset
/// first.
pub fn gather_bytes<D: Offset, O: Offset>(
    dict: &OffsetDictionary<D>,
    indices: &[u32],
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    check_indices(indices, dict.len())?;
    let dict = dict.parts();
    let mut out = ByteOut::new(offsets, values, indices.len(), max_bytes)?;
    for &i in indices {
        // SAFETY: every index is below `dict.len()`
        let (src, len) = unsafe { dict.value_unchecked(i) };
        if !out.push(src, len)? {
            break;
        }
    }
    Ok(out.finish())
}

/// [`decode_dict_bytes`] of a dictionary whose values all have `width`
/// bytes, when the `n` values fit: their bytes gathered as those of a
/// `FIXED_LEN_BYTE_ARRAY` dictionary ([`decode_dict_fixed`], for the widths
/// it gathers as arrays) and offsets a multiple of `width` apart. `None`
/// when it does not apply, and nothing changed.
fn decode_equal_width<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: &OffsetDictionary<D>,
    width: usize,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<Option<usize>> {
    let base = values.len();
    let fits = n
        .checked_mul(width)
        .is_some_and(|bytes| bytes <= offset_room::<O>(base, max_bytes));
    let stale = offsets.last().is_some_and(|o| o.as_usize() != base);
    if !matches!(width, 2 | 4 | 8 | 12 | 16 | 32) || !fits || stale || n == 0 {
        return Ok(None);
    }
    let had = offsets.len();
    reserve(offsets, n.saturating_add(usize::from(had == 0)))?;
    // The values of the dictionary back to back, from its first offset
    let start = dict.offsets[0].as_usize();
    let bytes = &dict.values()[start..start + dict.len() * width];
    decode_dict_fixed(indices, bytes, width, n, values)?;
    if had == 0 {
        offsets.push(O::usize_as(base));
    }
    // Within `O`, as `base + n * width` fits it
    offsets.extend((1..=n).map(|k| O::usize_as(base + k * width)));
    Ok(Some(n))
}

/// Appends the values of `dict` that the next `n` indices of `indices` select
/// to an offsets buffer and a values buffer, as many as fit, as
/// [`gather_bytes`] does, and returns their number. The indices not taken are
/// left in `indices`.
pub fn decode_dict_bytes<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    if let Some(width) = dict.width
        && let Some(taken) =
            decode_equal_width(indices, dict, width, n, max_bytes, offsets, values)?
    {
        return Ok(taken);
    }
    let dict = dict.parts();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2
        return unsafe { gather_dict_bytes_avx2(indices, dict, n, max_bytes, offsets, values) };
    }
    gather_dict_bytes(indices, dict, n, max_bytes, offsets, values)
}

/// [`gather_dict_bytes`] compiled for AVX2, whose 32-byte moves copy a
/// value of more than 16 bytes in half the moves of SSE2.
///
/// # Safety
///
/// The CPU has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_dict_bytes_avx2<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: Parts<'_, D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    gather_dict_bytes(indices, dict, n, max_bytes, offsets, values)
}

/// [`decode_dict_bytes`] a value at a time, for any dictionary.
#[inline(always)]
fn gather_dict_bytes<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: Parts<'_, D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    let mut out = ByteOut::new(offsets, values, n, max_bytes)?;
    let bit_width = indices.bit_width();
    let mut block = [0u32; BLOCK];
    let mut taken = 0;
    while taken < n {
        let before = indices.clone();
        let Some(run) = indices.next_run(n - taken)? else {
            return Err(eof(n));
        };

        let mut done = 0;
        match run {
            Run::Rle { value, len } => {
                let (src, l) = dict.value(value)?;
                while done < len && out.push(src, l)? {
                    done += 1;
                }
            }
            Run::BitPacked { data, offset, len } => {
                'blocks: while done < len {
                    let block = &mut block[..(len - done).min(BLOCK)];
                    let max = unpack_into::<u32, true>(bit_width, data, offset + done, block);
                    check_max(max, dict.len())?;
                    for &i in &*block {
                        // SAFETY: every index is at most `max`, the largest
                        // `unpack_into` wrote, which is below `dict.len()`
                        let (src, l) = unsafe { dict.value_unchecked(i) };
                        if !out.push(src, l)? {
                            break 'blocks;
                        }
                        done += 1;
                    }
                }
            }
        }

        taken += done;
        if done < run.len() {
            // Put back the indices of the run not taken
            *indices = before;
            indices.skip(done)?;
            break;
        }
    }

    Ok(out.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plain::decode_bytes::decode_views;
    use crate::rle::{encode_hybrid, foreign_stream, key_bit_width};
    use crate::spread::tests::random_validity;
    use crate::test_sizes::{StdRng, lengths, or_miri, random_bytes};
    use arrow_array::{Array, BinaryArray, BinaryViewArray};
    use arrow_buffer::{Buffer, OffsetBuffer};
    use rand::prelude::*;

    fn random_indices(rng: &mut StdRng, n: usize, dict: usize) -> Vec<u32> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let i = match rng.random_range(0..10) {
                0 => (dict as u32).saturating_sub(1),
                _ => rng.random_range(0..dict.max(1) as u32),
            };
            // Runs, so that the encoder writes RLE runs too
            let len = if rng.random_bool(0.3) {
                rng.random_range(1..40)
            } else {
                1
            };
            v.extend(std::iter::repeat_n(i, len.min(n - v.len())));
        }
        v
    }

    /// The hybrid encoding of `indices` at the bit width of `dict` values.
    fn encoded(indices: &[u32], dict: usize) -> (Vec<u8>, u8) {
        let bit_width = key_bit_width(dict).max(rand::rng().random_range(0..3));
        let mut out = Vec::new();
        encode_hybrid(indices, bit_width, &mut out).unwrap();
        (out, bit_width)
    }

    fn model<T: Copy + Default>(dict: &[T], indices: &[u32], valid: Option<&[bool]>) -> Vec<T> {
        match valid {
            None => indices.iter().map(|&i| dict[i as usize]).collect(),
            Some(valid) => {
                let mut it = indices.iter();
                valid
                    .iter()
                    .map(|&v| {
                        if v {
                            dict[*it.next().unwrap() as usize]
                        } else {
                            T::default()
                        }
                    })
                    .collect()
            }
        }
    }

    #[test]
    fn fixed_matches_model() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..or_miri(400, 10) {
            let dict_len = rng.random_range(1..300);
            let dict: Vec<i64> = (0..dict_len).map(|_| rng.random()).collect();
            let n = rng.random_range(0..700);
            let indices = random_indices(&mut rng, n, dict_len);
            let want = model(&dict, &indices, None);

            let mut out = vec![1i64];
            gather(&dict, &indices, &mut out).unwrap();
            assert_eq!(out[1..], want);

            let (stream, bit_width) = encoded(&indices, dict_len);
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let split = rng.random_range(0..=n);
            let mut out = vec![1i64];
            decode_dict(&mut dec, &dict, split, &mut out).unwrap();
            decode_dict(&mut dec, &dict, n - split, &mut out).unwrap();
            assert_eq!(out[1..], want);

            if n > 0 {
                let mut bad = indices.clone();
                let at = rng.random_range(0..n);
                bad[at] = rng.random_range(dict_len as u32..=u32::MAX);
                let mut out = vec![1i64];
                assert!(gather(&dict, &bad, &mut out).is_err());
                assert_eq!(out, [1]);
                assert!(gather(&dict[..0], &indices, &mut out).is_err());
                let short = &dict[..*indices.iter().max().unwrap() as usize];
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                assert!(decode_dict(&mut dec, short, n, &mut out).is_err());
                assert_eq!(out, [1]);
            }
        }
        assert!(gather::<u8>(&[], &[], &mut Vec::new()).is_ok());
        assert_eq!(max_index(&[]), 0);
        assert_eq!(max_index(&[3, u32::MAX, 0]), u32::MAX);
    }

    #[test]
    fn spaced_matches_model() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..or_miri(400, 6) {
            let n = rng.random_range(0..1500);
            let (bits, shift, valid) = random_validity(&mut rng, n);
            let validity = Validity::new(&bits, shift, n).unwrap();
            let dict: Vec<u128> = (0..rng.random_range(1..50)).map(|_| rng.random()).collect();
            let indices = random_indices(&mut rng, validity.valid(), dict.len());
            let want = model(&dict, &indices, Some(&valid));
            let mut out = vec![9];
            gather_spaced(&dict, &indices, &validity, &mut out).unwrap();
            assert_eq!(out[0], 9);
            assert_eq!(out[1..], want);

            let (stream, bit_width) = encoded(&indices, dict.len());
            let mut out = vec![9];
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            decode_dict_spaced(&mut dec, &dict, &validity, &mut out).unwrap();
            assert_eq!(out[1..], want);

            if !indices.is_empty() {
                assert!(gather_spaced(&dict, &indices[1..], &validity, &mut out).is_err());
                let mut bad = indices.clone();
                bad[0] = dict.len() as u32;
                assert!(gather_spaced(&dict, &bad, &validity, &mut out).is_err());
                let short = &dict[..*indices.iter().max().unwrap() as usize];
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let mut out = vec![9];
                assert!(decode_dict_spaced(&mut dec, short, &validity, &mut out).is_err());
                assert_eq!(out, [9]);
            }
        }
    }

    fn random_dict(rng: &mut StdRng) -> Vec<Vec<u8>> {
        (0..rng.random_range(1..40))
            .map(|_| {
                let len = [0, 1, 4, 11, 12, 13, 16, 17, 30][rng.random_range(0..9)];
                (0..len).map(|_| rng.random()).collect()
            })
            .collect()
    }

    /// The values of a view array.
    fn view_values(views: &[u128], buffers: &[impl AsRef<[u8]>]) -> Vec<Vec<u8>> {
        views
            .iter()
            .map(|&v| {
                let len = v as u32 as usize;
                if len <= 12 {
                    v.to_le_bytes()[4..4 + len].to_vec()
                } else {
                    let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                    buffers[b].as_ref()[at..at + len].to_vec()
                }
            })
            .collect()
    }

    fn offset_values<O: Offset>(offsets: &[O], values: &[u8]) -> Vec<Vec<u8>> {
        offsets
            .windows(2)
            .map(|w| values[w[0].as_usize()..w[1].as_usize()].to_vec())
            .collect()
    }

    fn offset_dict(dict: &[Vec<u8>], lead: usize) -> OffsetDictionary<i64> {
        let mut values = vec![0xaa; lead];
        let mut offsets = vec![lead as i64];
        for v in dict {
            values.extend_from_slice(v);
            offsets.push(values.len() as i64);
        }
        OffsetDictionary::try_new(offsets, values).unwrap()
    }

    /// The AVX2 build of the byte gather and the portable one agree, limits
    /// and bad indices alike.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_bytes_match_portable() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(17);
        for _ in 0..or_miri(300, 20) {
            let dict = random_dict(&mut rng);
            let offsets_dict = offset_dict(&dict, rng.random_range(0..3));
            let n = rng.random_range(0..400);
            let mut indices = random_indices(&mut rng, n, dict.len());
            if n > 0 && rng.random_bool(0.2) {
                indices[rng.random_range(0..n)] = dict.len() as u32;
            }
            let (stream, bit_width) = encoded(&indices, dict.len() + 1);
            let limit = rng.random_range(0..2000);
            let (mut o1, mut v1) = (vec![0i32], Vec::new());
            let (mut o2, mut v2) = (vec![0i32], Vec::new());
            let mut d1 = HybridDecoder::new(&stream, bit_width).unwrap();
            let mut d2 = HybridDecoder::new(&stream, bit_width).unwrap();
            let parts = offsets_dict.parts();
            let a = gather_dict_bytes(&mut d1, parts, n, limit, &mut o1, &mut v1);
            // SAFETY: the CPU has AVX2, checked above
            let b = unsafe { gather_dict_bytes_avx2(&mut d2, parts, n, limit, &mut o2, &mut v2) };
            assert_eq!(a.ok(), b.ok());
            assert_eq!((o1, v1), (o2, v2));
        }
    }

    /// Dictionaries whose values all have the same length, gathered with
    /// the fixed-width arrays or not, against the model: limits that stop
    /// the batch, offsets that start past values already there, and a bad
    /// index at any position, which changes nothing.
    #[test]
    fn equal_width_bytes_match_model() {
        let mut rng = StdRng::seed_from_u64(31);
        // Under Miri the widths of the arrays and their neighbours
        let widths = or_miri(
            (1..=40).chain([64]).collect(),
            vec![1, 2, 3, 4, 5, 8, 9, 12, 13, 16, 17, 31, 32, 33, 40, 64],
        );
        for width in widths {
            for _ in 0..or_miri(12, 1) {
                let entries = rng.random_range(1..70);
                let dict: Vec<Vec<u8>> = (0..entries)
                    .map(|_| (0..width).map(|_| rng.random()).collect())
                    .collect();
                let offsets_dict = offset_dict(&dict, rng.random_range(0..3));
                assert_eq!(offsets_dict.width, Some(width));
                let n = rng.random_range(0..or_miri(500, 200));
                let indices = random_indices(&mut rng, n, dict.len());
                let want: Vec<Vec<u8>> =
                    indices.iter().map(|&i| dict[i as usize].clone()).collect();
                let (stream, bit_width) = encoded(&indices, dict.len());

                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let split = rng.random_range(0..=n);
                let (mut offsets, mut values) = (vec![0i32, 3], vec![1u8, 2, 3]);
                for k in [split, n - split] {
                    let taken = decode_dict_bytes(
                        &mut dec,
                        &offsets_dict,
                        k,
                        usize::MAX,
                        &mut offsets,
                        &mut values,
                    )
                    .unwrap();
                    assert_eq!(taken, k);
                }
                assert_eq!(offset_values(&offsets[1..], &values), want);

                // A limit takes the values that fit, and leaves the rest
                let limit = rng.random_range(0..=n * width + 1);
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let (mut offsets, mut values) = (Vec::<i64>::new(), Vec::new());
                let taken =
                    decode_dict_bytes(&mut dec, &offsets_dict, n, limit, &mut offsets, &mut values)
                        .unwrap();
                assert_eq!(taken, n.min(limit / width));
                let rest = decode_dict_bytes(
                    &mut dec,
                    &offsets_dict,
                    n - taken,
                    usize::MAX,
                    &mut offsets,
                    &mut values,
                )
                .unwrap();
                assert_eq!(rest, n - taken);
                assert_eq!(offset_values(&offsets, &values), want);

                if n > 0 {
                    let mut bad = indices.clone();
                    bad[rng.random_range(0..n)] = entries as u32;
                    let (stream, bit_width) = encoded(&bad, entries + 1);
                    let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                    let (mut offsets, mut values) = (vec![0i32, 3], vec![1u8, 2, 3]);
                    let r = decode_dict_bytes(
                        &mut dec,
                        &offsets_dict,
                        n,
                        usize::MAX,
                        &mut offsets,
                        &mut values,
                    );
                    assert!(r.is_err());
                    assert_eq!((offsets, values), (vec![0, 3], vec![1, 2, 3]));
                }
            }
        }
        // Not of one width: empty values, or values of two lengths
        let dict = offset_dict(&[vec![], vec![]], 0);
        assert_eq!(dict.width, None);
        let dict = offset_dict(&[vec![1], vec![2, 3]], 1);
        assert_eq!(dict.width, None);
    }

    #[test]
    fn bytes_match_model() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..or_miri(300, 4) {
            let dict = random_dict(&mut rng);
            let offsets_dict = offset_dict(&dict, rng.random_range(0..3));
            let views_dict = offsets_dict.to_views().unwrap();
            assert_eq!(view_values(views_dict.views(), views_dict.buffers()), dict);
            let n = rng.random_range(0..400);
            let indices = random_indices(&mut rng, n, dict.len());
            let want: Vec<Vec<u8>> = indices.iter().map(|&i| dict[i as usize].clone()).collect();
            let (stream, bit_width) = encoded(&indices, dict.len());

            // Offsets to offsets, appending to some values already there
            let mut offsets = vec![0i32, 2];
            let mut values = vec![5u8, 6];
            let taken = gather_bytes(
                &offsets_dict,
                &indices,
                usize::MAX,
                &mut offsets,
                &mut values,
            )
            .unwrap();
            assert_eq!(taken, n);
            assert_eq!(offset_values(&offsets[1..], &values), want);
            let array =
                BinaryArray::try_new(OffsetBuffer::new(offsets.into()), values.into(), None)
                    .unwrap();
            assert_eq!(array.len(), n + 1);

            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let split = rng.random_range(0..=n);
            let (mut offsets, mut values) = (Vec::<i64>::new(), Vec::new());
            for k in [split, n - split] {
                let taken = decode_dict_bytes(
                    &mut dec,
                    &offsets_dict,
                    k,
                    usize::MAX,
                    &mut offsets,
                    &mut values,
                )
                .unwrap();
                assert_eq!(taken, k);
            }
            assert_eq!(offset_values(&offsets, &values), want);

            // Views to views, shifted past other buffers of the output
            let shift = rng.random_range(0..3);
            let mut buffers = vec![Buffer::from_vec(vec![0u8; 3]); shift as usize];
            buffers.extend(views_dict.buffers().iter().map(|b| Buffer::from(b.bytes())));
            let mut views = Vec::new();
            gather_views(&views_dict, &indices, shift, &mut views).unwrap();
            assert_eq!(view_values(&views, &buffers), want);
            BinaryViewArray::try_new(views.into(), buffers.clone(), None).unwrap();

            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let mut views = vec![0];
            decode_dict_views(&mut dec, &views_dict, shift, split, &mut views).unwrap();
            decode_dict_views(&mut dec, &views_dict, shift, n - split, &mut views).unwrap();
            assert_eq!(view_values(&views[1..], &buffers), want);

            let len = rng.random_range(0..600);
            let (bits, off, valid) = random_validity(&mut rng, len);
            let validity = Validity::new(&bits, off, len).unwrap();
            let indices = random_indices(&mut rng, validity.valid(), dict.len());
            let (stream, bit_width) = encoded(&indices, dict.len());
            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let mut views = Vec::new();
            decode_dict_views_spaced(&mut dec, &views_dict, shift, &validity, &mut views).unwrap();
            let mut it = indices.iter();
            let want: Vec<Vec<u8>> = valid
                .iter()
                .map(|&v| {
                    if v {
                        dict[*it.next().unwrap() as usize].clone()
                    } else {
                        vec![]
                    }
                })
                .collect();
            assert_eq!(view_values(&views, &buffers), want);
            BinaryViewArray::try_new(views.into(), buffers, None).unwrap();

            // Out of range indices
            let bad = [dict.len() as u32];
            let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
            assert!(
                gather_bytes(&offsets_dict, &bad, usize::MAX, &mut offsets, &mut values).is_err()
            );
            assert!(gather_views(&views_dict, &bad, 1, &mut Vec::new()).is_err());
            assert!(offsets.is_empty() && values.is_empty());
        }
    }

    /// Byte gathers take as many values as fit the limit, and leave the rest
    /// for the next call.
    #[test]
    fn byte_limits() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..or_miri(300, 6) {
            let dict = random_dict(&mut rng);
            let offsets_dict = offset_dict(&dict, 0);
            let n = rng.random_range(0..300);
            let indices = random_indices(&mut rng, n, dict.len());
            let (stream, bit_width) = encoded(&indices, dict.len());
            let limit = rng.random_range(0..200);

            for fused in [false, true] {
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
                let mut got = 0;
                while got < n {
                    let before = values.len();
                    let taken = if fused {
                        decode_dict_bytes(
                            &mut dec,
                            &offsets_dict,
                            n - got,
                            limit,
                            &mut offsets,
                            &mut values,
                        )
                    } else {
                        gather_bytes(
                            &offsets_dict,
                            &indices[got..],
                            limit,
                            &mut offsets,
                            &mut values,
                        )
                    }
                    .unwrap();
                    let size = |i: &u32| dict[*i as usize].len();
                    let sum: usize = indices[got..got + taken].iter().map(size).sum();
                    assert_eq!(values.len() - before, sum);
                    assert!(sum <= limit);
                    if got + taken < n {
                        assert!(sum + size(&indices[got + taken]) > limit);
                    }
                    if taken == 0 {
                        break;
                    }
                    got += taken;
                }
                let want: Vec<Vec<u8>> = indices[..got]
                    .iter()
                    .map(|&i| dict[i as usize].clone())
                    .collect();
                assert_eq!(offset_values(&offsets, &values), want);
            }
        }
    }

    /// Every operation of a decoder over the index streams of other writers,
    /// interleaved with the fused kernels at random split points, against the
    /// values of the stream.
    #[test]
    fn foreign_streams_interleaved() {
        let mut rng = StdRng::seed_from_u64(5);
        for _ in 0..or_miri(300, 4) {
            let bit_width = rng.random_range(0..=32u8);
            let n = rng.random_range(0..or_miri(2500, 400));
            let top = match rng.random_range(0..3) {
                0 => u32::MAX,
                _ => rng.random_range(0..2000),
            };
            let (stream, values) = foreign_stream(&mut rng, n, bit_width, top);
            let top = values.iter().copied().max().unwrap_or(0) as usize;
            let dict_len = rng.random_range(1..=top.saturating_add(2).min(3000));
            let fixed: Vec<u32> = (0..dict_len as u32)
                .map(|i| i.wrapping_mul(2_654_435_761))
                .collect();
            let bytes: Vec<Vec<u8>> = (0..dict_len).map(|i| vec![i as u8; i % 19]).collect();
            let offsets_dict = offset_dict(&bytes, 1);
            let views_dict = offsets_dict.to_views().unwrap();

            let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
            let mut pos = 0;
            while pos < n {
                let k = rng.random_range(1..300).min(n - pos);
                let window = &values[pos..pos + k];
                let fits = window.iter().all(|&v| (v as usize) < dict_len);
                let mut probe = dec.clone();
                // Whether the operation succeeded, and whether it reads the
                // dictionary, so that it fails exactly when an index is out of it
                let (ok, reads) = match rng.random_range(0..7) {
                    0 => {
                        let mut out = vec![7];
                        let r = decode_dict(&mut probe, &fixed, k, &mut out);
                        if r.is_ok() {
                            assert_eq!(out[1..], model(&fixed, window, None));
                        } else {
                            assert_eq!(out, [7]);
                        }
                        (r.is_ok(), true)
                    }
                    1 => {
                        let mut out = Vec::new();
                        let r = decode_dict_views(&mut probe, &views_dict, 0, k, &mut out);
                        if r.is_ok() {
                            let want: Vec<Vec<u8>> =
                                window.iter().map(|&i| bytes[i as usize].clone()).collect();
                            assert_eq!(view_values(&out, views_dict.buffers()), want);
                        } else {
                            assert!(out.is_empty());
                        }
                        (r.is_ok(), true)
                    }
                    2 => {
                        let (mut offsets, mut out) = (vec![0i32], Vec::new());
                        let r = decode_dict_bytes(
                            &mut probe,
                            &offsets_dict,
                            k,
                            usize::MAX,
                            &mut offsets,
                            &mut out,
                        );
                        if let Ok(taken) = r {
                            assert_eq!(taken, k);
                            let want: Vec<Vec<u8>> =
                                window.iter().map(|&i| bytes[i as usize].clone()).collect();
                            assert_eq!(offset_values(&offsets, &out), want);
                        } else {
                            assert_eq!((offsets, out), (vec![0], vec![]));
                        }
                        (r.is_ok(), true)
                    }
                    3 => {
                        // At most `k <= n - pos` valid slots
                        let (vbits, voff, valid) = random_validity(&mut rng, k);
                        let validity = Validity::new(&vbits, voff, k).unwrap();
                        let k = validity.valid();
                        let window = &values[pos..pos + k];
                        let mut out = Vec::new();
                        let r = decode_dict_spaced(&mut probe, &fixed, &validity, &mut out);
                        if r.is_ok() {
                            assert_eq!(out, model(&fixed, window, Some(&valid)));
                        } else {
                            assert!(out.is_empty());
                        }
                        assert_eq!(r.is_ok(), window.iter().all(|&v| (v as usize) < dict_len));
                        dec = probe;
                        pos += k;
                        if r.is_err() {
                            break;
                        }
                        continue;
                    }
                    4 => {
                        let mut out = Vec::new();
                        probe.decode_max(k, &mut out).unwrap();
                        assert_eq!(out, window);
                        (true, false)
                    }
                    5 => {
                        probe.skip(k).unwrap();
                        (true, false)
                    }
                    _ => {
                        let mut out = Vec::new();
                        let r = probe.decode_checked(k, dict_len as u32, &mut out);
                        assert!(r.is_ok() || out.is_empty());
                        (r.is_ok(), true)
                    }
                };
                if reads {
                    assert_eq!(ok, fits, "w={bit_width} pos={pos} k={k}");
                }
                if !ok {
                    break;
                }
                dec = probe;
                pos += k;
            }
        }
    }

    /// Long bit-packed runs at every bit width, which gather whole groups of
    /// 32 indices from a block or from registers, with an index out of the
    /// dictionary anywhere in them.
    #[test]
    fn every_bit_width_and_bad_index_position() {
        let mut rng = StdRng::seed_from_u64(6);
        for bit_width in 1..=32u8 {
            // Under Miri one run of each width, of a few blocks
            for _ in 0..or_miri(12, 1) {
                let dict_len = rng.random_range(1..=(1usize << bit_width.min(13)));
                let dict: Vec<u64> = (0..dict_len as u64).map(|i| i * 3 + 1).collect();
                let n = rng.random_range(or_miri(1, 300)..or_miri(1500, 400));
                // No runs of equal indices, so that the stream is bit-packed
                let mut indices: Vec<u32> = (0..n)
                    .map(|i| (i as u32 ^ rng.random_range(0..4)) % dict_len as u32)
                    .collect();
                // An index out of the dictionary that the bit width holds
                let top = u32::try_from((1u64 << bit_width) - 1).unwrap_or(u32::MAX);
                let bad = (rng.random_bool(0.5) && top as usize >= dict_len)
                    .then(|| rng.random_range(0..n));
                if let Some(at) = bad {
                    indices[at] = rng.random_range(dict_len as u32..=top);
                }
                let mut stream = Vec::new();
                encode_hybrid(&indices, bit_width, &mut stream).unwrap();
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                // A split point, so that a run starts at any offset
                let split = rng.random_range(0..=n);
                let mut out = vec![5u64];
                let r = decode_dict(&mut dec, &dict, split, &mut out)
                    .and_then(|()| decode_dict(&mut dec, &dict, n - split, &mut out));
                match bad {
                    None => {
                        r.unwrap();
                        assert_eq!(out[1..], model(&dict, &indices, None), "w={bit_width}");
                    }
                    Some(_) => assert!(r.is_err(), "w={bit_width}"),
                }
            }
        }
    }

    /// The fixed-size binary gather of every width, the usual ones as arrays,
    /// against the values it selects; and its errors.
    #[test]
    fn fixed_size_binaries() {
        let mut rng = StdRng::seed_from_u64(7);
        // Under Miri the widths of the arrays and their neighbours
        let widths = or_miri(
            (1..=40).chain([64, 100]).collect(),
            vec![1, 2, 3, 4, 8, 12, 16, 17, 32, 33, 64, 100],
        );
        for width in widths {
            for _ in 0..or_miri(8, 1) {
                let dict_len = rng.random_range(1..or_miri(300, 100));
                let dict = random_bytes(&mut rng, dict_len * width);
                let n = rng.random_range(0..or_miri(900, 300));
                let indices = random_indices(&mut rng, n, dict_len);
                let want: Vec<u8> = indices
                    .iter()
                    .flat_map(|&i| &dict[i as usize * width..(i as usize + 1) * width])
                    .copied()
                    .collect();
                let (stream, bit_width) = encoded(&indices, dict_len);
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let split = rng.random_range(0..=n);
                let mut out = vec![9u8; 3];
                decode_dict_fixed(&mut dec, &dict, width, split, &mut out).unwrap();
                decode_dict_fixed(&mut dec, &dict, width, n - split, &mut out).unwrap();
                assert_eq!(out[..3], [9; 3]);
                assert_eq!(out[3..], want, "width {width}");

                // An index out of the dictionary, or too few indices, and
                // the output is as it was
                if n > 0 {
                    let short = &dict[..(*indices.iter().max().unwrap() as usize) * width];
                    let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                    let mut out = vec![1u8];
                    assert!(decode_dict_fixed(&mut dec, short, width, n, &mut out).is_err());
                    assert_eq!(out, [1]);
                }
                let mut dec = HybridDecoder::new(&stream, bit_width).unwrap();
                let mut out = vec![1u8];
                assert!(decode_dict_fixed(&mut dec, &dict, width, n + 9, &mut out).is_err());
                assert_eq!(out, [1]);
            }
        }
        let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
        let mut out = Vec::new();
        assert!(decode_dict_fixed(&mut dec, &[1, 2], 0, 1, &mut out).is_err());
        // A size that overflows, not an end of the indices
        for n in [usize::MAX / 2, usize::MAX] {
            for width in [15, 16] {
                let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
                let e = decode_dict_fixed(&mut dec, &[0; 32], width, n, &mut out).unwrap_err();
                assert!(matches!(e, ParquetError::General(_)), "{e}");
            }
        }
        assert!(out.is_empty());
    }

    /// Hostile index streams: truncated at every prefix and with bits flipped,
    /// decode to the values they select or fail, and never panic.
    #[test]
    fn fixed_size_binaries_from_hostile_streams() {
        let mut rng = StdRng::seed_from_u64(8);
        for round in 0..or_miri(40, 4) {
            // Under Miri each width in turn
            let width = [3, 12, 16, 17][or_miri(rng.random_range(0..4), round % 4)];
            let bit_width = rng.random_range(0..=32u8);
            let n = rng.random_range(0..400);
            let (stream, _) = foreign_stream(&mut rng, n, bit_width, 3000);
            let dict_len = rng.random_range(0..2000) * width;
            let dict = random_bytes(&mut rng, dict_len);
            let mut flipped = stream.clone();
            if !flipped.is_empty() {
                let at = rng.random_range(0..flipped.len());
                flipped[at] ^= 1 << rng.random_range(0..8);
            }
            let entries = dict.len() / width;
            for cut in lengths(0..=stream.len()) {
                for s in [&stream[..cut], &flipped[..cut]] {
                    let Ok(mut dec) = HybridDecoder::new(s, bit_width) else {
                        continue;
                    };
                    // The reference: the indices decoded on their own, each
                    // in the dictionary, select their values
                    let mut idx = Vec::new();
                    let want = dec
                        .clone()
                        .decode(n, &mut idx)
                        .ok()
                        .filter(|()| idx.iter().all(|&i| (i as usize) < entries))
                        .map(|()| {
                            idx.iter()
                                .flat_map(|&i| &dict[i as usize * width..(i as usize + 1) * width])
                                .copied()
                                .collect::<Vec<u8>>()
                        });
                    let mut out = vec![5u8];
                    let r = decode_dict_fixed(&mut dec, &dict, width, n, &mut out);
                    match want {
                        Some(want) => {
                            r.unwrap();
                            assert_eq!(out[1..], want, "width {width}, cut {cut}");
                        }
                        None => {
                            assert!(r.is_err(), "width {width}, cut {cut}");
                            assert_eq!(out, [5]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hostile_dictionaries() {
        let values = b"abcdefghijklmnopqrstuvwxyz";
        // Descending, past the end, negative and no offsets
        for offsets in [
            vec![0i32, 5, 3],
            vec![0, 30],
            vec![-1, 2],
            vec![0, i32::MAX],
            vec![],
        ] {
            assert!(OffsetDictionary::try_new(offsets, values.to_vec()).is_err());
        }
        let dict = OffsetDictionary::try_new(vec![0i32], values.to_vec()).unwrap();
        assert!(dict.is_empty());
        let (mut o, mut v) = (Vec::<i32>::new(), Vec::new());
        assert!(gather_bytes(&dict, &[0], usize::MAX, &mut o, &mut v).is_err());
        assert_eq!(
            gather_bytes(&dict, &[], usize::MAX, &mut o, &mut v).unwrap(),
            0
        );
        let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
        assert!(decode_dict_bytes(&mut dec, &dict, 1, usize::MAX, &mut o, &mut v).is_err());

        // Views out of their buffers, with a wrong prefix or padding, and buffer
        // indices that overflow
        let buffer = SharedBuffer::from_vec(values.to_vec());
        let long = |len: u128, b: u128, at: u128, head: &[u8; 4]| {
            len | (u128::from(u32::from_le_bytes(*head)) << 32) | (b << 64) | (at << 96)
        };
        for view in [
            long(13, 1, 0, b"abcd"),
            long(13, 0, 20, b"uvwx"),
            long(30, 0, 0, b"abcd"),
            long(13, 0, u32::MAX as u128, b"abcd"),
            long(13, 0, 0, b"abce"),
            3 | (1 << 70),
        ] {
            assert!(ViewDictionary::try_new(vec![view], vec![buffer.clone()]).is_err());
        }
        let ok = ViewDictionary::try_new(
            vec![long(13, 0, 1, b"bcde"), 0xC | (u128::MAX << 32)],
            vec![buffer.clone(), buffer.clone()],
        )
        .unwrap();
        let mut out = vec![1];
        assert!(gather_views(&ok, &[0], u32::MAX, &mut out).is_err());
        let mut dec = HybridDecoder::new(&[2, 0], 1).unwrap();
        assert!(decode_dict_views(&mut dec, &ok, u32::MAX, 1, &mut out).is_err());
        assert_eq!(out, [1]);
        gather_views(&ok, &[1, 0], u32::MAX - 1, &mut out).unwrap();
        assert_eq!(
            (out[2] >> 64) & u128::from(u32::MAX),
            u128::from(u32::MAX - 1)
        );
        let inline = ViewDictionary::try_new(vec![5u128], vec![]).unwrap();
        gather_views(&inline, &[0], u32::MAX, &mut out).unwrap();
        assert_eq!(out[3], 5);
    }

    #[test]
    fn dictionary_parts_keep_their_allocations() {
        let values = vec![b'x'; 13];
        let offsets = vec![0i32, 13];
        let (values_ptr, offsets_ptr) = (values.as_ptr(), offsets.as_ptr());
        let dict = OffsetDictionary::try_new(offsets, values).unwrap();
        let views = dict.to_views().unwrap();
        let views_ptr = views.views().as_ptr();
        let (views, buffers) = views.into_parts();
        let (offsets, values) = dict.into_parts();
        assert_eq!(offsets_ptr, offsets.as_ptr());
        assert_eq!(values_ptr, values.bytes().as_ptr());
        assert_eq!(views_ptr, views.as_ptr());
        assert_eq!(values_ptr, buffers[0].bytes().as_ptr());
    }

    #[test]
    fn page_dictionary_to_views() {
        let dict = [b"short".to_vec(), b"a much longer value".to_vec(), vec![]];
        let mut page = Vec::new();
        for v in &dict {
            page.extend((v.len() as u32).to_le_bytes());
            page.extend_from_slice(v);
        }
        let mut dict_views = Vec::new();
        decode_views(&page, 3, true, 0, 0, &mut dict_views).unwrap();
        let page = Buffer::from(page);
        let dict_views =
            ViewDictionary::try_new(dict_views, vec![SharedBuffer::from_vec(page.to_vec())])
                .unwrap();
        let mut views = Vec::new();
        gather_views(&dict_views, &[1, 0, 2, 1], 4, &mut views).unwrap();
        let empty = Buffer::from_vec(Vec::<u8>::new());
        let buffers = vec![empty.clone(), empty.clone(), empty.clone(), empty, page];
        let got = view_values(&views, &buffers);
        assert_eq!(
            got,
            [
                dict[1].clone(),
                dict[0].clone(),
                dict[2].clone(),
                dict[1].clone()
            ]
        );
    }

    /// The decoding contract: on every error the outputs are as they were, and no count
    /// panics.
    #[test]
    fn errors_leave_outputs_unchanged() {
        let fixed = [10u64, 20, 30];
        let bytes = offset_dict(&[b"x".to_vec(), vec![b'y'; 20], vec![]], 2);
        let views = bytes.to_views().unwrap();
        let mut stream = Vec::new();
        encode_hybrid(
            &[0, 1, 2, 1, 0, 3, 2, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2],
            2,
            &mut stream,
        )
        .unwrap();
        let validity_bits = [0xffu8; 300];
        let fresh = || HybridDecoder::new(&stream, 2).unwrap();
        for n in [6, 19, 100, usize::MAX / 32, usize::MAX] {
            // 2^62 bytes of `u64` values or `i64` offsets
            let huge_fails = crate::buffers::HUGE_RESERVATIONS_FAIL || n != usize::MAX / 32;
            let validity = Validity::new(&validity_bits, 0, n.min(2000)).unwrap();
            let mut a = vec![1u64];
            if huge_fails {
                assert!(decode_dict(&mut fresh(), &fixed, n, &mut a).is_err());
            }
            assert!(decode_dict_spaced(&mut fresh(), &fixed, &validity, &mut a).is_err());
            assert_eq!(a, [1]);
            let mut v = vec![1u128];
            assert!(decode_dict_views(&mut fresh(), &views, 0, n, &mut v).is_err());
            assert!(decode_dict_views_spaced(&mut fresh(), &views, 0, &validity, &mut v).is_err());
            assert_eq!(v, [1]);
            let (mut o, mut b) = (vec![0i64, 1], vec![9u8]);
            if huge_fails {
                let r = decode_dict_bytes(&mut fresh(), &bytes, n, usize::MAX, &mut o, &mut b);
                assert!(r.is_err());
            }
            assert_eq!((o, b), (vec![0, 1], vec![9]));
        }
        let bad = [0u32, 2, 3];
        let mut a = vec![1u64];
        assert!(gather(&fixed, &bad, &mut a).is_err());
        let validity = Validity::new(&validity_bits, 0, 3).unwrap();
        assert!(gather_spaced(&fixed, &bad, &validity, &mut a).is_err());
        assert!(gather_spaced(&fixed, &bad[..2], &validity, &mut a).is_err());
        assert_eq!(a, [1]);
        let mut v = vec![1u128];
        assert!(gather_views(&views, &bad, 0, &mut v).is_err());
        assert_eq!(v, [1]);
        let (mut o, mut b) = (vec![0i32, 1], vec![9u8]);
        assert!(gather_bytes(&bytes, &bad, usize::MAX, &mut o, &mut b).is_err());
        let mut stale = vec![0i32, 5];
        assert!(gather_bytes(&bytes, &[0], usize::MAX, &mut stale, &mut b).is_err());
        assert_eq!((o, b, stale), (vec![0, 1], vec![9], vec![0, 5]));
    }
}
