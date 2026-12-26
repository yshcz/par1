//! LSB-first bit packing and unpacking of `u32` values for Parquet bit-packed
//! runs (`bit_width` in `0..=32`).
//!
//! Encode fixed-width runs with [`pack`] or 32-value blocks with [`pack32`],
//! compute packed byte lengths with [`packed_len`], and decode with [`unpack`],
//! [`unpack32`], or [`unpack_max_in_stream`] (which tracks the maximum value
//! alongside unpacking for dictionary key bounds checks).
//!
//! [`BitPackedSlice`] pairs a run's exact byte payload with any trailing slack
//! bytes from the same backing page stream so word-wide and SIMD unpackers can
//! load wide vectors up to the end of the run without per-group tail branches.

mod raw;
#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::{Avx2Groups8, Avx2Groups8U64};
pub(crate) use raw::NarrowGroups8;

use par1_format::errors::{ParquetError, Result};

use crate::buffers::{InitCursor, overwrite_slice, try_extend_with};

/// A bit-packed byte slice paired with any trailing slack bytes from the same
/// backing stream.
///
/// By construction, [`Self::data`] is always the prefix
/// `&self.stream()[..self.len()]`, so word-wide and SIMD unpackers can safely
/// read into [`Self::stream`] past the end of [`Self::data`] without runtime
/// pointer-equality checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitPackedSlice<'a> {
    backing: &'a [u8],
    data_len: usize,
}

impl<'a> BitPackedSlice<'a> {
    /// Wraps `data` with no trailing overread slack.
    #[inline(always)]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            backing: data,
            data_len: data.len(),
        }
    }

    /// Wraps the first `data_len` bytes of `backing` as the exact bit-packed
    /// payload while keeping `backing` available for bounded word/SIMD reads.
    ///
    /// # Panics
    ///
    /// Panics if `data_len > backing.len()`.
    #[inline(always)]
    pub const fn from_stream(backing: &'a [u8], data_len: usize) -> Self {
        assert!(data_len <= backing.len(), "data_len exceeds backing stream");
        Self { backing, data_len }
    }

    /// The exact bytes covering the bit-packed run (`&self.stream()[..self.len()]`).
    #[inline(always)]
    pub fn data(self) -> &'a [u8] {
        &self.backing[..self.data_len]
    }

    /// The backing stream starting at the same address as [`Self::data`],
    /// including any trailing slack bytes.
    #[inline(always)]
    pub const fn stream(self) -> &'a [u8] {
        self.backing
    }

    /// Exact byte length of [`Self::data`].
    #[inline(always)]
    pub const fn len(self) -> usize {
        self.data_len
    }

    /// Whether [`Self::data`] is empty.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.data_len == 0
    }

    /// Invokes `f(bit_index, value)` in ascending bit order for each set bit in
    /// `sel_word`, reading the `bit_width`-bit (`0..=32`) value at index
    /// `base_idx + bit_index`.
    ///
    /// Uses unaligned 8-byte little-endian loads from [`Self::stream`] without
    /// per-element bounds checks whenever the highest selected value lies at
    /// least 8 bytes before the end of [`Self::stream`]; positions beyond the
    /// stream zero-pad like [`read_u64_le`].
    ///
    /// # Errors
    ///
    /// Propagates the first error returned by `f`.
    ///
    /// # Panics
    ///
    /// Panics if `bit_width > 32`.
    #[inline(always)]
    pub fn for_each_selected<E>(
        self,
        bit_width: u8,
        base_idx: usize,
        mut sel_word: u64,
        mut f: impl FnMut(usize, u32) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        assert!(bit_width <= 32, "bit width {bit_width} exceeds 32");
        if sel_word == 0 {
            return Ok(());
        }
        if bit_width == 0 {
            while sel_word != 0 {
                let i = sel_word.trailing_zeros() as usize;
                sel_word &= sel_word - 1;
                f(i, 0)?;
            }
            return Ok(());
        }
        let bw = usize::from(bit_width);
        let mask_w = low_bits(u32::from(bit_width));
        let max_bit_idx = 63 - sel_word.leading_zeros() as usize;
        let all_fast = base_idx
            .checked_add(max_bit_idx)
            .and_then(|last| last.checked_mul(bw))
            .is_some_and(|bit| {
                (bit >> 3)
                    .checked_add(8)
                    .is_some_and(|end| end <= self.backing.len())
            });
        if all_fast {
            raw::for_each_selected_fast(self.backing, bw, mask_w, base_idx, sel_word, f)?;
        } else {
            while sel_word != 0 {
                let i = sel_word.trailing_zeros() as usize;
                sel_word &= sel_word - 1;
                let value = base_idx
                    .checked_add(i)
                    .and_then(|idx| idx.checked_mul(bw))
                    .map_or(0, |bit| {
                        ((read_u64_le(self.backing, bit >> 3) >> (bit & 7)) & mask_w) as u32
                    });
                f(i, value)?;
            }
        }
        Ok(())
    }

    /// Bounds-checked loader for aligned 8-value narrow (`W = 1..=8`) groups
    /// starting at `pos` within `len` values, returning `None` if no full group fits.
    #[inline(always)]
    pub(crate) fn narrow_groups8<const W: usize>(
        self,
        pos: usize,
        len: usize,
    ) -> Option<raw::NarrowGroups8<'a, W>> {
        raw::NarrowGroups8::try_new(self.data(), self.backing, pos, len)
    }

    /// Invokes `f(value)` for `len` consecutive `w`-bit (`1..=8`) values starting at `pos`.
    #[inline(always)]
    pub(crate) fn for_each_narrow_tail<E>(
        self,
        w: usize,
        pos: usize,
        len: usize,
        mut f: impl FnMut(u32) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        assert!((1..=8).contains(&w));
        if len == 0 {
            return Ok(());
        }
        let data = self.data();
        let fast_load = pos
            .checked_add(len - 1)
            .and_then(|last| last.checked_mul(w))
            .is_some_and(|last_bit| {
                last_bit
                    .checked_add(w)
                    .is_some_and(|end_bit| end_bit.div_ceil(8) <= data.len())
                    && (last_bit >> 3)
                        .checked_add(8)
                        .is_some_and(|end_byte| end_byte <= self.backing.len())
            });
        if fast_load {
            return raw::for_each_narrow_tail_fast(w, self.backing, pos, len, f);
        }
        let mask = (1u64 << w) - 1;
        for i in 0..len {
            let value = pos
                .checked_add(i)
                .and_then(|idx| idx.checked_mul(w))
                .map_or(0, |bit| {
                    ((read_u64_le(data, bit >> 3) >> (bit & 7)) & mask) as u32
                });
            f(value)?;
        }
        Ok(())
    }
}

pub use par1_ir::bit::{low_bits, read_u64_le};

/// Expands `$body` once for each `$i` in `0..32`, so that every index is a constant.
macro_rules! unroll32 {
    ($i:ident => $body:block) => {
        unroll32!(@ $i $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31)
    };
    (@ $i:ident $body:block; $($n:literal)*) => {
        $({
            let $i: usize = $n;
            $body
        })*
    };
}

/// Packs 32 values of `W` bits each into the first `4 * W` bytes of `out`, LSB first.
///
/// Bits of a value above `W` corrupt its neighbours, so values must fit in `W` bits.
#[inline(always)]
pub fn pack32<const W: usize>(input: &[u32; 32], out: &mut [u8]) {
    if W == 0 {
        return;
    }

    let out = &mut out[..4 * W];
    let mut words = [0u32; W];
    unroll32!(i => {
        let bit = i * W;
        let (w, s) = (bit / 32, bit % 32);
        words[w] |= input[i] << s;

        if s + W > 32 {
            words[w + 1] |= input[i] >> (32 - s);
        }
    });

    for (c, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *c = w.to_le_bytes();
    }
}

/// Packs `values` into `values.len().div_ceil(8) * W` bytes at the start of `out`,
/// padding the last group of 8 values with zeros.
#[inline(always)]
pub fn pack<const W: usize>(values: &[u32], out: &mut [u8]) {
    let (chunks, rem) = values.as_chunks::<32>();
    let mut o = 0;
    for c in chunks {
        pack32::<W>(c, &mut out[o..]);
        o += 4 * W;
    }

    if !rem.is_empty() {
        let mut buf = [0u32; 32];
        buf[..rem.len()].copy_from_slice(rem);
        let mut tmp = [0u8; 128];
        pack32::<W>(&buf, &mut tmp);
        let bytes = rem.len().div_ceil(8) * W;
        out[o..o + bytes].copy_from_slice(&tmp[..bytes]);
    }
}

/// Unpacks 32 values of `W` (at most 32) bits each from the first `4 * W` bytes of
/// `input`, LSB first: the inverse of [`pack32`].
///
/// # Panics
///
/// If `input` is shorter than `4 * W` bytes.
#[inline(always)]
pub fn unpack32<const W: usize>(input: &[u8]) -> [u32; 32] {
    let mut out = [0u32; 32];
    unpack32_with::<W>(input, |i, v| out[i] = v);
    out
}

/// [`unpack32`] handing value `i` to `put(i, value)`, `i` a constant once
/// unrolled: a caller that writes the values to their destination keeps
/// them out of the array of [`unpack32`] and its copy through the stack,
/// which costs about as much as the unpacking. That holds only while this
/// and `put` are inlined into the caller.
///
/// # Panics
///
/// If `input` is shorter than `4 * W` bytes.
#[inline(always)]
pub(crate) fn unpack32_with<const W: usize>(input: &[u8], mut put: impl FnMut(usize, u32)) {
    if W == 0 {
        unroll32!(i => {
            put(i, 0);
        });
        return;
    }

    let input = &input[..4 * W];
    let mut words = [0u32; W];
    for (w, c) in words.iter_mut().zip(input.as_chunks::<4>().0) {
        *w = u32::from_le_bytes(*c);
    }

    let mask = low_bits(W as u32) as u32;
    unroll32!(i => {
        let bit = i * W;
        let (w, s) = (bit / 32, bit % 32);
        let mut v = words[w] >> s;

        if s + W > 32 {
            v |= words[w + 1] << (32 - s);
        }

        put(i, v & mask);
    });
}

/// [`unpack32`] narrowed to `T` in a 32-element fixed array.
#[inline(always)]
fn unpack32_array<const W: usize, T: Lane + Default>(input: &[u8]) -> [T; 32] {
    let mut vals = [T::default(); 32];
    unpack32_with::<W>(input, |i, v| vals[i] = T::from_u32(v));
    vals
}

/// Packs whole 32-value chunks at runtime bit width `w` (`17..=31`) using a
/// 64-bit accumulator to avoid spilling wide `[u32; W]` arrays.
#[inline(never)]
fn pack_chunks_wide(w: usize, chunks: &[[u32; 32]], out: &mut [u8]) {
    debug_assert!((17..=31).contains(&w));
    let stride = 4 * w;
    assert!(out.len() >= chunks.len() * stride);
    let w_u32 = w as u32;
    for (c, dst_chunk) in chunks.iter().zip(out.chunks_exact_mut(stride)) {
        let mut acc = 0u64;
        let mut bits = 0u32;
        let mut words = dst_chunk.as_chunks_mut::<4>().0.iter_mut();
        for &v in c {
            acc |= u64::from(v) << bits;
            bits += w_u32;
            if bits >= 32 {
                *words.next().expect("32 * w bits emit exactly w u32 words") =
                    (acc as u32).to_le_bytes();
                acc >>= 32;
                bits -= 32;
            }
        }
        debug_assert_eq!(bits, 0);
        debug_assert_eq!(words.len(), 0);
    }
}

/// Unpacks whole 32-value groups at runtime bit width `w` (`17..=31`) without
/// instantiating wide stack-spilling `unroll32!` bodies on x86_64 (where
/// [`avx2`] already handles `1..=25` at runtime).
#[cfg(any(target_arch = "x86_64", test))]
#[inline(never)]
fn unpack_groups_u32_wide(w: usize, src: &[u8], out: &mut InitCursor<'_, u32>, groups: usize) {
    let loader = raw::WideGroups32::new(w, src, groups);
    out.write_arrays_with(groups, |g| loader.load(g));
}

/// Packs whole 32-value chunks at runtime `bit_width` (`0..=32`) into `out`,
/// writing `chunks.len() * 4 * bit_width` bytes.
#[inline(never)]
pub(crate) fn pack_chunks(bit_width: u8, chunks: &[[u32; 32]], out: &mut [u8]) {
    if bit_width == 0 || chunks.is_empty() {
        return;
    }
    if (17..=31).contains(&bit_width) {
        pack_chunks_wide(usize::from(bit_width), chunks, out);
        return;
    }
    if bit_width == 32 {
        for (c, dst) in chunks.iter().zip(out.as_chunks_mut::<128>().0) {
            for (&v, bytes) in c.iter().zip(dst.as_chunks_mut::<4>().0) {
                *bytes = v.to_le_bytes();
            }
        }
        return;
    }
    with_bit_width!(
        bit_width,
        [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16],
        W => {
            for (c, dst) in chunks.iter().zip(out.as_chunks_mut::<{ 4 * W }>().0) {
                pack32::<W>(c, dst);
            }
        },
        _ => unreachable!("bit width {bit_width}")
    );
}

/// Packs `values` at runtime `bit_width` (`0..=32`) into
/// `values.len().div_ceil(8) * bit_width` bytes at the start of `out`, padding
/// the last group of 8 values with zeros.
pub(crate) fn pack_values(bit_width: u8, values: &[u32], out: &mut [u8]) {
    if bit_width == 0 || values.is_empty() {
        return;
    }
    let w = usize::from(bit_width);
    let (chunks, rem) = values.as_chunks::<32>();
    let prefix = chunks.len() * 4 * w;
    pack_chunks(bit_width, chunks, &mut out[..prefix]);
    if !rem.is_empty() {
        let mut buf = [0u32; 32];
        buf[..rem.len()].copy_from_slice(rem);
        let mut tmp = [0u8; 128];
        pack_chunks(bit_width, std::slice::from_ref(&buf), &mut tmp[..4 * w]);
        let bytes = rem.len().div_ceil(8) * w;
        out[prefix..prefix + bytes].copy_from_slice(&tmp[..bytes]);
    }
}

/// Unpacks `groups` full 32-value groups at runtime `bit_width` (`0..=32`)
/// from the front of `src` into `out`.
///
/// Panics if `bit_width` is in `1..=32` and `src.len() < groups * 4 * bit_width`.
#[inline(never)]
pub(crate) fn unpack_groups_u32(
    bit_width: u8,
    src: &[u8],
    out: &mut InitCursor<'_, u32>,
    groups: usize,
) {
    if groups == 0 {
        return;
    }
    let total = groups
        .checked_mul(32)
        .expect("bitpack output length overflow");
    if (1..=32).contains(&bit_width) {
        let need = groups
            .checked_mul(4 * usize::from(bit_width))
            .expect("bitpack src length overflow");
        assert!(src.len() >= need);
    }
    #[cfg(target_arch = "x86_64")]
    if (17..=31).contains(&bit_width) {
        unpack_groups_u32_wide(usize::from(bit_width), src, out, groups);
    } else if bit_width == 32 {
        out.write_map(&src.as_chunks::<4>().0[..total], u32::from_le_bytes);
    } else {
        with_bit_width!(
            bit_width,
            [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16],
            W => {
                out.write_map_arrays(&src.as_chunks::<{ 4 * W }>().0[..groups], |bytes| {
                    unpack32_array::<W, u32>(bytes)
                });
            },
            _ => {
                out.write_fill(total, 0);
            }
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    if bit_width == 32 {
        out.write_map(&src.as_chunks::<4>().0[..total], u32::from_le_bytes);
    } else {
        with_bit_width!(
            bit_width,
            [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31],
            W => {
                out.write_map_arrays(&src.as_chunks::<{ 4 * W }>().0[..groups], |bytes| {
                    unpack32_array::<W, u32>(bytes)
                });
            },
            _ => {
                out.write_fill(total, 0);
            }
        );
    }
}

/// Expands `$body` with `const $W: usize` set to the value of `$width` if it is one of
/// the listed literals, else evaluates `$fallback`.
macro_rules! with_bit_width {
    ($width:expr, [$($n:literal)*], $W:ident => $body:expr, _ => $fallback:expr) => {
        match $width {
            $($n => {
                const $W: usize = $n;
                $body
            })*
            _ => $fallback,
        }
    };
}
pub(crate) use with_bit_width;

/// An integer that unpacked values are narrowed to.
pub(crate) trait Lane: Copy {
    /// The widest values it holds, in bits.
    const MAX_WIDTH: u8;

    fn from_u32(v: u32) -> Self;

    /// Writes `count` values `offset..offset + count` of the `bit_width`-bit
    /// values packed in `data` into `out`, and returns their maximum if `MAX`
    /// (else 0).
    ///
    /// Every requested element is written, whatever the arguments: values past
    /// the end of `data` read as zeros, and all values are zeros if `bit_width`
    /// exceeds [`Self::MAX_WIDTH`].
    fn unpack_cursor<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut InitCursor<'_, Self>,
        count: usize,
    ) -> u32;

    /// [`Self::unpack_cursor`] over a [`BitPackedSlice`]: a kernel may read
    /// words of `slice.stream()` past `slice.data()`, using only the bits of
    /// `slice.data()`.
    #[inline]
    fn unpack_stream_cursor<const MAX: bool>(
        bit_width: u8,
        slice: BitPackedSlice<'_>,
        offset: usize,
        out: &mut InitCursor<'_, Self>,
        count: usize,
    ) -> u32 {
        Self::unpack_cursor::<MAX>(bit_width, slice.data(), offset, out, count)
    }
}

/// [`Lane::unpack_cursor`] into initialized elements.
#[inline]
pub(crate) fn unpack_into<T: Lane, const MAX: bool>(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [T],
) -> u32 {
    let n = out.len();
    overwrite_slice(out, |cursor| {
        T::unpack_cursor::<MAX>(bit_width, data, offset, cursor, n)
    })
}

impl Lane for u32 {
    const MAX_WIDTH: u8 = 32;

    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v
    }

    #[inline]
    fn unpack_cursor<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut InitCursor<'_, Self>,
        count: usize,
    ) -> u32 {
        unpack_u32_cursor(bit_width, data, offset, out, count, MAX)
    }

    /// On x86_64 with AVX2, the whole groups of 32 values of up to
    /// `avx2::MAX_WIDTH` bits unpack 8 at a time, with their maximum in
    /// the same pass, when `slice.stream()` has the 16 bytes past them that
    /// the loads read; the rest as [`Self::unpack_cursor`] does.
    #[inline]
    fn unpack_stream_cursor<const MAX: bool>(
        bit_width: u8,
        slice: BitPackedSlice<'_>,
        offset: usize,
        out: &mut InitCursor<'_, Self>,
        count: usize,
    ) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            let w = usize::from(bit_width);
            let data = slice.data();
            let stream = slice.stream();
            if (1..=avx2::MAX_WIDTH).contains(&w)
                && count > 0
                && offset.is_multiple_of(8)
                && count.is_multiple_of(8)
            {
                let first = (offset / 8).saturating_mul(w);
                let groups8 = count / 8;
                let bytes = groups8.saturating_mul(w);
                if first <= data.len()
                    && data.len() - first >= bytes
                    && avx2::safe_groups8_dyn(w, stream, first, groups8) == groups8
                {
                    // SAFETY: [cpu-feature] `safe_groups8_dyn` confirmed AVX2 support.
                    #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
                    return unsafe { avx2::unpack_cursor::<MAX>(w, &stream[first..], out, count) };
                }
            }
            unpack_u32_stream_cursor_slow(bit_width, slice, offset, out, count, MAX)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unpack_u32_cursor(bit_width, slice.data(), offset, out, count, MAX)
    }
}

#[inline(never)]
fn unpack_u32_cursor(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut InitCursor<'_, u32>,
    count: usize,
    compute_max: bool,
) -> u32 {
    if count == 0 {
        return 0;
    }
    if bit_width == 0 || bit_width > 32 {
        out.write_fill(count, 0);
        return 0;
    }
    let w = usize::from(bit_width);
    let stride = 4 * w;
    // Fast path for byte-aligned exact multiples of 32 (the common block size
    // in RLE_DICTIONARY and DELTA_BINARY_PACKED): skips `Whole32` splitting.
    if offset.is_multiple_of(8) && count.is_multiple_of(32) {
        let first = (offset / 8).saturating_mul(w);
        let groups = count / 32;
        if let Some(need) = groups.checked_mul(stride)
            && let Some(src) = data.get(first..)
            && src.len() >= need
        {
            let start = out.len();
            unpack_groups_u32(bit_width, &src[..need], out, groups);
            return if compute_max {
                out.as_slice()[start..].iter().fold(0, |m, &v| m.max(v))
            } else {
                0
            };
        }
    }
    let split = Whole32::new_dyn(w, data, offset, count);
    let tail_len = count - split.head - 32 * split.groups;
    let start = out.len();
    if split.head > 0 {
        unpack_chunks_dyn(w, data, offset, out, split.head);
    }
    if split.groups > 0 {
        unpack_groups_u32(
            bit_width,
            &split.src[..split.groups * stride],
            out,
            split.groups,
        );
    }
    if tail_len > 0 {
        unpack_chunks_dyn(w, data, split.tail_offset, out, tail_len);
    }
    if compute_max {
        out.as_slice()[start..].iter().fold(0, |m, &v| m.max(v))
    } else {
        0
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn unpack_u32_stream_cursor_slow(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    out: &mut InitCursor<'_, u32>,
    count: usize,
    compute_max: bool,
) -> u32 {
    let w = usize::from(bit_width);
    let data = slice.data();
    if !(1..=avx2::MAX_WIDTH).contains(&w) || count == 0 {
        return unpack_u32_cursor(bit_width, data, offset, out, count, compute_max);
    }
    let stream = slice.stream();
    let split = Whole32::new_dyn(w, data, offset, count);
    if split.groups > 0 {
        let first = (offset + split.head) / 8 * w;
        let safe32 = avx2::safe_groups32_dyn(w, stream, first, split.groups);
        if safe32 > 0 {
            let tail_len = count - split.head - 32 * split.groups;
            let mut max = 0u32;
            if split.head > 0 {
                let start = out.len();
                unpack_chunks_dyn(w, data, offset, out, split.head);
                if compute_max {
                    max = out.as_slice()[start..].iter().fold(max, |m, &v| m.max(v));
                }
            }
            // SAFETY: [cpu-feature] `safe_groups32_dyn` confirmed AVX2 support.
            #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
            let avx_max = unsafe {
                if compute_max {
                    avx2::unpack_cursor::<true>(w, &stream[first..], out, 32 * safe32)
                } else {
                    avx2::unpack_cursor::<false>(w, &stream[first..], out, 32 * safe32)
                }
            };
            max = max.max(avx_max);
            let rem_groups = split.groups - safe32;
            if rem_groups > 0 {
                let start = out.len();
                unpack_groups_u32(bit_width, &split.src[safe32 * 4 * w..], out, rem_groups);
                if compute_max {
                    max = out.as_slice()[start..].iter().fold(max, |m, &v| m.max(v));
                }
            }
            if tail_len > 0 {
                let start = out.len();
                unpack_chunks_dyn(w, data, split.tail_offset, out, tail_len);
                if compute_max {
                    max = out.as_slice()[start..].iter().fold(max, |m, &v| m.max(v));
                }
            }
            return max;
        }
    }
    unpack_u32_cursor(bit_width, data, offset, out, count, compute_max)
}

impl Lane for u8 {
    const MAX_WIDTH: u8 = 8;

    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u8
    }

    #[inline]
    fn unpack_cursor<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut InitCursor<'_, Self>,
        count: usize,
    ) -> u32 {
        if MAX {
            unpack_u8_cursor_max(bit_width, data, offset, out, count)
        } else {
            unpack_u8_cursor_nomax(bit_width, data, offset, out, count)
        }
    }
}

#[inline(never)]
fn unpack_u8_cursor_max(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut InitCursor<'_, u8>,
    count: usize,
) -> u32 {
    if (1..=4).contains(&bit_width) {
        return unpack_bytes_narrow::<true>(bit_width, data, offset, out, count);
    }
    unpack_u8_wide(bit_width, data, offset, out, count, true)
}

#[inline(never)]
fn unpack_u8_cursor_nomax(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut InitCursor<'_, u8>,
    count: usize,
) -> u32 {
    if (1..=4).contains(&bit_width) {
        return unpack_bytes_narrow::<false>(bit_width, data, offset, out, count);
    }
    unpack_u8_wide(bit_width, data, offset, out, count, false)
}

#[inline(never)]
fn unpack_u8_wide(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut InitCursor<'_, u8>,
    count: usize,
    compute_max: bool,
) -> u32 {
    if count == 0 {
        return 0;
    }
    if !(5..=8).contains(&bit_width) {
        out.write_fill(count, 0);
        return 0;
    }
    let w = usize::from(bit_width);
    let split = Whole32::new_dyn(w, data, offset, count);
    let tail_len = count - split.head - 32 * split.groups;
    let start = out.len();
    if split.head > 0 {
        unpack_chunks_dyn(w, data, offset, out, split.head);
    }
    if split.groups > 0 {
        with_bit_width!(
            bit_width,
            [5 6 7 8],
            W => {
                out.write_map_arrays(&split.src.as_chunks::<{ 4 * W }>().0[..split.groups], |bytes| {
                    unpack32_array::<W, u8>(bytes)
                });
            },
            _ => unreachable!()
        );
    }
    if tail_len > 0 {
        unpack_chunks_dyn(w, data, split.tail_offset, out, tail_len);
    }
    if compute_max {
        u32::from(out.as_slice()[start..].iter().fold(0, |m, &v| m.max(v)))
    } else {
        0
    }
}

/// The 8 values of `W` (1 to 4) bits of the low `8 * W` bits of `x`, one
/// per byte, the first the lowest: each step halves the groups of values
/// and moves the upper half up.
#[inline(always)]
fn spread8<const W: usize>(x: u64) -> u64 {
    let mut x = x;
    x = (x | (x << (32 - 4 * W))) & (0x0000_0001_0000_0001 * low_bits(4 * W as u32));
    x = (x | (x << (16 - 2 * W))) & (0x0001_0001_0001_0001 * low_bits(2 * W as u32));
    (x | (x << (8 - W))) & (0x0101_0101_0101_0101 * low_bits(W as u32))
}

/// Loads `W` (`1..=4`) little-endian bytes from `chunk` into the low bits of a
/// `u64` without stack-array zeroing or slice copies.
#[inline(always)]
fn load_w_bytes<const W: usize>(chunk: &[u8; W]) -> u64 {
    match W {
        1 => u64::from(chunk[0]),
        2 => u64::from(u16::from_le_bytes([chunk[0], chunk[1]])),
        3 => u64::from(u16::from_le_bytes([chunk[0], chunk[1]])) | (u64::from(chunk[2]) << 16),
        4 => u64::from(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        _ => unreachable!("W is 1..=4"),
    }
}

/// AVX2+BMI2 32-byte-at-a-time unpacker for `u8` values of `W` (`1..=4`) bits,
/// using 4x `_pdep_u64` and fusing `_mm256_max_epu8` when `MAX` is true.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,bmi2")]
fn unpack_bytes_avx2_bmi2<const W: usize, const MAX: bool>(
    src: &[u8],
    out: &mut InitCursor<'_, u8>,
    groups8: usize,
) -> u8 {
    use std::arch::x86_64::{
        _mm_extract_epi16, _mm_max_epu8, _mm_srli_si128, _mm256_extracti128_si256, _mm256_max_epu8,
        _mm256_set_epi64x, _mm256_setzero_si256, _pdep_u64,
    };

    const { assert!(W >= 1) };
    const { assert!(W <= 4) };
    let pdep_mask: u64 = match W {
        1 => 0x0101_0101_0101_0101,
        2 => 0x0303_0303_0303_0303,
        3 => 0x0707_0707_0707_0707,
        4 => 0x0F0F_0F0F_0F0F_0F0F,
        _ => unreachable!(),
    };

    let src_chunks = &src.as_chunks::<W>().0[..groups8];
    let (src_quads, src_tail) = src_chunks.as_chunks::<4>();
    let mut vmax = _mm256_setzero_si256();
    out.write_map_arrays(src_quads, |q| {
        let w0 = _pdep_u64(load_w_bytes::<W>(&q[0]), pdep_mask);
        let w1 = _pdep_u64(load_w_bytes::<W>(&q[1]), pdep_mask);
        let w2 = _pdep_u64(load_w_bytes::<W>(&q[2]), pdep_mask);
        let w3 = _pdep_u64(load_w_bytes::<W>(&q[3]), pdep_mask);
        let v = _mm256_set_epi64x(w3 as i64, w2 as i64, w1 as i64, w0 as i64);
        if MAX {
            vmax = _mm256_max_epu8(vmax, v);
        }
        crate::simd::x86::m256i_to_u8x32(v)
    });

    let mut top = if MAX {
        let lo = _mm256_extracti128_si256::<0>(vmax);
        let hi = _mm256_extracti128_si256::<1>(vmax);
        let m16 = _mm_max_epu8(lo, hi);
        let m8 = _mm_max_epu8(m16, _mm_srli_si128::<8>(m16));
        let m4 = _mm_max_epu8(m8, _mm_srli_si128::<4>(m8));
        let m2 = _mm_max_epu8(m4, _mm_srli_si128::<2>(m4));
        let pair = _mm_extract_epi16::<0>(m2) as u16;
        (pair as u8).max((pair >> 8) as u8)
    } else {
        0
    };

    out.write_map_arrays(src_tail, |chunk| {
        let bytes = _pdep_u64(load_w_bytes::<W>(chunk), pdep_mask).to_le_bytes();
        if MAX {
            for b in bytes {
                top = top.max(b);
            }
        }
        bytes
    });
    top
}

/// Unpacks `u8` values of `bit_width` (`1..=4`), sharing head/tail handling
/// across widths and specializing only the aligned 8-value full-group loop.
fn unpack_bytes_narrow<const MAX: bool>(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut InitCursor<'_, u8>,
    count: usize,
) -> u32 {
    let w = usize::from(bit_width);
    let mut top = 0u8;
    let skip = offset % 8;
    let head = ((8 - skip) % 8).min(count);
    if head > 0 {
        let start = out.len();
        unpack_chunks_dyn(w, data, offset, out, head);
        if MAX {
            top = out.as_slice()[start..].iter().fold(top, |m, &v| m.max(v));
        }
    }
    let rest_len = count - head;
    let body_offset = offset.saturating_add(head);
    let g = body_offset / 8;
    let full_groups = (data.len() / w).saturating_sub(g).min(rest_len / 8);
    if full_groups > 0 {
        let src = &data[g * w..(g + full_groups) * w];
        let body_top = with_bit_width!(
            bit_width,
            [1 2 3 4],
            W => unpack_bytes_full_w::<W, MAX>(src, out, full_groups),
            _ => unreachable!()
        );
        if MAX {
            top = top.max(body_top);
        }
    }
    let rem_start = full_groups * 8;
    let rem_len = rest_len - rem_start;
    if rem_len > 0 {
        let start = out.len();
        unpack_chunks_dyn(w, data, body_offset.saturating_add(rem_start), out, rem_len);
        if MAX {
            top = out.as_slice()[start..].iter().fold(top, |m, &v| m.max(v));
        }
    }
    if MAX { top.into() } else { 0 }
}

#[cfg_attr(
    all(target_arch = "x86_64", not(miri)),
    expect(unsafe_code, reason = "AVX2/BMI2 runtime feature dispatch")
)]
#[inline(always)]
fn unpack_bytes_full_w<const W: usize, const MAX: bool>(
    src: &[u8],
    out: &mut InitCursor<'_, u8>,
    groups8: usize,
) -> u8 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if groups8 >= 4 && std::is_x86_feature_detected!("avx2") && crate::cpu::has_fast_bmi2() {
        // SAFETY: [cpu-feature] AVX2 and fast BMI2 checked above.
        return unsafe { unpack_bytes_avx2_bmi2::<W, MAX>(src, out, groups8) };
    }
    let mut max8 = [0u8; 8];
    out.write_map_arrays(&src.as_chunks::<W>().0[..groups8], |chunk| {
        let bytes = spread8::<W>(load_w_bytes::<W>(chunk)).to_le_bytes();
        if MAX {
            for (m, &b) in max8.iter_mut().zip(&bytes) {
                *m = (*m).max(b);
            }
        }
        bytes
    });
    if MAX {
        max8.into_iter().fold(0, u8::max)
    } else {
        0
    }
}

/// How the values `offset..offset + n` of the `w`-bit values packed in a
/// buffer split for unpacking 32 at a time from where they start a byte: the
/// `head` (at most 7) values before the first at a multiple of 8, `groups`
/// whole groups of 32 whose bytes are all present, and the values after,
/// from `tail_offset`.
pub(crate) struct Whole32<'a> {
    head: usize,
    groups: usize,
    tail_offset: usize,
    /// The bytes from the first group on.
    src: &'a [u8],
}

impl<'a> Whole32<'a> {
    #[inline(always)]
    pub(crate) const fn head(&self) -> usize {
        self.head
    }

    #[inline(always)]
    pub(crate) const fn groups(&self) -> usize {
        self.groups
    }

    #[inline(always)]
    pub(crate) const fn tail_offset(&self) -> usize {
        self.tail_offset
    }

    #[inline(always)]
    pub(crate) const fn src(&self) -> &'a [u8] {
        self.src
    }

    /// The split of the values `offset..offset + n` of `data`, at runtime bit
    /// width `w` of 1 to 32 (at 0, no group).
    #[inline]
    pub(crate) fn new_dyn(w: usize, data: &'a [u8], offset: usize, n: usize) -> Self {
        let head = (offset.wrapping_neg() % 8).min(n);
        // A multiple of 8 unless `n` is within the head; the byte of the
        // first group saturates, as a position past `data` reads as zeros.
        let pos = offset.saturating_add(head);
        let src = data.get((pos / 8).saturating_mul(w)..).unwrap_or_default();
        let wanted = (n - head) / 32;
        let stride = 4 * w;
        let groups = if w == 0 {
            0
        } else if wanted
            .checked_mul(stride)
            .is_some_and(|need| need <= src.len())
        {
            wanted
        } else {
            src.len() / stride
        };
        Self {
            head,
            groups,
            tail_offset: pos.saturating_add(32 * groups),
            src,
        }
    }
}

/// Unpacks `count` exact values at runtime bit width `w` (`1..=32`) for
/// unaligned heads (`< 8`) and trailing tails (`< 32` or past `data.len()`).
/// Bits past `data.len()` or overflowing `usize` read as zeros.
#[inline(never)]
fn unpack_chunks_dyn<T: Lane>(
    w: usize,
    data: &[u8],
    offset: usize,
    out: &mut InitCursor<'_, T>,
    count: usize,
) {
    debug_assert!((1..=32).contains(&w));
    let mask = low_bits(w as u32) as u32;
    let mut pos = offset;
    let mut rem = count;
    if w <= 8 && pos.is_multiple_of(8) && rem >= 8 {
        let groups = rem / 8;
        if let Some(first_byte) = (pos / 8).checked_mul(w)
            && first_byte.checked_add(groups.saturating_mul(w)).is_some()
        {
            out.write_arrays_with::<8>(groups, |g| {
                let mut x = read_u64_le(data, first_byte + g * w);
                std::array::from_fn(|_| {
                    let v = T::from_u32((x as u32) & mask);
                    x >>= w;
                    v
                })
            });
            pos += groups * 8;
            rem -= groups * 8;
        }
    }
    if rem == 0 {
        return;
    }
    if pos
        .checked_add(rem)
        .and_then(|end| end.checked_mul(w))
        .is_some()
    {
        let mut bit = pos * w;
        out.write_with(rem, |_| {
            let v = ((read_u64_le(data, bit >> 3) >> (bit & 7)) as u32) & mask;
            bit += w;
            T::from_u32(v)
        });
    } else {
        out.write_with(rem, |i| {
            let v = match pos.checked_add(i).and_then(|idx| idx.checked_mul(w)) {
                Some(bit) => ((read_u64_le(data, bit >> 3) >> (bit & 7)) as u32) & mask,
                None => 0,
            };
            T::from_u32(v)
        });
    }
}

/// The bytes that hold the first `num_values` values of `bit_width` bits, or `None`
/// if the count overflows `usize`.
pub fn packed_len(num_values: usize, bit_width: u8) -> Option<usize> {
    usize::try_from((num_values as u128 * u128::from(bit_width)).div_ceil(8)).ok()
}

/// Appends the values `offset..offset + n` of the `bit_width`-bit values packed
/// LSB-first in `data` to `out`: the inverse of [`pack`].
///
/// Fails if `bit_width` exceeds 32 or `data` ends before the last value does,
/// and leaves `out` as it was then. At bit width 0 the values take no bytes:
/// the caller bounds `n`.
pub fn unpack(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    n: usize,
    out: &mut Vec<u32>,
) -> Result<()> {
    unpack_vec::<false>(bit_width, BitPackedSlice::new(data), offset, n, out).map(drop)
}

/// [`unpack`], which also returns the largest of the values appended (0 if
/// `n` is 0), over a [`BitPackedSlice`] whose trailing slack words may be
/// read past `slice.data()` for SIMD acceleration while only using the bits
/// of the values in `slice.data()`.
pub fn unpack_max_in_stream(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    n: usize,
    out: &mut Vec<u32>,
) -> Result<u32> {
    unpack_vec::<true>(bit_width, slice, offset, n, out)
}

/// Unpacks `out.len()` values of `bit_width` bits from `slice` starting at
/// value index `offset` into `out`.
#[inline]
pub(crate) fn unpack_stream(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    out: &mut [u32],
) {
    let n = out.len();
    overwrite_slice(out, |cursor| {
        u32::unpack_stream_cursor::<false>(bit_width, slice, offset, cursor, n);
    });
}

/// Unpacks `out.len()` values of `bit_width` bits from `slice` starting at
/// value index `offset` into `out` and returns their maximum, using AVX2 over
/// `slice.stream()` when available and 16 bytes of slack follow.
#[inline]
pub(crate) fn unpack_stream_max(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    out: &mut [u32],
) -> u32 {
    let n = out.len();
    overwrite_slice(out, |cursor| {
        u32::unpack_stream_cursor::<true>(bit_width, slice, offset, cursor, n)
    })
}

/// [`unpack_max_in_stream`], which returns the maximum only if `MAX` (else 0).
#[inline]
fn unpack_vec<const MAX: bool>(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    n: usize,
    out: &mut Vec<u32>,
) -> Result<u32> {
    if bit_width > 32 {
        return Err(ParquetError::general_fmt(format_args!(
            "invalid bit width {bit_width}"
        )));
    }

    let end = offset
        .checked_add(n)
        .and_then(|end| packed_len(end, bit_width));

    if end.is_none_or(|end| end > slice.len()) {
        return Err(ParquetError::eof_fmt(format_args!(
            "{n} bit-packed values from {offset} of {bit_width} bits overrun {} bytes",
            slice.len()
        )));
    }

    try_extend_with(out, n, |cursor| {
        Ok(u32::unpack_stream_cursor::<MAX>(
            bit_width, slice, offset, cursor, n,
        ))
    })
}

/// AVX2 unpacking of values of up to 25 bits, 8 at a time: the 4 bytes
/// that hold each of 4 values gathered into its 32-bit lane of a 128-bit
/// half by a byte shuffle, shifted right by its bit offset in them and
/// masked.
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cvtepu32_epi64,
        _mm256_extracti128_si256, _mm256_max_epu32, _mm256_set_m128i, _mm256_set1_epi32,
        _mm256_set1_epi64x, _mm256_setr_epi64x, _mm256_setzero_si256, _mm256_shuffle_epi8,
        _mm256_srlv_epi32, _mm256_srlv_epi64,
    };

    use super::raw::StridedChunks16;
    use crate::buffers::InitCursor;
    use crate::simd::x86::{
        load_m128i, load_m256i, load_m256i_u32, m256i_to_u32x8, m256i_to_u64x4,
    };

    /// Bounds-checked AVX2 8-value (`u32`) bit-packed group loader.
    pub(crate) struct Avx2Groups8<'a> {
        chunks: StridedChunks16<'a, 2>,
        shuffle: __m256i,
        shifts: __m256i,
        mask: __m256i,
    }

    impl Avx2Groups8<'_> {
        #[inline(always)]
        pub(crate) fn len(&self) -> usize {
            self.chunks.len()
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        pub(crate) fn load(&self, k: usize) -> __m256i {
            let [lo, hi] = self.chunks.load(k);
            let v = _mm256_shuffle_epi8(
                _mm256_set_m128i(load_m128i(hi), load_m128i(lo)),
                self.shuffle,
            );
            _mm256_and_si256(_mm256_srlv_epi32(v, self.shifts), self.mask)
        }
    }

    /// Bounds-checked AVX2 8-value (`2 x 4 u64`) bit-packed group loader.
    pub(crate) struct Avx2Groups8U64<'a> {
        chunks: StridedChunks16<'a, 4>,
        shuf_lo: __m256i,
        shift_lo: __m256i,
        shuf_hi: __m256i,
        shift_hi: __m256i,
        mask: __m256i,
    }

    impl Avx2Groups8U64<'_> {
        #[inline(always)]
        pub(crate) fn len(&self) -> usize {
            self.chunks.len()
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        pub(crate) fn load(&self, k: usize) -> (__m256i, __m256i) {
            let [q0, q1, q2, q3] = self.chunks.load(k);
            let raw_lo = _mm256_shuffle_epi8(
                _mm256_set_m128i(load_m128i(q1), load_m128i(q0)),
                self.shuf_lo,
            );
            let raw_hi = _mm256_shuffle_epi8(
                _mm256_set_m128i(load_m128i(q3), load_m128i(q2)),
                self.shuf_hi,
            );
            (
                _mm256_and_si256(_mm256_srlv_epi64(raw_lo, self.shift_lo), self.mask),
                _mm256_and_si256(_mm256_srlv_epi64(raw_hi, self.shift_hi), self.mask),
            )
        }
    }

    /// The widest values unpacked into 32-bit lanes, whose 4 bytes fit within
    /// the 16 loaded for their half (`7 + W <= 32`).
    pub(crate) const MAX_WIDTH: usize = 25;

    /// The widest values unpacked into 64-bit lanes via byte shuffle + shift,
    /// whose 8 bytes fit within the 16 loaded for their pair (`7 + W <= 64`).
    pub(crate) const MAX_WIDTH_U64: usize = 57;

    /// The byte shuffle and the shifts that unpack 8 values of `w` bits from
    /// the bytes from a group of 8 on, the second half from byte
    /// `4 * w / 8`.
    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    struct Consts {
        shuffle: [u8; 32],
        shifts: [u32; 8],
    }

    const fn make_consts_u32(w: usize) -> Consts {
        let w = if w >= 1 && w <= MAX_WIDTH { w } else { 1 };
        let (mut shuffle, mut shifts) = ([0u8; 32], [0u32; 8]);
        let mut i = 0;
        while i < 8 {
            let half = i / 4;
            let bit = i * w - 8 * (half * (4 * w / 8));
            let mut b = 0;
            while b < 4 {
                shuffle[16 * half + 4 * (i % 4) + b] = (bit / 8 + b) as u8;
                b += 1;
            }
            shifts[i] = (bit % 8) as u32;
            i += 1;
        }
        Consts { shuffle, shifts }
    }

    static CONSTS_U32: [Consts; MAX_WIDTH + 1] = {
        let mut table = [make_consts_u32(1); MAX_WIDTH + 1];
        let mut w = 1;
        while w <= MAX_WIDTH {
            table[w] = make_consts_u32(w);
            w += 1;
        }
        table
    };

    /// Returns the AVX2 shuffle and shift tables for unpacking 8 `w`-bit values
    /// (`1 <= w <= MAX_WIDTH`).
    #[inline]
    pub(crate) fn consts_dyn(w: usize) -> (&'static [u8; 32], &'static [u32; 8]) {
        debug_assert!((1..=MAX_WIDTH).contains(&w));
        let c = &CONSTS_U32[w];
        (&c.shuffle, &c.shifts)
    }

    /// Like [`safe_groups8_dyn`], assuming the caller has already verified AVX2
    /// support.
    #[inline]
    pub(crate) fn safe_groups8_unchecked_dyn(
        w: usize,
        data_len: usize,
        start: usize,
        max_groups: usize,
    ) -> usize {
        if max_groups == 0 || w == 0 || w > MAX_WIDTH {
            return 0;
        }
        // Group `k` (0 <= k < g) reads 16 bytes at `start + k * w` and
        // `start + k * w + (4 * w / 8)`.
        let last_tail = (4 * w / 8) + 16;
        let Some(avail) = data_len.checked_sub(start.saturating_add(last_tail)) else {
            return 0;
        };
        if (max_groups - 1)
            .checked_mul(w)
            .is_some_and(|need| need <= avail)
        {
            max_groups
        } else {
            avail / w + 1
        }
    }

    /// Number of leading 8-value groups (up to `max_groups`) that can be safely
    /// unpacked with AVX2 from `data[start..]` with every 16-byte load staying
    /// within `data`.
    #[inline]
    pub(crate) fn safe_groups8_dyn(
        w: usize,
        data: &[u8],
        start: usize,
        max_groups: usize,
    ) -> usize {
        if !std::is_x86_feature_detected!("avx2") {
            return 0;
        }
        safe_groups8_unchecked_dyn(w, data.len(), start, max_groups)
    }

    /// Number of leading 8-value groups (up to `max_groups`) that can be safely
    /// unpacked into 64-bit lanes (`w <= MAX_WIDTH_U64`) assuming AVX2 support.
    #[inline]
    pub(crate) fn safe_groups8_u64_unchecked_dyn(
        w: usize,
        data_len: usize,
        start: usize,
        max_groups: usize,
    ) -> usize {
        if max_groups == 0 || w == 0 || w > MAX_WIDTH_U64 {
            return 0;
        }
        // Group `k` (0 <= k < g) reads 16 bytes at offsets `0`, `2*w/8`,
        // `4*w/8`, and `6*w/8` from `start + k * w`.
        let last_tail = (6 * w / 8) + 16;
        let Some(avail) = data_len.checked_sub(start.saturating_add(last_tail)) else {
            return 0;
        };
        if (max_groups - 1)
            .checked_mul(w)
            .is_some_and(|need| need <= avail)
        {
            max_groups
        } else {
            avail / w + 1
        }
    }

    /// Number of leading 32-value groups (up to `max_groups32`) that can be
    /// safely unpacked into 64-bit lanes (`w <= MAX_WIDTH_U64`) with AVX2.
    #[inline]
    pub(crate) fn safe_groups32_u64_dyn(
        w: usize,
        data: &[u8],
        start: usize,
        max_groups32: usize,
    ) -> usize {
        if !std::is_x86_feature_detected!("avx2") {
            return 0;
        }
        safe_groups8_u64_unchecked_dyn(w, data.len(), start, max_groups32.saturating_mul(4)) / 4
    }

    /// Number of leading 32-value groups (up to `max_groups32`) that can be
    /// safely unpacked with AVX2 from `data[start..]`.
    #[inline]
    pub(crate) fn safe_groups32_dyn(
        w: usize,
        data: &[u8],
        start: usize,
        max_groups32: usize,
    ) -> usize {
        safe_groups8_dyn(w, data, start, max_groups32.saturating_mul(4)) / 4
    }

    /// Builds a bounds-checked AVX2 8-value (`u32`) bit-packed group loader
    /// from `data[start..]`, returning `None` if `width` is out of range or
    /// `data` lacks the trailing 16-byte load slack.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn try_groups8(
        width: usize,
        data: &[u8],
        start: usize,
        groups: usize,
    ) -> Option<Avx2Groups8<'_>> {
        if !(1..=MAX_WIDTH).contains(&width) {
            return None;
        }
        let c = &CONSTS_U32[width];
        let chunks = StridedChunks16::try_new(data, start, width, groups, [0, (4 * width) / 8])?;
        Some(Avx2Groups8 {
            chunks,
            shuffle: load_m256i(&c.shuffle),
            shifts: load_m256i_u32(&c.shifts),
            mask: _mm256_set1_epi32(super::low_bits(width as u32) as i32),
        })
    }

    /// Builds a bounds-checked AVX2 8-value (`u32`) bit-packed group loader.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn groups8(width: usize, src: &[u8], groups: usize) -> Avx2Groups8<'_> {
        try_groups8(width, src, 0, groups).expect("bit-packed slice too short for AVX2 groups")
    }

    /// Calls `put(k, v)` with the `k`-th 8 of the `8 * groups` values of `width`
    /// (`1..=25`) bits packed from `src` on.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn for_each8(
        width: usize,
        src: &[u8],
        groups: usize,
        mut put: impl FnMut(usize, __m256i),
    ) {
        if groups == 0 {
            return;
        }
        let g = groups8(width, src, groups);
        for k in 0..groups {
            put(k, g.load(k));
        }
    }

    /// Writes the `out.len()` (a multiple of 8) values of `width` bits packed
    /// from `src` on to `out`.
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_u32(width: usize, src: &[u8], out: &mut [u32]) {
        assert!(out.len().is_multiple_of(8));
        let (chunks, _) = out.as_chunks_mut::<8>();
        for_each8(width, src, chunks.len(), |k, v| {
            chunks[k] = m256i_to_u32x8(v);
        });
    }

    /// Writes `count` (a multiple of 8) values of `width` bits packed from
    /// `src` into `out`, returning their maximum if `MAX` (else 0).
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_cursor<const MAX: bool>(
        width: usize,
        src: &[u8],
        out: &mut InitCursor<'_, u32>,
        count: usize,
    ) -> u32 {
        assert!(count.is_multiple_of(8));
        let groups = count / 8;
        if groups == 0 {
            return 0;
        }
        let g = groups8(width, src, groups);
        let mut max = _mm256_setzero_si256();
        out.write_arrays_with(groups, |k| {
            let v = g.load(k);
            if MAX {
                max = _mm256_max_epu32(max, v);
            }
            m256i_to_u32x8(v)
        });
        if !MAX {
            return 0;
        }
        m256i_to_u32x8(max).into_iter().fold(0, u32::max)
    }

    /// [`unpack_u32`] to 64-bit lanes (`width <= MAX_WIDTH`).
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_u64(width: usize, src: &[u8], out: &mut [u64]) {
        assert!(out.len().is_multiple_of(8));
        let (chunks, _) = out.as_chunks_mut::<8>();
        for_each8(width, src, chunks.len(), |k, v| {
            let lo = m256i_to_u64x4(_mm256_cvtepu32_epi64(_mm256_castsi256_si128(v)));
            let hi = m256i_to_u64x4(_mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v)));
            chunks[k] = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        });
    }

    /// Byte shuffle and shift tables for unpacking 8 values of `w` (`1..=57`)
    /// bits directly into two 4×`u64` AVX2 registers.
    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    struct Consts64 {
        shuffle_lo: [u8; 32],
        shifts_lo: [u64; 4],
        shuffle_hi: [u8; 32],
        shifts_hi: [u64; 4],
    }

    const fn make_consts_u64(w: usize) -> Consts64 {
        let w = if w >= 1 && w <= MAX_WIDTH_U64 { w } else { 1 };
        let mut shuffle_lo = [0u8; 32];
        let mut shifts_lo = [0u64; 4];
        let mut shuffle_hi = [0u8; 32];
        let mut shifts_hi = [0u64; 4];

        let mut i = 0;
        while i < 4 {
            let half = i / 2;
            let base_byte = (2 * half * w) / 8;
            let rel_bit = i * w - 8 * base_byte;
            let byte = rel_bit / 8;
            let shift = rel_bit % 8;
            assert!(byte + 7 < 16);
            assert!(shift + w <= 64);
            let mut b = 0;
            while b < 8 {
                shuffle_lo[16 * half + 8 * (i % 2) + b] = (byte + b) as u8;
                b += 1;
            }
            shifts_lo[i] = shift as u64;
            i += 1;
        }

        let mut j = 0;
        while j < 4 {
            let half = j / 2;
            let idx = 4 + j;
            let base_byte = ((4 + 2 * half) * w) / 8;
            let rel_bit = idx * w - 8 * base_byte;
            let byte = rel_bit / 8;
            let shift = rel_bit % 8;
            assert!(byte + 7 < 16);
            assert!(shift + w <= 64);
            let mut b = 0;
            while b < 8 {
                shuffle_hi[16 * half + 8 * (j % 2) + b] = (byte + b) as u8;
                b += 1;
            }
            shifts_hi[j] = shift as u64;
            j += 1;
        }

        Consts64 {
            shuffle_lo,
            shifts_lo,
            shuffle_hi,
            shifts_hi,
        }
    }

    static CONSTS_U64: [Consts64; MAX_WIDTH_U64 + 1] = {
        let mut table = [make_consts_u64(1); MAX_WIDTH_U64 + 1];
        let mut w = 1;
        while w <= MAX_WIDTH_U64 {
            table[w] = make_consts_u64(w);
            w += 1;
        }
        table
    };

    /// Builds a bounds-checked AVX2 8-value (`2 x 4 u64`) bit-packed group
    /// loader from `data[start..]`, returning `None` if `width` is out of range
    /// or `data` lacks the trailing 16-byte load slack.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn try_groups8_u64(
        width: usize,
        data: &[u8],
        start: usize,
        groups: usize,
    ) -> Option<Avx2Groups8U64<'_>> {
        if !(1..=MAX_WIDTH_U64).contains(&width) {
            return None;
        }
        let c = &CONSTS_U64[width];
        let offs = [0, (2 * width) / 8, (4 * width) / 8, (6 * width) / 8];
        let chunks = StridedChunks16::try_new(data, start, width, groups, offs)?;
        Some(Avx2Groups8U64 {
            chunks,
            shuf_lo: load_m256i(&c.shuffle_lo),
            shift_lo: _mm256_setr_epi64x(
                c.shifts_lo[0].cast_signed(),
                c.shifts_lo[1].cast_signed(),
                c.shifts_lo[2].cast_signed(),
                c.shifts_lo[3].cast_signed(),
            ),
            shuf_hi: load_m256i(&c.shuffle_hi),
            shift_hi: _mm256_setr_epi64x(
                c.shifts_hi[0].cast_signed(),
                c.shifts_hi[1].cast_signed(),
                c.shifts_hi[2].cast_signed(),
                c.shifts_hi[3].cast_signed(),
            ),
            mask: _mm256_set1_epi64x(super::low_bits(width as u32) as i64),
        })
    }

    /// Builds a bounds-checked AVX2 8-value (`2 x 4 u64`) bit-packed group loader.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn groups8_u64(width: usize, src: &[u8], groups: usize) -> Avx2Groups8U64<'_> {
        try_groups8_u64(width, src, 0, groups)
            .expect("bit-packed slice too short for AVX2 u64 groups")
    }

    /// Writes the `out.len()` (a multiple of 8) values of `width` (`1..=57`) bits
    /// packed from `src` on to `out`.
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_u64_wide(width: usize, src: &[u8], out: &mut [u64]) {
        assert!(out.len().is_multiple_of(8));
        let (chunks, _) = out.as_chunks_mut::<8>();
        if chunks.is_empty() {
            return;
        }
        let g = groups8_u64(width, src, chunks.len());
        for (k, chunk) in chunks.iter_mut().enumerate() {
            let (lo4, hi4) = g.load(k);
            let lo = m256i_to_u64x4(lo4);
            let hi = m256i_to_u64x4(hi4);
            *chunk = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, lengths, or_miri, random_bytes};
    use rand::prelude::*;

    /// One value at a time, bit by bit.
    fn reference(data: &[u8], bit_width: u8, i: usize) -> u32 {
        let w = bit_width as usize;
        (0..w).fold(0, |v, b| {
            let pos = i * w + b;
            v | (u32::from((data[pos / 8] >> (pos % 8)) & 1) << b)
        })
    }

    #[test]
    fn read_u64_le_pads_with_zeros() {
        let data: Vec<u8> = (1..=11).collect();
        for at in 0..=data.len() + 2 {
            let want = (0..8).fold(0u64, |v, k| {
                v | (u64::from(data.get(at + k).copied().unwrap_or(0)) << (8 * k))
            });
            assert_eq!(read_u64_le(&data, at), want, "{at}");
        }
        assert_eq!(read_u64_le(&[], usize::MAX), 0);
    }

    #[test]
    fn unpack32_inverts_pack32() {
        fn check<const W: usize>(rng: &mut StdRng) {
            let values: [u32; 32] =
                std::array::from_fn(|_| rng.random::<u32>() & low_bits(W as u32) as u32);
            let mut packed = [0u8; 128];
            pack32::<W>(&values, &mut packed);
            assert_eq!(unpack32::<W>(&packed[..4 * W]), values, "W={W}");
            for (i, &v) in values.iter().enumerate() {
                assert_eq!(reference(&packed, W as u8, i), v);
            }
        }

        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..or_miri(20, 2) {
            seq(&mut rng);
        }

        fn seq(rng: &mut StdRng) {
            macro_rules! all {
                ($($w:literal)*) => { $(check::<$w>(rng);)* };
            }
            all!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
        }
    }

    #[test]
    fn unpack_any_range() {
        let mut rng = StdRng::seed_from_u64(2);
        for bit_width in 0..=32u8 {
            let n = rng.random_range(0..or_miri(300, 64));
            let data = random_bytes(&mut rng, packed_len(n, bit_width).unwrap());

            for _ in 0..or_miri(20, 2) {
                let offset = rng.random_range(0..=n);
                let len = rng.random_range(0..=n - offset);
                let mut out = vec![7];
                unpack(bit_width, &data, offset, len, &mut out).unwrap();
                let expected: Vec<u32> = std::iter::once(7)
                    .chain((offset..offset + len).map(|i| reference(&data, bit_width, i)))
                    .collect();
                assert_eq!(out, expected, "w={bit_width} offset={offset} len={len}");

                if packed_len(offset + len, bit_width).unwrap() > 0 {
                    let short = &data[..packed_len(offset + len, bit_width).unwrap() - 1];
                    assert!(unpack(bit_width, short, offset, len, &mut out).is_err());
                }
            }
        }

        assert!(unpack(33, &[0; 8], 0, 1, &mut Vec::new()).is_err());
        assert!(unpack(1, &[0; 8], usize::MAX, 2, &mut Vec::new()).is_err());
        assert!(unpack(32, &[0; 8], usize::MAX / 8, 1, &mut Vec::new()).is_err());
    }

    /// The lanes unpack whole groups of 32 from the first value at a multiple
    /// of 8, and the values around them through a buffer: every split of a
    /// range, its maximum, and values past the end of the bytes as zeros.
    #[test]
    fn lanes_unpack_any_range_and_short_data() {
        let mut rng = StdRng::seed_from_u64(4);
        for bit_width in 0..=32u8 {
            let n = rng.random_range(0..or_miri(700, 80));
            let full = random_bytes(&mut rng, packed_len(n, bit_width).unwrap());
            for _ in 0..or_miri(30, 1) {
                // Cut the bytes anywhere, as a bit-packed run may be
                let data = &full[..rng.random_range(0..=full.len())];
                let value = |i: usize| match (i + 1) * bit_width as usize <= data.len() * 8 {
                    true => reference(data, bit_width, i),
                    false => (0..bit_width as usize)
                        .filter(|b| (i * bit_width as usize + b) / 8 < data.len())
                        .fold(0, |v, b| {
                            let pos = i * bit_width as usize + b;
                            v | (u32::from((data[pos / 8] >> (pos % 8)) & 1) << b)
                        }),
                };
                let offset = rng.random_range(0..=n);
                let len = rng.random_range(0..=n - offset);
                let want: Vec<u32> = (offset..offset + len).map(value).collect();
                let mut out = vec![u32::MAX; len];
                let max = unpack_into::<u32, true>(bit_width, data, offset, &mut out);
                assert_eq!(out, want, "w={bit_width} offset={offset} len={len}");
                assert_eq!(max, want.iter().copied().max().unwrap_or(0));
                assert_eq!(
                    unpack_into::<u32, false>(bit_width, data, offset, &mut out),
                    0
                );
                assert_eq!(out, want);
                if bit_width <= 8 {
                    let mut bytes = vec![u8::MAX; len];
                    let max = unpack_into::<u8, true>(bit_width, data, offset, &mut bytes);
                    assert!(bytes.iter().zip(&want).all(|(&b, &v)| u32::from(b) == v));
                    assert_eq!(max, want.iter().copied().max().unwrap_or(0));
                }
            }
        }
        // Positions past any slice read as zeros
        let mut out = [7u32; 40];
        assert_eq!(
            unpack_into::<u32, true>(5, &[0xff; 3], usize::MAX - 50, &mut out),
            0
        );
        assert_eq!(out, [0; 40]);
        assert_eq!(unpack_into::<u32, true>(33, &[0xff; 9], 0, &mut out), 0);
        let mut out = [7u8; 40];
        assert_eq!(unpack_into::<u8, true>(9, &[0xff; 9], 0, &mut out), 0);
        assert_eq!(out, [0; 40]);
    }

    /// Unpacking with the stream past the values, whose words a kernel may
    /// read, gives the values and the maximum of unpacking without it, at
    /// every width, start and length, and with 0 to 40 bytes after the
    /// values (around the 16 that the AVX2 loads read past them). Bytes of
    /// the stream past the values are set, so a value that took bits from
    /// them would differ.
    #[test]
    fn unpack_in_stream_matches_reference() {
        let mut rng = StdRng::seed_from_u64(5);
        for bit_width in 0..=32u8 {
            for _ in 0..or_miri(24, 1) {
                let n = rng.random_range(0..or_miri(600, 72));
                let offset = rng.random_range(0..64usize);
                let bytes = packed_len(offset + n, bit_width).unwrap();
                let slop = [0, 1, 15, 16, 17, 40][rng.random_range(0..6)];
                let mut stream = random_bytes(&mut rng, bytes);
                stream.extend(std::iter::repeat_n(0xff, slop));
                let slice = BitPackedSlice::from_stream(&stream, bytes);
                let data = slice.data();
                let want: Vec<u32> = (offset..offset + n)
                    .map(|i| reference(data, bit_width, i))
                    .collect();
                let want_max = want.iter().copied().max().unwrap_or(0);
                let ctx = format!("w={bit_width} offset={offset} n={n} slop={slop}");

                let mut out = vec![u32::MAX; n];
                let max = unpack_stream_max(bit_width, slice, offset, &mut out);
                assert_eq!(out, want, "{ctx}");
                assert_eq!(max, want_max, "{ctx}");
                out.fill(u32::MAX);
                unpack_stream(bit_width, slice, offset, &mut out);
                assert_eq!(out, want, "{ctx}");

                let mut appended = vec![7];
                let max = unpack_max_in_stream(bit_width, slice, offset, n, &mut appended).unwrap();
                assert_eq!(appended[1..], want, "{ctx}");
                assert_eq!(max, want_max, "{ctx}");
                // Without slack (`BitPackedSlice::new(data)`), unpacking still matches.
                let mut appended = Vec::new();
                unpack_max_in_stream(
                    bit_width,
                    BitPackedSlice::new(data),
                    offset,
                    n,
                    &mut appended,
                )
                .unwrap();
                assert_eq!(appended, want, "{ctx}");
            }
        }

        let mut out = Vec::new();
        assert!(unpack_max_in_stream(33, BitPackedSlice::new(&[0; 8]), 0, 1, &mut out).is_err());
        assert!(
            unpack_max_in_stream(9, BitPackedSlice::from_stream(&[0; 40], 8), 0, 8, &mut out)
                .is_err()
        );
        assert!(out.is_empty());
    }

    /// The AVX2 kernel against the portable one, whole groups of 8 at a time
    /// from a byte, with exactly the 16 bytes past them it reads.
    #[expect(
        unsafe_code,
        reason = "test invokes AVX2 cursor unpacker directly after detection"
    )]
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_unpack_cursor_matches_portable() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        fn check<const W: usize>(rng: &mut StdRng) {
            let group_counts: &[usize] = or_miri(&[0, 1, 2, 3, 4, 31, 32, 33, 64], &[0, 1, 2, 4]);
            for &groups in group_counts {
                let n = 8 * groups;
                let mut stream = random_bytes(rng, n / 8 * W);
                stream.extend(std::iter::repeat_n(0xff, 16));
                let want: Vec<u32> = (0..n).map(|i| reference(&stream, W as u8, i)).collect();
                let mut out = vec![u32::MAX; n];
                let max = overwrite_slice(&mut out, |cursor| {
                    // SAFETY: [cpu-feature] AVX2 was checked above.
                    unsafe { avx2::unpack_cursor::<true>(W, &stream, cursor, n) }
                });
                assert_eq!(out, want, "W={W} n={n}");
                assert_eq!(max, want.iter().copied().max().unwrap_or(0), "W={W} n={n}");
            }
        }
        let mut rng = StdRng::seed_from_u64(6);
        macro_rules! all {
            ($($w:literal)*) => { $(check::<$w>(&mut rng);)* };
        }
        all!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25);
    }

    #[expect(
        unsafe_code,
        reason = "test invokes AVX2 u64 unpacker directly after detection"
    )]
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_unpack_u64_wide_matches_portable() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        fn ref64(data: &[u8], w: usize, i: usize) -> u64 {
            (0..w).fold(0u64, |v, b| {
                let pos = i * w + b;
                v | (u64::from((data[pos / 8] >> (pos % 8)) & 1) << b)
            })
        }
        fn check<const W: usize>(rng: &mut StdRng) {
            let group_counts: &[usize] = or_miri(&[0, 1, 2, 3, 4, 8, 16], &[0, 1, 2, 4]);
            for &groups in group_counts {
                let n = 8 * groups;
                let payload = groups * W;
                let exact_len = if groups == 0 {
                    0
                } else {
                    (groups - 1) * W + (6 * W) / 8 + 16
                };
                let mut stream = random_bytes(rng, payload);
                if exact_len > payload {
                    stream.extend(std::iter::repeat_n(0xffu8, exact_len - payload));
                }
                assert_eq!(
                    avx2::safe_groups8_u64_unchecked_dyn(W, stream.len(), 0, groups),
                    groups
                );
                let want: Vec<u64> = (0..n).map(|i| ref64(&stream, W, i)).collect();
                let mut out = vec![u64::MAX; n];
                // SAFETY: [cpu-feature] AVX2 was verified above.
                unsafe { avx2::unpack_u64_wide(W, &stream, &mut out) };
                assert_eq!(out, want, "W={W} n={n}");
            }
        }
        let mut rng = StdRng::seed_from_u64(0x64_57);
        macro_rules! all {
            ($($w:literal)*) => { $(check::<$w>(&mut rng);)* };
        }
        all!(1 7 13 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57);
    }

    #[test]
    fn pack_round_trip_lengths() {
        let mut rng = StdRng::seed_from_u64(3);
        for n in lengths(0..=70)
            .into_iter()
            .chain([95, 96, 97, 511, 512, 513])
        {
            let values: Vec<u32> = (0..n).map(|_| rng.random::<u32>() & 0x1FFF).collect();
            let mut packed = vec![0u8; n.div_ceil(8) * 13];
            pack::<13>(&values, &mut packed);
            let mut out = Vec::new();
            unpack(13, &packed, 0, n, &mut out).unwrap();
            assert_eq!(out, values);
        }
    }

    #[test]
    fn unpack_u8_w1_to_4_matches_reference_across_offsets_lengths_and_max() {
        let mut rng = StdRng::seed_from_u64(0x0804_B175);
        let offsets = or_miri((0usize..8).collect::<Vec<_>>(), vec![0, 1, 3, 7]);
        let lens: &[usize] = or_miri(
            &[
                0, 1, 2, 7, 8, 9, 15, 16, 24, 31, 32, 33, 40, 63, 64, 65, 96, 127, 128, 131, 259,
            ],
            &[0, 1, 7, 8, 9, 32, 33, 65],
        );
        for w in 1u8..=4 {
            for &offset in &offsets {
                for &len in lens {
                    let bytes_needed = ((offset + len) * w as usize).div_ceil(8);
                    let data = random_bytes(&mut rng, bytes_needed);
                    let want: Vec<u8> = (0..len)
                        .map(|i| reference(&data, w, offset + i) as u8)
                        .collect();
                    let want_max = u32::from(want.iter().copied().max().unwrap_or(0));

                    let mut out_no_max = vec![0xAAu8; len];
                    let ret_no_max = unpack_into::<u8, false>(w, &data, offset, &mut out_no_max);
                    assert_eq!(ret_no_max, 0);
                    assert_eq!(out_no_max, want, "no-max w={w} off={offset} len={len}");

                    let mut out_max = vec![0xAAu8; len];
                    let ret_max = unpack_into::<u8, true>(w, &data, offset, &mut out_max);
                    assert_eq!(ret_max, want_max, "max w={w} off={offset} len={len}");
                    assert_eq!(out_max, want, "max-out w={w} off={offset} len={len}");
                }
            }
        }
    }

    #[test]
    fn unpack_and_pack_wide_groups_match_reference() {
        let mut rng = StdRng::seed_from_u64(0x1731_CAFE);
        let group_counts: &[usize] = or_miri(&[0, 1, 2, 5], &[0, 1, 2]);
        for w in 17usize..=31 {
            let mask = (1u32 << w) - 1;
            for &groups in group_counts {
                let mut chunks = Vec::with_capacity(groups);
                for g in 0..groups {
                    let mut c = [0u32; 32];
                    for (i, slot) in c.iter_mut().enumerate() {
                        *slot = match (g, i % 4) {
                            (0, 0) => 0,
                            (0, 1) => mask,
                            (0, 2) => 1u32 << (w - 1),
                            _ => rng.random::<u32>() & mask,
                        };
                    }
                    chunks.push(c);
                }
                let mut packed = vec![0xA5u8; groups * 4 * w];
                pack_chunks_wide(w, &chunks, &mut packed);

                let mut want_ref = Vec::with_capacity(groups * 32);
                for i in 0..groups * 32 {
                    want_ref.push(reference(&packed, w as u8, i));
                }
                let flat: Vec<u32> = chunks.iter().flatten().copied().collect();
                assert_eq!(want_ref, flat, "pack_chunks_wide w={w} groups={groups}");

                let mut got = vec![0u32; groups * 32];
                overwrite_slice(&mut got, |cursor| {
                    unpack_groups_u32_wide(w, &packed, cursor, groups);
                });
                assert_eq!(got, flat, "unpack_groups_u32_wide w={w} groups={groups}");
            }
        }
    }
}
