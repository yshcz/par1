//! LSB-first bit packing and unpacking of `u32` values, as used by Parquet's
//! bit-packed runs.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};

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
    #[expect(unsafe_code)]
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
            let ptr = self.backing.as_ptr();
            while sel_word != 0 {
                let i = sel_word.trailing_zeros() as usize;
                sel_word &= sel_word - 1;
                let bit = (base_idx + i) * bw;
                let byte = bit >> 3;
                let shift = (bit & 7) as u32;
                // SAFETY: [local] `i <= max_bit_idx`, so `bit` does not overflow,
                // `byte + 8 <= self.backing.len()`, and `shift + bw <= 39 <= 64`.
                let raw = u64::from_le(unsafe { ptr.add(byte).cast::<u64>().read_unaligned() });
                f(i, ((raw >> shift) & mask_w) as u32)?;
            }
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

/// [`unpack32`] narrowed to `T` and written straight to `out`.
#[inline(always)]
fn unpack32_to<const W: usize, T: Lane>(input: &[u8], out: &mut [MaybeUninit<T>; 32]) {
    unpack32_with::<W>(input, |i, v| {
        out[i].write(T::from_u32(v));
    });
}

/// Packs whole 32-value chunks at runtime bit width `w` (`17..=31`) using a
/// 64-bit accumulator to avoid spilling wide `[u32; W]` arrays.
#[expect(unsafe_code)]
#[inline(never)]
fn pack_chunks_wide(w: usize, chunks: &[[u32; 32]], out: &mut [u8]) {
    debug_assert!((17..=31).contains(&w));
    let stride = 4 * w;
    assert!(out.len() >= chunks.len() * stride);
    let w_u32 = w as u32;
    let mut p = out.as_mut_ptr();
    for c in chunks {
        let mut acc = 0u64;
        let mut bits = 0u32;
        let mut wi = 0usize;
        for &v in c {
            acc |= u64::from(v) << bits;
            bits += w_u32;
            if bits >= 32 {
                // SAFETY: [local] `out` has at least `chunks.len() * stride` bytes and 32 values emit
                // exactly `32 * w` bits, so `wi < w` on every flush.
                unsafe {
                    p.add(wi * 4)
                        .cast::<u32>()
                        .write_unaligned((acc as u32).to_le());
                }
                acc >>= 32;
                bits -= 32;
                wi += 1;
            }
        }
        debug_assert_eq!(bits, 0);
        debug_assert_eq!(wi, w);
        // SAFETY: [local] `out` holds `stride` bytes per chunk.
        p = unsafe { p.add(stride) };
    }
}

/// Unpacks whole 32-value groups at runtime bit width `w` (`17..=31`) without
/// instantiating wide stack-spilling `unroll32!` bodies on x86_64 (where
/// [`avx2`] already handles `1..=25` at runtime).
#[expect(unsafe_code)]
#[cfg(any(target_arch = "x86_64", test))]
#[inline(never)]
fn unpack_groups_u32_wide(w: usize, src: &[u8], dst: &mut [[MaybeUninit<u32>; 32]]) {
    debug_assert!((17..=31).contains(&w));
    let stride = 4 * w;
    assert!(src.len() >= dst.len() * stride);
    let mask = (1u64 << w) - 1;
    let (w2, w3, w4) = (2 * w, 3 * w, 4 * w);
    let mut p = src.as_ptr();
    for d in dst {
        let mut bit = 0usize;
        for chunk in d[..28].as_chunks_mut::<4>().0 {
            let (b0, b1, b2, b3) = (bit, bit + w, bit + w2, bit + w3);
            // SAFETY: [local] for `i <= 27` and `w >= 17`, `27 * w + 64 <= 32 * w`,
            // so `(b >> 3) + 8 <= stride`.
            unsafe {
                let x0 = u64::from_le(p.add(b0 >> 3).cast::<u64>().read_unaligned());
                let x1 = u64::from_le(p.add(b1 >> 3).cast::<u64>().read_unaligned());
                let x2 = u64::from_le(p.add(b2 >> 3).cast::<u64>().read_unaligned());
                let x3 = u64::from_le(p.add(b3 >> 3).cast::<u64>().read_unaligned());
                chunk[0].write(((x0 >> (b0 & 7)) & mask) as u32);
                chunk[1].write(((x1 >> (b1 & 7)) & mask) as u32);
                chunk[2].write(((x2 >> (b2 & 7)) & mask) as u32);
                chunk[3].write(((x3 >> (b3 & 7)) & mask) as u32);
            }
            bit += w4;
        }
        // SAFETY: [local] `28 * w + 64 <= 32 * w` for `w >= 17`, and `stride >= 68 >= 16`.
        unsafe {
            let x28 = u64::from_le(p.add(bit >> 3).cast::<u64>().read_unaligned());
            d[28].write(((x28 >> (bit & 7)) & mask) as u32);
            let tail = u128::from_le(p.add(stride - 16).cast::<u128>().read_unaligned());
            d[29].write((((tail >> (128 - 3 * w)) as u64) & mask) as u32);
            d[30].write((((tail >> (128 - 2 * w)) as u64) & mask) as u32);
            d[31].write((((tail >> (128 - w)) as u64) & mask) as u32);
            p = p.add(stride);
        }
    }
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

/// Unpacks `dst.len()` full 32-value groups at runtime `bit_width` (`0..=32`)
/// from the front of `src`.
///
/// Caller must ensure `src.len() >= dst.len() * 4 * bit_width` when
/// `bit_width` is in `1..=32`.
#[inline(never)]
pub(crate) fn unpack_groups_u32(bit_width: u8, src: &[u8], dst: &mut [[MaybeUninit<u32>; 32]]) {
    if dst.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if (17..=31).contains(&bit_width) {
        unpack_groups_u32_wide(usize::from(bit_width), src, dst);
        return;
    }
    if bit_width == 32 {
        for (d, bytes) in dst.iter_mut().zip(src.as_chunks::<128>().0) {
            for (slot, c) in d.iter_mut().zip(bytes.as_chunks::<4>().0) {
                slot.write(u32::from_le_bytes(*c));
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    with_bit_width!(
        bit_width,
        [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16],
        W => {
            for (d, bytes) in dst.iter_mut().zip(src.as_chunks::<{ 4 * W }>().0) {
                unpack32_to::<W, u32>(bytes, d);
            }
        },
        _ => {
            for d in dst {
                d.fill(MaybeUninit::new(0));
            }
        }
    );
    #[cfg(not(target_arch = "x86_64"))]
    with_bit_width!(
        bit_width,
        [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31],
        W => {
            for (d, bytes) in dst.iter_mut().zip(src.as_chunks::<{ 4 * W }>().0) {
                unpack32_to::<W, u32>(bytes, d);
            }
        },
        _ => {
            for d in dst {
                d.fill(MaybeUninit::new(0));
            }
        }
    );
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

    /// Writes the values `offset..offset + out.len()` of the `bit_width`-bit values
    /// packed in `data` to `out`, and returns their maximum if `MAX` (else 0).
    ///
    /// Every element of `out` is written, whatever the arguments: values past the
    /// end of `data` read as zeros, and all values are zeros if `bit_width`
    /// exceeds [`Self::MAX_WIDTH`].
    fn unpack_uninit<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32;

    /// [`Self::unpack_uninit`] over a [`BitPackedSlice`]: a kernel may read
    /// words of `slice.stream()` past `slice.data()`, using only the bits of
    /// `slice.data()`.
    #[inline]
    fn unpack_stream_uninit<const MAX: bool>(
        bit_width: u8,
        slice: BitPackedSlice<'_>,
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32 {
        Self::unpack_uninit::<MAX>(bit_width, slice.data(), offset, out)
    }
}

/// [`Lane::unpack_uninit`] into initialized elements.
#[expect(unsafe_code)]
#[inline]
pub(crate) fn unpack_into<T: Lane, const MAX: bool>(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [T],
) -> u32 {
    // SAFETY: [local] `MaybeUninit<T>` has the layout of `T`, and `unpack_uninit`
    // writes only initialized values into `out`.
    let dst = unsafe { &mut *(std::ptr::from_mut(out) as *mut [MaybeUninit<T>]) };
    T::unpack_uninit::<MAX>(bit_width, data, offset, dst)
}

impl Lane for u32 {
    const MAX_WIDTH: u8 = 32;

    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v
    }

    #[inline]
    fn unpack_uninit<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32 {
        unpack_u32_uninit(bit_width, data, offset, out, MAX)
    }

    /// On x86_64 with AVX2, the whole groups of 32 values of up to
    /// [`avx2::MAX_WIDTH`] bits unpack 8 at a time, with their maximum in
    /// the same pass, when `slice.stream()` has the 16 bytes past them that
    /// the loads read; the rest as [`Self::unpack_uninit`] does.
    #[inline]
    fn unpack_stream_uninit<const MAX: bool>(
        bit_width: u8,
        slice: BitPackedSlice<'_>,
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            unpack_u32_stream_uninit(bit_width, slice, offset, out, MAX)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unpack_u32_uninit(bit_width, slice.data(), offset, out, MAX)
    }
}

/// Maximum of an initialized `MaybeUninit<u32>` slice.
///
/// # Safety
///
/// Every element in `slice` must have been initialized.
#[expect(unsafe_code)]
#[inline]
unsafe fn max_init_u32(slice: &[MaybeUninit<u32>]) -> u32 {
    // SAFETY: [caller] caller guarantees every slot in `slice` is initialized, and
    // `MaybeUninit<u32>` has the layout of `u32`.
    let init = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u32>(), slice.len()) };
    init.iter().fold(0, |m, &v| m.max(v))
}

#[expect(unsafe_code)]
#[inline(never)]
fn unpack_u32_uninit(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [MaybeUninit<u32>],
    compute_max: bool,
) -> u32 {
    if out.is_empty() {
        return 0;
    }
    if bit_width == 0 || bit_width > 32 {
        out.fill(MaybeUninit::new(0));
        return 0;
    }
    let w = usize::from(bit_width);
    let stride = 4 * w;
    // Fast path for byte-aligned exact multiples of 32 (the common block size
    // in RLE_DICTIONARY and DELTA_BINARY_PACKED): skips `Whole32` splitting.
    if offset.is_multiple_of(8) && out.len().is_multiple_of(32) {
        let first = (offset / 8).saturating_mul(w);
        let groups = out.len() / 32;
        if let Some(need) = groups.checked_mul(stride)
            && let Some(src) = data.get(first..)
            && src.len() >= need
        {
            unpack_groups_u32(bit_width, &src[..need], out.as_chunks_mut::<32>().0);
            return if compute_max {
                // SAFETY: [local] `unpack_groups_u32` wrote every slot of `out`.
                unsafe { max_init_u32(out) }
            } else {
                0
            };
        }
    }
    let split = Whole32::new_dyn(w, data, offset, out.len());
    let (head_out, rest) = out.split_at_mut(split.head);
    let (blocks, tail) = rest.split_at_mut(32 * split.groups);
    if !head_out.is_empty() {
        unpack_chunks_dyn(w, data, offset, head_out);
    }
    if !blocks.is_empty() {
        unpack_groups_u32(
            bit_width,
            &split.src[..split.groups * stride],
            blocks.as_chunks_mut::<32>().0,
        );
    }
    if !tail.is_empty() {
        unpack_chunks_dyn(w, data, split.tail_offset, tail);
    }
    if compute_max {
        // SAFETY: [local] `head_out`, `blocks`, and `tail` partition `out` and every
        // slot was written above.
        unsafe { max_init_u32(out) }
    } else {
        0
    }
}

#[expect(unsafe_code)]
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn unpack_u32_stream_uninit(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    out: &mut [MaybeUninit<u32>],
    compute_max: bool,
) -> u32 {
    let w = usize::from(bit_width);
    let data = slice.data();
    if !(1..=avx2::MAX_WIDTH).contains(&w) || out.is_empty() {
        return unpack_u32_uninit(bit_width, data, offset, out, compute_max);
    }
    let stream = slice.stream();
    // Fast path for byte-aligned multiples of 8 (covers short 8/16/24-value
    // RLE_DICTIONARY runs as well as 256-value blocks): skips `Whole32`
    // splitting and avoids head/tail chunk fallback.
    if offset.is_multiple_of(8) && out.len().is_multiple_of(8) {
        let first = (offset / 8).saturating_mul(w);
        let groups8 = out.len() / 8;
        let bytes = groups8.saturating_mul(w);
        if first <= data.len()
            && data.len() - first >= bytes
            && avx2::safe_groups8_dyn(w, stream, first, groups8) == groups8
        {
            // SAFETY: [cpu-feature] `safe_groups8_dyn` confirmed AVX2 support.
            return unsafe {
                if compute_max {
                    avx2::unpack_uninit::<true>(w, &stream[first..], out)
                } else {
                    avx2::unpack_uninit::<false>(w, &stream[first..], out)
                }
            };
        }
    }
    let split = Whole32::new_dyn(w, data, offset, out.len());
    if split.groups > 0 {
        let first = (offset + split.head) / 8 * w;
        let safe32 = avx2::safe_groups32_dyn(w, stream, first, split.groups);
        if safe32 > 0 {
            let (head_out, rest) = out.split_at_mut(split.head);
            let (blocks, tail) = rest.split_at_mut(32 * split.groups);
            let mut max = 0u32;
            if !head_out.is_empty() {
                unpack_chunks_dyn(w, data, offset, head_out);
                if compute_max {
                    // SAFETY: [local] `unpack_chunks_dyn` wrote every slot of `head_out`.
                    max = max.max(unsafe { max_init_u32(head_out) });
                }
            }
            let (avx_blocks, rem_blocks) = blocks.split_at_mut(32 * safe32);
            // SAFETY: [cpu-feature] `safe_groups32_dyn` confirmed AVX2 support.
            let avx_max = unsafe {
                if compute_max {
                    avx2::unpack_uninit::<true>(w, &stream[first..], avx_blocks)
                } else {
                    avx2::unpack_uninit::<false>(w, &stream[first..], avx_blocks)
                }
            };
            max = max.max(avx_max);
            if !rem_blocks.is_empty() {
                unpack_groups_u32(
                    bit_width,
                    &split.src[safe32 * 4 * w..],
                    rem_blocks.as_chunks_mut::<32>().0,
                );
                if compute_max {
                    // SAFETY: [local] `unpack_groups_u32` wrote every slot of `rem_blocks`.
                    max = max.max(unsafe { max_init_u32(rem_blocks) });
                }
            }
            if !tail.is_empty() {
                unpack_chunks_dyn(w, data, split.tail_offset, tail);
                if compute_max {
                    // SAFETY: [local] `unpack_chunks_dyn` wrote every slot of `tail`.
                    max = max.max(unsafe { max_init_u32(tail) });
                }
            }
            return max;
        }
    }
    unpack_u32_uninit(bit_width, data, offset, out, compute_max)
}

impl Lane for u8 {
    const MAX_WIDTH: u8 = 8;

    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u8
    }

    #[inline]
    fn unpack_uninit<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32 {
        if MAX {
            unpack_u8_uninit_max(bit_width, data, offset, out)
        } else {
            unpack_u8_uninit_nomax(bit_width, data, offset, out)
        }
    }
}

#[inline(never)]
fn unpack_u8_uninit_max(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [MaybeUninit<u8>],
) -> u32 {
    if (1..=4).contains(&bit_width) {
        return unpack_bytes_narrow::<true>(bit_width, data, offset, out);
    }
    unpack_u8_wide(bit_width, data, offset, out, true)
}

#[inline(never)]
fn unpack_u8_uninit_nomax(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [MaybeUninit<u8>],
) -> u32 {
    if (1..=4).contains(&bit_width) {
        return unpack_bytes_narrow::<false>(bit_width, data, offset, out);
    }
    unpack_u8_wide(bit_width, data, offset, out, false)
}

#[expect(unsafe_code)]
#[inline(never)]
fn unpack_u8_wide(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [MaybeUninit<u8>],
    compute_max: bool,
) -> u32 {
    if out.is_empty() {
        return 0;
    }
    if !(5..=8).contains(&bit_width) {
        out.fill(MaybeUninit::new(0));
        return 0;
    }
    let w = usize::from(bit_width);
    let split = Whole32::new_dyn(w, data, offset, out.len());
    let (head_out, rest) = out.split_at_mut(split.head);
    let (blocks, tail) = rest.split_at_mut(32 * split.groups);
    if !head_out.is_empty() {
        unpack_chunks_dyn(w, data, offset, head_out);
    }
    if !blocks.is_empty() {
        with_bit_width!(
            bit_width,
            [5 6 7 8],
            W => {
                for (dst, bytes) in blocks.as_chunks_mut::<32>().0.iter_mut().zip(split.src.as_chunks::<{ 4 * W }>().0) {
                    unpack32_to::<W, u8>(bytes, dst);
                }
            },
            _ => unreachable!()
        );
    }
    if !tail.is_empty() {
        unpack_chunks_dyn(w, data, split.tail_offset, tail);
    }
    if compute_max {
        // SAFETY: [local] `head_out`, `blocks`, and `tail` partition `out` and wrote initialized bytes.
        let init = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), out.len()) };
        u32::from(init.iter().fold(0, |m, &v| m.max(v)))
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
///
/// # Safety
/// Caller must verify AVX2 and fast BMI2 support (`is_x86_feature_detected!("avx2")
/// && crate::cpu::has_fast_bmi2()`), and `src.len() >= dst.len() * W`.
#[expect(unsafe_code)]
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn unpack_bytes_avx2_bmi2<const W: usize, const MAX: bool>(
    src: &[u8],
    dst: &mut [[MaybeUninit<u8>; 8]],
) -> u8 {
    use std::arch::x86_64::{
        _mm_extract_epi16, _mm_max_epu8, _mm_srli_si128, _mm256_extracti128_si256, _mm256_max_epu8,
        _mm256_set_epi64x, _mm256_setzero_si256, _mm256_storeu_si256, _pdep_u64,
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

    let (src_chunks, _) = src.as_chunks::<W>();
    let dst_len = dst.len();
    let quads = dst_len / 4;
    let mut vmax = _mm256_setzero_si256();
    let dst_ptr = dst.as_mut_ptr();
    for q in 0..quads {
        let base = q * 4;
        let w0 = _pdep_u64(load_w_bytes::<W>(&src_chunks[base]), pdep_mask);
        let w1 = _pdep_u64(load_w_bytes::<W>(&src_chunks[base + 1]), pdep_mask);
        let w2 = _pdep_u64(load_w_bytes::<W>(&src_chunks[base + 2]), pdep_mask);
        let w3 = _pdep_u64(load_w_bytes::<W>(&src_chunks[base + 3]), pdep_mask);
        let v = _mm256_set_epi64x(w3 as i64, w2 as i64, w1 as i64, w0 as i64);
        if MAX {
            vmax = _mm256_max_epu8(vmax, v);
        }
        // SAFETY: [local] `base + 4 <= dst.len()`, so `dst_ptr.add(base)` points to 32
        // valid bytes inside `dst` for an unaligned AVX2 store.
        unsafe { _mm256_storeu_si256(dst_ptr.add(base).cast(), v) };
    }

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

    for (d, chunk) in dst[quads * 4..]
        .iter_mut()
        .zip(&src_chunks[quads * 4..dst_len])
    {
        let bytes = _pdep_u64(load_w_bytes::<W>(chunk), pdep_mask).to_le_bytes();
        if MAX {
            for b in bytes {
                top = top.max(b);
            }
        }
        *d = bytes.map(MaybeUninit::new);
    }
    top
}

/// Unpacks `u8` values of `bit_width` (`1..=4`), sharing head/tail handling
/// across widths and specializing only the aligned 8-value full-group loop.
#[expect(unsafe_code)]
fn unpack_bytes_narrow<const MAX: bool>(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [MaybeUninit<u8>],
) -> u32 {
    let w = usize::from(bit_width);
    let mut top = 0u8;
    let skip = offset % 8;
    let head = ((8 - skip) % 8).min(out.len());
    let (head_out, rest) = out.split_at_mut(head);
    if !head_out.is_empty() {
        unpack_chunks_dyn(w, data, offset, head_out);
        if MAX {
            // SAFETY: [local] `unpack_chunks_dyn` initialized every byte in `head_out`.
            let init = unsafe { std::slice::from_raw_parts(head_out.as_ptr().cast::<u8>(), head) };
            top = init.iter().fold(top, |m, &v| m.max(v));
        }
    }
    let body_offset = offset.saturating_add(head);
    let g = body_offset / 8;
    let body = rest.as_chunks_mut::<8>().0;
    let full_groups = (data.len() / w).saturating_sub(g).min(body.len());
    if full_groups > 0 {
        let src = &data[g * w..(g + full_groups) * w];
        let body_full = &mut body[..full_groups];
        let body_top = with_bit_width!(
            bit_width,
            [1 2 3 4],
            W => unpack_bytes_full_w::<W, MAX>(src, body_full),
            _ => unreachable!()
        );
        if MAX {
            top = top.max(body_top);
        }
    }
    let rem_start = full_groups * 8;
    if rem_start < rest.len() {
        let rem = &mut rest[rem_start..];
        unpack_chunks_dyn(w, data, body_offset.saturating_add(rem_start), rem);
        if MAX {
            // SAFETY: [local] `unpack_chunks_dyn` initialized every byte in `rem`.
            let init = unsafe { std::slice::from_raw_parts(rem.as_ptr().cast::<u8>(), rem.len()) };
            top = init.iter().fold(top, |m, &v| m.max(v));
        }
    }
    if MAX { top.into() } else { 0 }
}

#[cfg_attr(all(target_arch = "x86_64", not(miri)), expect(unsafe_code))]
#[inline(always)]
fn unpack_bytes_full_w<const W: usize, const MAX: bool>(
    src: &[u8],
    body_full: &mut [[MaybeUninit<u8>; 8]],
) -> u8 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if body_full.len() >= 4 && std::is_x86_feature_detected!("avx2") && crate::cpu::has_fast_bmi2()
    {
        // SAFETY: [cpu-feature] AVX2 and fast BMI2 checked above; `src.len() == body_full.len() * W`.
        return unsafe { unpack_bytes_avx2_bmi2::<W, MAX>(src, body_full) };
    }
    let mut max8 = [0u8; 8];
    for (dst, chunk) in body_full.iter_mut().zip(src.as_chunks::<W>().0) {
        let bytes = spread8::<W>(load_w_bytes::<W>(chunk)).to_le_bytes();
        if MAX {
            for (m, &b) in max8.iter_mut().zip(&bytes) {
                *m = (*m).max(b);
            }
        }
        *dst = bytes.map(MaybeUninit::new);
    }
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

/// Unpacks `out.len()` exact values at runtime bit width `w` (`1..=32`) for
/// unaligned heads (`< 8`) and trailing tails (`< 32` or past `data.len()`).
/// Bits past `data.len()` or overflowing `usize` read as zeros.
#[inline(never)]
fn unpack_chunks_dyn<T: Lane>(w: usize, data: &[u8], offset: usize, out: &mut [MaybeUninit<T>]) {
    debug_assert!((1..=32).contains(&w));
    let mask = low_bits(w as u32) as u32;
    let mut pos = offset;
    let mut rest = out;
    if w <= 8 && pos.is_multiple_of(8) && rest.len() >= 8 {
        let groups = rest.len() / 8;
        if let Some(first_byte) = (pos / 8).checked_mul(w)
            && first_byte.checked_add(groups.saturating_mul(w)).is_some()
        {
            let (body, tail) = rest.split_at_mut(groups * 8);
            for (g, dst) in body.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut x = read_u64_le(data, first_byte + g * w);
                for d in dst {
                    d.write(T::from_u32((x as u32) & mask));
                    x >>= w;
                }
            }
            pos += groups * 8;
            rest = tail;
        }
    }
    if rest.is_empty() {
        return;
    }
    if pos
        .checked_add(rest.len())
        .and_then(|end| end.checked_mul(w))
        .is_some()
    {
        let mut bit = pos * w;
        for d in rest {
            let v = ((read_u64_le(data, bit >> 3) >> (bit & 7)) as u32) & mask;
            d.write(T::from_u32(v));
            bit += w;
        }
    } else {
        for (i, d) in rest.iter_mut().enumerate() {
            let v = match pos.checked_add(i).and_then(|idx| idx.checked_mul(w)) {
                Some(bit) => ((read_u64_le(data, bit >> 3) >> (bit & 7)) as u32) & mask,
                None => 0,
            };
            d.write(T::from_u32(v));
        }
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
#[expect(unsafe_code)]
#[inline]
pub(crate) fn unpack_stream(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    out: &mut [u32],
) {
    // SAFETY: [local] `MaybeUninit<u32>` has the layout of `u32`, and `unpack_stream_uninit`
    // writes an initialized `u32` into every slot.
    let dst = unsafe { &mut *(std::ptr::from_mut(out) as *mut [MaybeUninit<u32>]) };
    u32::unpack_stream_uninit::<false>(bit_width, slice, offset, dst);
}

/// Unpacks `out.len()` values of `bit_width` bits from `slice` starting at
/// value index `offset` into `out` and returns their maximum, using AVX2 over
/// `slice.stream()` when available and 16 bytes of slack follow.
#[expect(unsafe_code)]
#[inline]
pub(crate) fn unpack_stream_max(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    out: &mut [u32],
) -> u32 {
    // SAFETY: [local] `MaybeUninit<u32>` has the layout of `u32`, and `unpack_stream_uninit`
    // writes an initialized `u32` into every slot.
    let dst = unsafe { &mut *(std::ptr::from_mut(out) as *mut [MaybeUninit<u32>]) };
    u32::unpack_stream_uninit::<true>(bit_width, slice, offset, dst)
}

/// [`unpack_max_in_stream`], which returns the maximum only if `MAX` (else 0).
#[expect(unsafe_code)]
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

    if out.capacity() - out.len() < n {
        out.try_reserve(n).map_err(|e| {
            ParquetError::general_fmt(format_args!("cannot allocate {n} values: {e}"))
        })?;
    }
    let len = out.len();
    let dst = &mut out.spare_capacity_mut()[..n];
    let max = u32::unpack_stream_uninit::<MAX>(bit_width, slice, offset, dst);
    // SAFETY: [local] `unpack_stream_uninit` writes every element of the `n` after
    // the first `len`, which the reserve made room for.
    unsafe { out.set_len(len + n) };
    Ok(max)
}

/// AVX2 unpacking of values of up to 25 bits, 8 at a time: the 4 bytes
/// that hold each of 4 values gathered into its 32-bit lane of a 128-bit
/// half by a byte shuffle, shifted right by its bit offset in them and
/// masked.
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm_loadu_si128, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cvtepu32_epi64,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_epu32, _mm256_set_m128i,
        _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_shuffle_epi8,
        _mm256_srlv_epi32, _mm256_srlv_epi64, _mm256_storeu_si256,
    };
    use std::mem::MaybeUninit;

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

    /// Calls `put(k, values)` with the `k`-th 8 of the `8 * groups` values of
    /// `width` (`1..=MAX_WIDTH`) bits packed from `src` on, in 32-bit lanes.
    ///
    /// # Panics
    ///
    /// Panics if `width` is outside `1..=MAX_WIDTH`, or when `groups > 0` and
    /// `src.len() < (groups - 1) * width + (4 * width / 8) + 16`.
    #[expect(unsafe_code)]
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
        assert!((1..=MAX_WIDTH).contains(&width));
        let c = &CONSTS_U32[width];
        let half_off = (4 * width) / 8;
        let needed = (groups - 1)
            .checked_mul(width)
            .and_then(|n| n.checked_add(half_off + 16))
            .expect("bit-packed slice length overflow");
        assert!(src.len() >= needed);
        let ptr = src.as_ptr();
        // SAFETY: [local] `c.shuffle` and `c.shifts` are 32-byte arrays.
        let (shuffle, shifts) = unsafe {
            (
                _mm256_loadu_si256(c.shuffle.as_ptr().cast()),
                _mm256_loadu_si256(c.shifts.as_ptr().cast()),
            )
        };
        let mask = _mm256_set1_epi32(super::low_bits(width as u32) as i32);
        for k in 0..groups {
            // SAFETY: [local] `k < groups`, so `k * width + half_off + 16 <= needed <= src.len()`.
            let (lo, hi) = unsafe {
                let p = ptr.add(k * width);
                (
                    _mm_loadu_si128(p.cast()),
                    _mm_loadu_si128(p.add(half_off).cast()),
                )
            };
            let v = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuffle);
            put(k, _mm256_and_si256(_mm256_srlv_epi32(v, shifts), mask));
        }
    }

    /// Writes the `out.len()` (a multiple of 8) values of `width` bits packed
    /// from `src` on to `out`.
    #[expect(unsafe_code)]
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_u32(width: usize, src: &[u8], out: &mut [u32]) {
        assert!(out.len().is_multiple_of(8));
        let (chunks, _) = out.as_chunks_mut::<8>();
        for_each8(width, src, chunks.len(), |k, v| {
            // SAFETY: [local] `chunks[k]` is an 8-element `u32` array (32 writable bytes).
            unsafe { _mm256_storeu_si256(chunks[k].as_mut_ptr().cast(), v) };
        });
    }

    /// Writes the `out.len()` (a multiple of 8) values of `width` bits packed
    /// from `src` on to `out`, every element of it, and returns their
    /// maximum if `MAX` (else 0).
    #[expect(unsafe_code)]
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_uninit<const MAX: bool>(
        width: usize,
        src: &[u8],
        out: &mut [MaybeUninit<u32>],
    ) -> u32 {
        assert!(out.len().is_multiple_of(8));
        let (chunks, _) = out.as_chunks_mut::<8>();
        let mut max = _mm256_setzero_si256();
        for_each8(width, src, chunks.len(), |k, v| {
            if MAX {
                max = _mm256_max_epu32(max, v);
            }
            // SAFETY: [local] `chunks[k]` is 8 contiguous `MaybeUninit<u32>` slots (32 writable bytes).
            unsafe { _mm256_storeu_si256(chunks[k].as_mut_ptr().cast(), v) };
        });
        if !MAX {
            return 0;
        }
        let mut lanes = [0u32; 8];
        // SAFETY: [local] `lanes` is a 32-byte array.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), max) };
        lanes.iter().fold(0, |m, &l| m.max(l))
    }

    /// [`unpack_u32`] to 64-bit lanes (`width <= MAX_WIDTH`).
    #[expect(unsafe_code)]
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_u64(width: usize, src: &[u8], out: &mut [u64]) {
        assert!(out.len().is_multiple_of(8));
        let (chunks, _) = out.as_chunks_mut::<8>();
        for_each8(width, src, chunks.len(), |k, v| {
            let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v));
            let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v));
            let dst = chunks[k].as_mut_ptr();
            // SAFETY: [local] `chunks[k]` is an 8-element `u64` array (64 writable bytes).
            unsafe {
                _mm256_storeu_si256(dst.cast(), lo);
                _mm256_storeu_si256(dst.add(4).cast(), hi);
            }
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

    /// Calls `put(k, lo4, hi4)` with the `k`-th 8 of the `8 * groups` values of
    /// `width` (`1..=57`) bits packed from `src` on, in two 4×`u64` AVX2 registers.
    ///
    /// # Panics
    ///
    /// Panics if `width` is outside `1..=MAX_WIDTH_U64`, or when `groups > 0`
    /// and `src.len() < (groups - 1) * width + (6 * width / 8) + 16`.
    #[expect(unsafe_code)]
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn for_each8_u64(
        width: usize,
        src: &[u8],
        groups: usize,
        mut put: impl FnMut(usize, __m256i, __m256i),
    ) {
        if groups == 0 {
            return;
        }
        assert!((1..=MAX_WIDTH_U64).contains(&width));
        let c = &CONSTS_U64[width];
        let off1 = (2 * width) / 8;
        let off2 = (4 * width) / 8;
        let off3 = (6 * width) / 8;
        let needed = (groups - 1)
            .checked_mul(width)
            .and_then(|n| n.checked_add(off3 + 16))
            .expect("bit-packed slice length overflow");
        assert!(src.len() >= needed);
        let ptr = src.as_ptr();
        // SAFETY: [local] `c` holds 32-byte shuffle and shift tables.
        let (shuf_lo, shift_lo, shuf_hi, shift_hi) = unsafe {
            (
                _mm256_loadu_si256(c.shuffle_lo.as_ptr().cast()),
                _mm256_loadu_si256(c.shifts_lo.as_ptr().cast()),
                _mm256_loadu_si256(c.shuffle_hi.as_ptr().cast()),
                _mm256_loadu_si256(c.shifts_hi.as_ptr().cast()),
            )
        };
        let mask = _mm256_set1_epi64x(super::low_bits(width as u32) as i64);
        for k in 0..groups {
            // SAFETY: [local] `k < groups`, so `k * width + off3 + 16 <= needed <= src.len()`.
            let (q0, q1, q2, q3) = unsafe {
                let p = ptr.add(k * width);
                (
                    _mm_loadu_si128(p.cast()),
                    _mm_loadu_si128(p.add(off1).cast()),
                    _mm_loadu_si128(p.add(off2).cast()),
                    _mm_loadu_si128(p.add(off3).cast()),
                )
            };
            let raw_lo = _mm256_shuffle_epi8(_mm256_set_m128i(q1, q0), shuf_lo);
            let raw_hi = _mm256_shuffle_epi8(_mm256_set_m128i(q3, q2), shuf_hi);
            let lo4 = _mm256_and_si256(_mm256_srlv_epi64(raw_lo, shift_lo), mask);
            let hi4 = _mm256_and_si256(_mm256_srlv_epi64(raw_hi, shift_hi), mask);
            put(k, lo4, hi4);
        }
    }

    /// Writes the `out.len()` (a multiple of 8) values of `width` (`1..=57`) bits
    /// packed from `src` on to `out`.
    #[expect(unsafe_code)]
    #[target_feature(enable = "avx2")]
    pub(crate) fn unpack_u64_wide(width: usize, src: &[u8], out: &mut [u64]) {
        assert!(out.len().is_multiple_of(8));
        let (chunks, _) = out.as_chunks_mut::<8>();
        for_each8_u64(width, src, chunks.len(), |k, lo4, hi4| {
            let dst = chunks[k].as_mut_ptr();
            // SAFETY: [local] `chunks[k]` is an 8-element `u64` array (64 writable bytes).
            unsafe {
                _mm256_storeu_si256(dst.cast(), lo4);
                _mm256_storeu_si256(dst.add(4).cast(), hi4);
            }
        });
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
            let n = rng.random_range(0..or_miri(300, 100));
            let data = random_bytes(&mut rng, packed_len(n, bit_width).unwrap());

            for _ in 0..or_miri(20, 4) {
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
            let n = rng.random_range(0..or_miri(700, 200));
            let full = random_bytes(&mut rng, packed_len(n, bit_width).unwrap());
            for _ in 0..or_miri(30, 3) {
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
    #[expect(unsafe_code)]
    #[test]
    fn unpack_in_stream_matches_reference() {
        let mut rng = StdRng::seed_from_u64(5);
        for bit_width in 0..=32u8 {
            for _ in 0..or_miri(24, 2) {
                let n = rng.random_range(0..or_miri(600, 120));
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

                let mut out = vec![MaybeUninit::<u32>::new(u32::MAX); n];
                let max = u32::unpack_stream_uninit::<true>(bit_width, slice, offset, &mut out);
                // SAFETY: [local] `unpack_stream_uninit` wrote every element of `out`.
                let got: Vec<u32> = out.iter().map(|m| unsafe { m.assume_init() }).collect();
                assert_eq!(got, want, "{ctx}");
                assert_eq!(max, want_max, "{ctx}");
                out.fill(MaybeUninit::new(u32::MAX));
                let max = u32::unpack_stream_uninit::<false>(bit_width, slice, offset, &mut out);
                // SAFETY: [local] `unpack_stream_uninit` wrote every element of `out`.
                let got: Vec<u32> = out.iter().map(|m| unsafe { m.assume_init() }).collect();
                assert_eq!((got.as_slice(), max), (want.as_slice(), 0), "{ctx}");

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
    #[expect(unsafe_code)]
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_unpack_uninit_matches_portable() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        fn check<const W: usize>(rng: &mut StdRng) {
            for groups in [0, 1, 2, 3, 4, 31, 32, 33, 64] {
                let n = 8 * groups;
                let mut stream = random_bytes(rng, n / 8 * W);
                stream.extend(std::iter::repeat_n(0xff, 16));
                let want: Vec<u32> = (0..n).map(|i| reference(&stream, W as u8, i)).collect();
                let mut out = vec![MaybeUninit::<u32>::new(u32::MAX); n];
                // SAFETY: [cpu-feature] AVX2 was checked above.
                let max = unsafe { avx2::unpack_uninit::<true>(W, &stream, &mut out) };
                // SAFETY: [local] `unpack_uninit` wrote every element of `out`.
                let got: Vec<u32> = out.iter().map(|m| unsafe { m.assume_init() }).collect();
                assert_eq!(got, want, "W={W} n={n}");
                assert_eq!(max, want.iter().copied().max().unwrap_or(0), "W={W} n={n}");
            }
        }
        let mut rng = StdRng::seed_from_u64(6);
        macro_rules! all {
            ($($w:literal)*) => { $(check::<$w>(&mut rng);)* };
        }
        all!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25);
    }

    #[expect(unsafe_code)]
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
            for groups in [0, 1, 2, 3, 4, 8, 16] {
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
        for w in 1u8..=4 {
            for offset in 0usize..8 {
                for len in [
                    0usize, 1, 2, 7, 8, 9, 15, 16, 24, 31, 32, 33, 40, 63, 64, 65, 96, 127, 128,
                    131, 259,
                ] {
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

    #[expect(unsafe_code)]
    #[test]
    fn unpack_and_pack_wide_groups_match_reference() {
        let mut rng = StdRng::seed_from_u64(0x1731_CAFE);
        for w in 17usize..=31 {
            let mask = (1u32 << w) - 1;
            for groups in [0usize, 1, 2, 5] {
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

                let mut dst = vec![[const { MaybeUninit::<u32>::uninit() }; 32]; groups];
                unpack_groups_u32_wide(w, &packed, &mut dst);
                // SAFETY: `unpack_groups_u32_wide` initialized every slot.
                let got: Vec<u32> = dst
                    .iter()
                    .flatten()
                    .map(|m| unsafe { m.assume_init() })
                    .collect();
                assert_eq!(got, flat, "unpack_groups_u32_wide w={w} groups={groups}");
            }
        }
    }
}
