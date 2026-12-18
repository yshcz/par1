//! Null spreading: from the dense values of a page, which stores only the
//! non-null ones, to the slotted layout of an Arrow array, under the
//! [decoding contract](crate#decoding-contract).
//!
//! Every kernel works a 64-slot word of the validity bitmap at a time: a word
//! of only valid slots is a straight copy, a word of only null slots a fill,
//! and a mixed word a branch-free loop over its slots. Null slots of
//! fixed-width values and views get `T::default()` (zero, or the empty view);
//! null slots of offsets repeat the offset before them.
//!
//! Two shapes are offered:
//!
//! - in place, from the back: [`spread_in_place`] and
//!   [`spread_offsets_in_place`] take values decoded densely at the end of
//!   the output and move them to their slots. Spreading offsets moves no
//!   value bytes, so byte arrays decode densely and then spread their
//!   offsets.
//! - to the slot directly: [`spread`] scatters from a dense slice, and
//!   [`crate::plain::decode::decode_map_spaced`],
//!   [`crate::dict::gather::gather_spaced`] and the fused
//!   [`crate::dict::gather::decode_dict_spaced`] write each value read from
//!   the page or the dictionary straight to its slot, with no dense copy.
//!
//! The outputs grow by the length of the validity, which the caller bounds by
//! its batch size.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::{BitSlice, Offset, Pod};

use crate::buffers::{is_erased_width, reserve};
use crate::compact::SPARSE_WORD;

/// Ensures `mask` carries a verified valid-row count before unchecked dense
/// reads by trusting counts already verified in [`par1_ir::BitCount`] and
/// popcounting unknown windows once.
#[inline]
pub(crate) fn exact_mask<'a>(mask: &BitSlice<'a>) -> BitSlice<'a> {
    // `par1_ir::BitCount` can only enter the verified state inside `par1-ir`
    // (via popcount or word-counting builders) or through an explicit `unsafe`
    // assertion matching this exact window, so `verify()` returns an exact
    // valid-row count without rescanning already-verified masks.
    mask.verify()
}

/// Checks the verified set-bit count against the number of dense values.
pub(crate) fn checked_dense<'a>(validity: &BitSlice<'a>, dense: usize) -> Result<BitSlice<'a>> {
    let validity = exact_mask(validity);
    let actual = validity.valid_count();
    if dense != actual {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{dense} dense values for {actual} valid slots"
        )));
    }
    Ok(validity)
}

#[inline]
fn chunks<'a>(validity: &BitSlice<'a>) -> BitChunks<'a> {
    validity.bit_chunks()
}

/// Writes `validity.len()` values to `dst`: `read(k)` for the `k`-th valid
/// slot, and `T::default()` for a null slot.
#[inline(always)]
pub(crate) fn scatter<T: Copy + Default>(
    validity: &BitSlice<'_>,
    dst: &mut [MaybeUninit<T>],
    read: impl Fn(usize) -> T,
) {
    scatter_with_default(validity, dst, T::default(), read);
}

/// Like [`scatter`], writing `default` into null slots without requiring
/// `T: Default`.
#[inline(always)]
pub(crate) fn scatter_with_default<T: Copy>(
    validity: &BitSlice<'_>,
    dst: &mut [MaybeUninit<T>],
    default: T,
    read: impl Fn(usize) -> T,
) {
    let validity = &exact_mask(validity);
    assert_eq!(dst.len(), validity.len());
    let chunks = chunks(validity);
    let valid = validity.valid_count();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<64>();
    let mut k = 0;
    for (word, out) in chunks.iter().zip(dst_chunks) {
        k = scatter_word_default(word, out, k, valid, default, &read);
    }
    if !dst_rem.is_empty() {
        let mut word = chunks.remainder_bits();
        for d in dst_rem {
            let bit = (word & 1) != 0;
            word >>= 1;
            d.write(if bit {
                let v = read(k);
                k += 1;
                v
            } else {
                default
            });
        }
    }
    debug_assert_eq!(k, valid);
}

/// Writes the `dst.len()` slots of `word` to `dst`, reading valid ones from `k`
/// on, and returns `k` plus the set bits of `word`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn scatter_word<T: Copy + Default>(
    word: u64,
    dst: &mut [MaybeUninit<T>],
    k: usize,
    valid: usize,
    read: &impl Fn(usize) -> T,
) -> usize {
    scatter_word_default(word, dst, k, valid, T::default(), read)
}

/// Writes the `dst.len()` slots of `word` to `dst`, using `default` for null slots.
#[inline(always)]
fn scatter_word_default<T: Copy>(
    word: u64,
    dst: &mut [MaybeUninit<T>],
    k: usize,
    valid: usize,
    default: T,
    read: &impl Fn(usize) -> T,
) -> usize {
    let width = dst.len();
    let ones = word.count_ones() as usize;
    if ones == width {
        for (j, d) in dst.iter_mut().enumerate() {
            d.write(read(k + j));
        }
    } else if ones == 0 {
        dst.fill(MaybeUninit::new(default));
    } else if ones <= SPARSE_WORD as usize {
        dst.fill(MaybeUninit::new(default));
        let (mut m, mut i) = (word, k);
        while m != 0 {
            dst[m.trailing_zeros() as usize].write(read(i));
            i += 1;
            m &= m - 1;
        }
    } else if k + ones < valid {
        // A valid value follows the word, so a null slot reads one (at
        // most `k + ones`) and drops it; 8 slots at a time, unrolled
        let mut i = k;
        let (octets, rem) = dst.as_chunks_mut::<8>();
        for (c, octet) in octets.iter_mut().enumerate() {
            let byte = word >> (8 * c);
            for (j, d) in octet.iter_mut().enumerate() {
                let bit = (byte >> j) & 1 != 0;
                let v = read(i);
                d.write(if bit { v } else { default });
                i += usize::from(bit);
            }
        }
        let base = octets.len() * 8;
        for (j, d) in rem.iter_mut().enumerate() {
            let bit = (word >> (base + j)) & 1 != 0;
            let v = read(i);
            d.write(if bit { v } else { default });
            i += usize::from(bit);
        }
    } else {
        // `valid >= 1`, as the word has a set bit; a null slot reads a
        // valid value and drops it
        let (last, mut i) = (valid - 1, k);
        for (j, d) in dst.iter_mut().enumerate() {
            let bit = (word >> j) & 1 != 0;
            let v = read(i.min(last));
            d.write(if bit { v } else { default });
            i += usize::from(bit);
        }
    }
    k + ones
}

/// Reserves `validity.len()` slots in `out` and appends values scattered via
/// `read`, placing `T::default()` at null positions.
#[inline]
pub(crate) fn extend_scattered<T: Copy + Default>(
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
    read: impl Fn(usize) -> T,
) -> Result<()> {
    let validity = &exact_mask(validity);
    let len = validity.len();
    reserve(out, len)?;
    let base = out.len();
    scatter(validity, &mut out.spare_capacity_mut()[..len], read);
    // SAFETY: [local] `scatter` initialized all `len` slots starting at `base`.
    #[expect(unsafe_code)]
    unsafe {
        out.set_len(base + len);
    }
    Ok(())
}

/// Reserves `validity.len()` slots in `out` and appends dense little-endian
/// packed elements of width 2, 4, or 8 bytes from `src`, writing `T::default()`
/// at null positions.
#[cfg(target_endian = "little")]
#[inline]
pub(crate) fn extend_scattered_pod<T: Pod + Default>(
    validity: &BitSlice<'_>,
    src: &[u8],
    out: &mut Vec<T>,
) -> Result<()> {
    #[inline(never)]
    fn go_u16(validity: &BitSlice<'_>, dst: &mut [MaybeUninit<u16>], src: &[u8]) {
        scatter_dense(validity, dst, src);
    }
    #[inline(never)]
    fn go_u32(validity: &BitSlice<'_>, dst: &mut [MaybeUninit<u32>], src: &[u8]) {
        scatter_dense(validity, dst, src);
    }
    #[inline(never)]
    fn go_u64(validity: &BitSlice<'_>, dst: &mut [MaybeUninit<u64>], src: &[u8]) {
        scatter_dense(validity, dst, src);
    }

    assert_eq!(align_of::<T>(), size_of::<T>());
    let default = T::default();
    assert!(
        T::as_pod_bytes(std::slice::from_ref(&default))
            .iter()
            .all(|&b| b == 0)
    );
    let validity = &exact_mask(validity);
    let len = validity.len();
    reserve(out, len)?;
    let base = out.len();
    let dst = out.spare_capacity_mut().as_mut_ptr();
    // SAFETY: [local] `T: Pod` has `align == size` matching the chosen unsigned
    // integer slice over `len` reserved spare slots.
    #[expect(unsafe_code)]
    unsafe {
        match size_of::<T>() {
            2 => go_u16(
                validity,
                std::slice::from_raw_parts_mut(dst.cast(), len),
                src,
            ),
            4 => go_u32(
                validity,
                std::slice::from_raw_parts_mut(dst.cast(), len),
                src,
            ),
            8 => go_u64(
                validity,
                std::slice::from_raw_parts_mut(dst.cast(), len),
                src,
            ),
            w => unreachable!("unsupported scattered width {w}"),
        }
        out.set_len(base + len);
    }
    Ok(())
}

/// [`scatter`] of the dense values packed in `src` (unaligned bytes): on x86_64
/// with AVX2, values of 4 and 8 bytes whose default is zero spread a vector at
/// a time ([`avx2`]).
#[inline]
pub(crate) fn scatter_dense<T: Pod + Default>(
    validity: &BitSlice<'_>,
    dst: &mut [MaybeUninit<T>],
    src: &[u8],
) {
    let validity = &exact_mask(validity);
    let len = validity.len();
    let valid = validity.valid_count();
    let width = size_of::<T>();
    assert_eq!(dst.len(), len);
    let src = &src[..valid.checked_mul(width).expect("dense byte count overflow")];
    #[cfg(target_arch = "x86_64")]
    if avx2::applies::<T>() {
        // SAFETY: [local] `dst` holds `len * width` contiguous writable bytes with alignment 1;
        // [cpu-feature] `avx2::applies` checked AVX2, POPCNT, width 4 or 8, and zero default.
        #[expect(unsafe_code)]
        unsafe {
            match width {
                4 => {
                    let out = std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), len);
                    avx2::scatter4(validity, out, src.as_chunks::<4>().0);
                }
                _ => {
                    let out = std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), len);
                    avx2::scatter8(validity, out, src.as_chunks::<8>().0);
                }
            }
        }
        return;
    }
    let default = T::default();
    let def_bytes = T::as_pod_bytes(std::slice::from_ref(&default));
    fn scatter_dense_unit<const W: usize, T>(
        validity: &BitSlice<'_>,
        dst: &mut [MaybeUninit<T>],
        src: &[u8],
        def_bytes: &[u8],
    ) {
        const { assert!(W > 0) };
        debug_assert_eq!(size_of::<T>(), W);
        let def: [u8; W] = def_bytes.try_into().unwrap();
        let src_u = src.as_chunks::<W>().0;
        // SAFETY: [local] `dst` holds `dst.len() * W` contiguous writable bytes (`align_of::<[u8; W]>() == 1`).
        #[expect(unsafe_code)]
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<[u8; W]>>(),
                dst.len(),
            )
        };
        scatter_with_default(validity, out, def, |k| src_u[k]);
    }
    match width {
        1 => scatter_dense_unit::<1, T>(validity, dst, src, def_bytes),
        2 => scatter_dense_unit::<2, T>(validity, dst, src, def_bytes),
        4 => scatter_dense_unit::<4, T>(validity, dst, src, def_bytes),
        8 => scatter_dense_unit::<8, T>(validity, dst, src, def_bytes),
        _ => scatter_with_default(validity, dst, default, |k| {
            let chunk = &src[k * width..(k + 1) * width];
            // SAFETY: [local] `chunk` has `size_of::<T>()` initialized bytes and `T: Pod`.
            #[expect(unsafe_code)]
            unsafe {
                chunk.as_ptr().cast::<T>().read_unaligned()
            }
        }),
    }
}

/// Whether [`scatter_dense`] spreads values of `T` a vector at a time.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn spreads_vectors<T: Pod + Default>() -> bool {
    avx2::applies::<T>()
}

/// AVX2 spreading of values of 4 and 8 bytes: a mixed word spreads a group
/// of 8 (or 4) slots at a time with one load of the dense values that follow
/// and a permutation of them to the valid slots, whose indices and null
/// lanes come from tables indexed by the group's bits.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        _mm_cvtsi64_si128, _mm256_and_si256, _mm256_cvtepi8_epi32, _mm256_cvtepu8_epi32,
        _mm256_loadu_si256, _mm256_permutevar8x32_epi32, _mm256_storeu_si256,
    };

    use std::mem::MaybeUninit;

    use super::{
        BitSlice, Pod, chunks, exact_mask, scatter_word, spread_word_back_scalar,
        spread_word_back_unit,
    };

    /// For each 8-bit group, byte `j` is the number of set bits below bit `j`:
    /// the dense value of slot `j` if it is valid.
    static BELOW: [u64; 256] = {
        let mut table = [0u64; 256];
        let mut b = 0;
        while b < 256 {
            let (mut packed, mut ones, mut j) = (0u64, 0u64, 0);
            while j < 8 {
                packed |= ones << (8 * j);
                ones += (b >> j) as u64 & 1;
                j += 1;
            }
            table[b] = packed;
            b += 1;
        }
        table
    };

    /// For each 8-bit group, byte `j` is `0xff` if bit `j` is set.
    static LANES: [u64; 256] = {
        let mut table = [0u64; 256];
        let mut b = 0;
        while b < 256 {
            let (mut packed, mut j) = (0u64, 0);
            while j < 8 {
                if b & (1 << j) != 0 {
                    packed |= 0xff << (8 * j);
                }
                j += 1;
            }
            table[b] = packed;
            b += 1;
        }
        table
    };

    /// For each 4-bit group: the 4-byte lanes `2i, 2i + 1` of the dense
    /// value of slot `i` if it is valid, from 4 dense values that start with
    /// the group's; a mask of the valid slots; and the lanes from 4 dense
    /// values that end with the group's.
    #[repr(C, align(32))]
    struct Wide([[u32; 8]; 16], [[u32; 8]; 16], [[u32; 8]; 16]);

    static WIDE: Wide = {
        let (mut perm, mut mask, mut back) = ([[0u32; 8]; 16], [[0u32; 8]; 16], [[0u32; 8]; 16]);
        let mut m = 0;
        while m < 16 {
            let skip = 4 - (m as u32).count_ones();
            let (mut k, mut i) = (0, 0);
            while i < 4 {
                if m & (1 << i) != 0 {
                    perm[m][2 * i] = 2 * k;
                    perm[m][2 * i + 1] = 2 * k + 1;
                    back[m][2 * i] = 2 * (k + skip);
                    back[m][2 * i + 1] = 2 * (k + skip) + 1;
                    mask[m][2 * i] = u32::MAX;
                    mask[m][2 * i + 1] = u32::MAX;
                    k += 1;
                }
                i += 1;
            }
            m += 1;
        }
        Wide(perm, mask, back)
    };

    /// Whether `T` spreads here: AVX2 and POPCNT are available, `T` is of 4
    /// or 8 bytes, and its default is all zero bytes.
    #[inline]
    pub(super) fn applies<T: Pod + Default>() -> bool {
        let default = T::default();
        let zero = matches!(size_of::<T>(), 4 | 8)
            && T::as_pod_bytes(std::slice::from_ref(&default))
                .iter()
                .all(|&b| b == 0);
        zero && crate::dispatch::has_avx2_popcnt()
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_u32x8(src: &[u32; 8]) -> core::arch::x86_64::__m256i {
        core::arch::x86_64::_mm256_setr_epi32(
            src[0] as i32,
            src[1] as i32,
            src[2] as i32,
            src[3] as i32,
            src[4] as i32,
            src[5] as i32,
            src[6] as i32,
            src[7] as i32,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[expect(unsafe_code)]
    fn store_32<const N: usize, const W: usize>(
        dst: &mut [MaybeUninit<[u8; W]>; N],
        v: core::arch::x86_64::__m256i,
    ) {
        const { assert!(N * W == 32) };
        // SAFETY: [local] `dst` is `N * W == 32` contiguous writable bytes.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), v) };
    }

    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    #[expect(unsafe_code)]
    fn scatter4_word(word: u64, dst: &mut [MaybeUninit<[u8; 4]>; 64], src: &[[u8; 4]]) {
        assert!(src.len() >= word.count_ones() as usize + 8);
        let (dst_chunks, _) = dst.as_chunks_mut::<8>();
        let mut k = 0;
        for (b, out_blk) in word.to_le_bytes().into_iter().zip(dst_chunks) {
            let b = usize::from(b);
            let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(BELOW[b] as i64));
            let lanes = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(LANES[b] as i64));
            // SAFETY: [local] entry assert guarantees `src.len() >= word.count_ones() + 8`,
            // and `k` tracks the count of set bits across prior bytes of `word`.
            let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(k).cast()) };
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, idx), lanes);
            store_32(out_blk, v);
            k += b.count_ones() as usize;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    #[expect(unsafe_code)]
    fn scatter8_word(word: u64, dst: &mut [MaybeUninit<[u8; 8]>; 64], src: &[[u8; 8]]) {
        assert!(src.len() >= word.count_ones() as usize + 8);
        let (dst_chunks, _) = dst.as_chunks_mut::<4>();
        let mut k = 0;
        for (q, out_blk) in dst_chunks.iter_mut().enumerate() {
            let m = (word >> (4 * q)) as usize & 15;
            let perm = load_u32x8(&WIDE.0[m]);
            let mask = load_u32x8(&WIDE.1[m]);
            // SAFETY: [local] entry assert guarantees `src.len() >= word.count_ones() + 8`,
            // and `k` counts set bits in prior nibbles.
            let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(k).cast()) };
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, perm), mask);
            store_32(out_blk, v);
            k += m.count_ones() as usize;
        }
    }

    /// [`super::scatter_dense`] of 4-byte values.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn scatter4(
        validity: &BitSlice<'_>,
        dst: &mut [MaybeUninit<[u8; 4]>],
        src: &[[u8; 4]],
    ) {
        words(validity, dst, src, |word, dst, src| {
            scatter4_word(word, dst, src);
        });
    }

    /// [`super::scatter_dense`] of 8-byte values.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn scatter8(
        validity: &BitSlice<'_>,
        dst: &mut [MaybeUninit<[u8; 8]>],
        src: &[[u8; 8]],
    ) {
        words(validity, dst, src, |word, dst, src| {
            scatter8_word(word, dst, src);
        });
    }

    /// Spreads the words of `validity`: whole and empty words, those near the
    /// end of the dense values and the last partial word as [`scatter`]
    /// does, the others with `mixed(word, dst, src)`, given the 64 slots of
    /// the word and its remaining dense slice (at least `ones + 8` entries).
    #[inline(always)]
    fn words<T: Copy + Default>(
        validity: &BitSlice<'_>,
        dst: &mut [MaybeUninit<T>],
        src: &[T],
        mixed: impl Fn(u64, &mut [MaybeUninit<T>; 64], &[T]),
    ) {
        let validity = &exact_mask(validity);
        let valid = validity.valid_count();
        assert_eq!(dst.len(), validity.len());
        assert_eq!(src.len(), valid);
        let chunks = chunks(validity);
        let read = |k: usize| src[k];
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<64>();
        let mut k = 0;
        for (word, out) in chunks.iter().zip(dst_chunks) {
            let ones = word.count_ones() as usize;
            if ones != 64 && ones != 0 && k + ones + 8 <= valid {
                mixed(word, out, &src[k..]);
                k += ones;
            } else {
                k = scatter_word(word, out, k, valid, &read);
            }
        }
        k = scatter_word(chunks.remainder_bits(), dst_rem, k, valid, &read);
        debug_assert_eq!(k, valid);
    }

    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    #[expect(unsafe_code)]
    fn in_place4_word(word: u64, p: &mut [[MaybeUninit<u8>; 4]], base: usize, mut k: usize) {
        let ones_total = word.count_ones() as usize;
        assert!(k >= ones_total + 8 && base + 64 <= p.len() && k <= base + 64);
        let ptr = p.as_mut_ptr();
        for c in (0..8).rev() {
            let b = (word >> (8 * c)) as usize & 255;
            let ones = b.count_ones() as usize;
            // The group's dense values are the last `ones` of the 8 loaded, so
            // lane `j` takes the one of rank `BELOW[b][j]` plus `8 - ones`.
            let below = BELOW[b] + (8 - ones) as u64 * 0x0101_0101_0101_0101;
            let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(below as i64));
            let lanes = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(LANES[b] as i64));
            // SAFETY: [local] `8 <= k <= base + 8 * c + 8 <= p.len()`, so the 8-slot load is in bounds.
            let v = unsafe { _mm256_loadu_si256(ptr.add(k - 8).cast()) };
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, idx), lanes);
            // SAFETY: [local] `base + 8 * c + 8 <= base + 64 <= p.len()`.
            unsafe { _mm256_storeu_si256(ptr.add(base + 8 * c).cast(), v) };
            k -= ones;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    #[expect(unsafe_code)]
    fn in_place8_word(word: u64, p: &mut [[MaybeUninit<u8>; 8]], base: usize, mut k: usize) {
        let ones_total = word.count_ones() as usize;
        assert!(k >= ones_total + 8 && base + 64 <= p.len() && k <= base + 64);
        let ptr = p.as_mut_ptr();
        for q in (0..16).rev() {
            let m = (word >> (4 * q)) as usize & 15;
            let perm = load_u32x8(&WIDE.2[m]);
            let mask = load_u32x8(&WIDE.1[m]);
            // SAFETY: [local] entry assert guarantees `4 <= k <= p.len()`.
            let v = unsafe { _mm256_loadu_si256(ptr.add(k - 4).cast()) };
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, perm), mask);
            // SAFETY: [local] `base + 4 * q + 4 <= base + 64 <= p.len()`.
            unsafe { _mm256_storeu_si256(ptr.add(base + 4 * q).cast(), v) };
            k -= m.count_ones() as usize;
        }
    }

    /// [`super::spread_in_place`] of 4-byte values, the dense ones at `p`.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn in_place4(validity: &BitSlice<'_>, p: &mut [[MaybeUninit<u8>; 4]]) {
        words_back(validity, p, [MaybeUninit::new(0); 4], |word, p, base, k| {
            in_place4_word(word, p, base, k);
        });
    }

    /// [`super::spread_in_place`] of 8-byte values, the dense ones at `p`.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn in_place8(validity: &BitSlice<'_>, p: &mut [[MaybeUninit<u8>; 8]]) {
        words_back(validity, p, [MaybeUninit::new(0); 8], |word, p, base, k| {
            in_place8_word(word, p, base, k);
        });
    }

    /// Spreads the words of `validity` in place from the last, as
    /// [`super::spread_in_place`] does: whole and empty words and those with
    /// fewer than 8 dense values before them as it does, the others with
    /// `mixed(word, p, base, k)`.
    #[inline(always)]
    fn words_back<T: Copy>(
        validity: &BitSlice<'_>,
        p: &mut [T],
        default: T,
        mixed: impl Fn(u64, &mut [T], usize, usize),
    ) {
        let validity = &exact_mask(validity);
        assert_eq!(p.len(), validity.len());
        let chunks = chunks(validity);
        let words = chunks.chunk_len();
        let mut k = spread_word_back_scalar(
            chunks.remainder_bits(),
            chunks.remainder_len(),
            p,
            64 * words,
            validity.valid_count(),
            default,
        );
        let mut w = words;
        while w > 0 && k < 64 * w {
            w -= 1;
            let word = chunks.chunk(w);
            let ones = word.count_ones() as usize;
            if ones != 64 && ones != 0 && k - ones >= 8 {
                mixed(word, p, 64 * w, k);
                k -= ones;
            } else {
                k = spread_word_back_unit(word, p, 64 * w, k, default);
            }
        }
        debug_assert_eq!(k, 64 * w);
    }
}

/// Appends `validity.len()` values to `out`: the values of `dense` in order
/// at the valid slots and `T::default()` at the null ones.
///
/// Returns an error unless `dense` has one value per valid slot.
pub fn spread<T: Pod + Default>(
    dense: &[T],
    validity: &BitSlice<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    let validity = &checked_dense(validity, dense.len())?;
    let len = validity.len();
    reserve(out, len)?;
    scatter_dense(
        validity,
        &mut out.spare_capacity_mut()[..len],
        T::as_pod_bytes(dense),
    );
    // SAFETY: [local] `scatter_dense` initialized all `len` slots after `out.len()`.
    #[expect(unsafe_code)]
    unsafe {
        out.set_len(out.len() + len);
    }
    Ok(())
}

/// Spreads the dense values `values[start..]`, one per valid slot, to the
/// `validity.len()` slots from `start` on, in place, from the back:
/// `values` grows to `start + validity.len()` values, `T::default()` at the
/// null slots.
///
/// Returns an error unless `values[start..]` has one value per valid slot.
#[expect(unsafe_code)]
pub fn spread_in_place<T: Pod + Default>(
    values: &mut Vec<T>,
    start: usize,
    validity: &BitSlice<'_>,
) -> Result<()> {
    let dense = values.len().checked_sub(start).ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "dense values start at {start}, past the {} values",
            values.len()
        ))
    })?;
    let validity = &checked_dense(validity, dense)?;
    let (len, valid) = (validity.len(), validity.valid_count());
    reserve(values, len - valid)?;
    let ptr = values.as_mut_ptr();

    if is_erased_width::<T>() {
        let default = T::default();
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = align_of::<T>() >= size_of::<T>() && avx2::applies::<T>();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        // SAFETY: [local] `start <= values.len()` and `reserve` ensures capacity for `start + len` elements.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                ptr.add(start).cast::<MaybeUninit<u8>>(),
                len * size_of::<T>(),
            )
        };
        spread_in_place_width(
            size_of::<T>(),
            bytes,
            validity,
            T::as_pod_bytes(std::slice::from_ref(&default)),
            use_avx2,
        );
    } else {
        // SAFETY: [local] `start <= values.len()` and `reserve` ensures capacity for `start + len` elements.
        let slots =
            unsafe { std::slice::from_raw_parts_mut(ptr.add(start).cast::<MaybeUninit<T>>(), len) };
        spread_in_place_fallback(slots, validity);
    }

    // SAFETY: [local] all `len` slots starting at `start` are now initialized.
    unsafe { values.set_len(start + len) };
    Ok(())
}

/// Spreads dense `width`-byte records stored in `values[start..]`, one per
/// valid slot of `validity`, across `validity.len()` slots starting at `start`,
/// zero-filling null slots in place from back to front.
///
/// Leaves `values` unchanged if `width == 0`, `start > values.len()`,
/// `values.len() - start` does not equal `validity.valid_count() * width`, the
/// target byte length overflows, or reservation fails.
#[expect(unsafe_code)]
pub fn spread_bytes_in_place(
    values: &mut Vec<u8>,
    start: usize,
    width: usize,
    validity: &BitSlice<'_>,
) -> Result<()> {
    if width == 0 {
        return Err(ParquetError::invalid_input(
            "spread_bytes_in_place requires a nonzero element width",
        ));
    }
    let dense_bytes = values.len().checked_sub(start).ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "dense values start at {start}, past the {} bytes",
            values.len()
        ))
    })?;
    if !dense_bytes.is_multiple_of(width) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{dense_bytes} dense bytes are not a multiple of element width {width}"
        )));
    }
    let validity = checked_dense(validity, dense_bytes / width)?;
    let (len, valid) = (validity.len(), validity.valid_count());
    let total_bytes = len.checked_mul(width).ok_or_else(|| {
        ParquetError::general_fmt(format_args!("{len} values of {width} bytes overflow"))
    })?;
    let extra_bytes = total_bytes - dense_bytes;
    if extra_bytes == 0 {
        return Ok(());
    }
    reserve(values, extra_bytes)?;
    let new_len = start.checked_add(total_bytes).ok_or_else(|| {
        ParquetError::general_fmt(format_args!(
            "spread byte length {start} + {total_bytes} overflows"
        ))
    })?;
    if matches!(width, 1 | 2 | 4 | 8 | 12 | 16 | 32) {
        let zero = [0u8; 32];
        // SAFETY: [local] `start <= values.len()` and `reserve(values, extra_bytes)` ensures capacity for `start + total_bytes`.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                values.as_mut_ptr().add(start).cast::<MaybeUninit<u8>>(),
                total_bytes,
            )
        };
        spread_in_place_width(width, bytes, &validity, &zero[..width], false);
        // SAFETY: [local] `spread_in_place_width` initialized all `total_bytes` bytes starting at `start`.
        unsafe { values.set_len(new_len) };
        return Ok(());
    }
    values.resize(new_len, 0);
    let out = &mut values[start..new_len];
    let mut src = valid;
    let chunks = validity.bit_chunks();
    let words = chunks.chunk_len();
    let mut spread_word = |src: &mut usize, word: u64, bits: usize, base: usize| {
        for j in (0..bits).rev() {
            let slot = base + j;
            let at = slot * width;
            if (word >> j) & 1 != 0 {
                *src -= 1;
                if *src != slot {
                    out.copy_within(*src * width..*src * width + width, at);
                }
            } else {
                out[at..at + width].fill(0);
            }
        }
    };
    spread_word(
        &mut src,
        chunks.remainder_bits(),
        chunks.remainder_len(),
        64 * words,
    );
    let mut w = words;
    while w > 0 && src < 64 * w {
        w -= 1;
        spread_word(&mut src, chunks.chunk(w), 64, 64 * w);
    }
    debug_assert_eq!(src, 64 * w);
    Ok(())
}

#[cold]
#[inline(never)]
fn spread_in_place_fallback<T: Copy + Default>(p: &mut [MaybeUninit<T>], validity: &BitSlice<'_>) {
    let validity = &exact_mask(validity);
    assert_eq!(p.len(), validity.len());
    let valid = validity.valid_count();
    let chunks = chunks(validity);
    let words = chunks.chunk_len();
    let default = MaybeUninit::new(T::default());
    let mut k = spread_word_back_scalar(
        chunks.remainder_bits(),
        chunks.remainder_len(),
        p,
        64 * words,
        valid,
        default,
    );
    let mut w = words;
    while w > 0 && k < 64 * w {
        w -= 1;
        k = spread_word_back_scalar(chunks.chunk(w), 64, p, 64 * w, k, default);
    }
    debug_assert_eq!(k, 64 * w);
}

/// Scatters 16-byte values with a zero default using baseline SSE2 `__m128i`
/// masks and stores so LLVM does not split `u128` into two 64-bit GPR copies
/// on `x86_64`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[expect(unsafe_code)]
pub(crate) fn scatter_u128_zero(
    validity: &BitSlice<'_>,
    dst: &mut [MaybeUninit<[u8; 16]>],
    read: impl Fn(usize) -> core::arch::x86_64::__m128i,
) {
    // SAFETY: [cpu-feature] SSE2 is baseline on `x86_64`.
    unsafe { scatter_u128_zero_sse2(validity, dst, read) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
#[expect(unsafe_code)]
fn store_u128_sse2(slot: &mut MaybeUninit<[u8; 16]>, v: core::arch::x86_64::__m128i) {
    // SAFETY: [local] `slot` is 16 contiguous writable bytes.
    unsafe { core::arch::x86_64::_mm_storeu_si128(slot.as_mut_ptr().cast(), v) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
fn scatter_u128_zero_sse2(
    validity: &BitSlice<'_>,
    dst: &mut [MaybeUninit<[u8; 16]>],
    read: impl Fn(usize) -> core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::{_mm_and_si128, _mm_set1_epi32, _mm_setzero_si128};

    let validity = &exact_mask(validity);
    assert_eq!(dst.len(), validity.len());
    let zero = _mm_setzero_si128();
    let chunks = chunks(validity);
    let valid = validity.valid_count();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<64>();
    let mut k = 0usize;
    for (word, out) in chunks.iter().zip(dst_chunks) {
        let ones = word.count_ones() as usize;
        if ones == 64 {
            for (j, slot) in out.iter_mut().enumerate() {
                store_u128_sse2(slot, read(k + j));
            }
        } else if ones == 0 {
            for slot in out.iter_mut() {
                store_u128_sse2(slot, zero);
            }
        } else if ones <= SPARSE_WORD as usize {
            for slot in out.iter_mut() {
                store_u128_sse2(slot, zero);
            }
            let (mut m, mut i) = (word, k);
            while m != 0 {
                let slot = &mut out[m.trailing_zeros() as usize];
                store_u128_sse2(slot, read(i));
                i += 1;
                m &= m - 1;
            }
        } else if k + ones < valid {
            let mut i = k;
            for (c, octet) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let byte = word >> (8 * c);
                for (j, slot) in octet.iter_mut().enumerate() {
                    let bit = (byte >> j) & 1;
                    let v = read(i);
                    let mask = _mm_set1_epi32((bit as i32).wrapping_neg());
                    store_u128_sse2(slot, _mm_and_si128(v, mask));
                    i += bit as usize;
                }
            }
        } else {
            let (last, mut i) = (valid - 1, k);
            for (j, slot) in out.iter_mut().enumerate() {
                let bit = (word >> j) & 1;
                let v = read(i.min(last));
                let mask = _mm_set1_epi32((bit as i32).wrapping_neg());
                store_u128_sse2(slot, _mm_and_si128(v, mask));
                i += bit as usize;
            }
        }
        k += ones;
    }
    if !dst_rem.is_empty() {
        let mut word = chunks.remainder_bits();
        for slot in dst_rem {
            let bit = (word & 1) != 0;
            word >>= 1;
            let v = if bit {
                let v = read(k);
                k += 1;
                v
            } else {
                zero
            };
            store_u128_sse2(slot, v);
        }
    }
    debug_assert_eq!(k, valid);
}

#[inline(never)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[expect(unsafe_code)]
fn spread_in_place_u128_sse2(
    p: &mut [[MaybeUninit<u8>; 16]],
    validity: &BitSlice<'_>,
    default: [u8; 16],
) {
    use core::arch::x86_64::{_mm_and_si128, _mm_loadu_si128, _mm_set1_epi32, _mm_storeu_si128};

    let validity = &exact_mask(validity);
    assert_eq!(p.len(), validity.len());
    let valid = validity.valid_count();
    let chunks = chunks(validity);
    let words = chunks.chunk_len();
    let def_uninit = default.map(MaybeUninit::new);
    let mut k = spread_word_back_scalar(
        chunks.remainder_bits(),
        chunks.remainder_len(),
        p,
        64 * words,
        valid,
        def_uninit,
    );
    if default != [0u8; 16] {
        let mut w = words;
        while w > 0 && k < 64 * w {
            w -= 1;
            k = spread_word_back_scalar(chunks.chunk(w), 64, p, 64 * w, k, def_uninit);
        }
        debug_assert_eq!(k, 64 * w);
        return;
    }
    let mut w = words;
    while w > 0 && k < 64 * w {
        w -= 1;
        let word = chunks.chunk(w);
        let base = 64 * w;
        let ones = word.count_ones() as usize;
        let first = k - ones;
        assert!(first <= base && base + 64 <= p.len() && k <= p.len());
        if ones == 64 {
            if first != base {
                p.copy_within(first..first + 64, base);
            }
        } else if ones == 0 {
            for slot in &mut p[base..base + 64] {
                slot.fill(MaybeUninit::new(0));
            }
        } else {
            let ptr = p.as_mut_ptr();
            let mut i = k;
            if first > 0 {
                for c in (0..8).rev() {
                    let byte = word >> (8 * c);
                    for j in (0..8).rev() {
                        let bit = (byte >> j) & 1;
                        // SAFETY: [local] `1 <= i <= k <= p.len()`.
                        let v = unsafe { _mm_loadu_si128(ptr.add(i - 1).cast()) };
                        let mask = _mm_set1_epi32((bit as i32).wrapping_neg());
                        let masked = _mm_and_si128(v, mask);
                        i -= bit as usize;
                        // SAFETY: [local] `base + 8 * c + j < base + 64 <= p.len()`.
                        unsafe { _mm_storeu_si128(ptr.add(base + 8 * c + j).cast(), masked) };
                    }
                }
            } else {
                for j in (0..64).rev() {
                    let bit = (word >> j) & 1;
                    // SAFETY: [local] `i.saturating_sub(1) < k <= p.len()` (`ones > 0`).
                    let v = unsafe { _mm_loadu_si128(ptr.add(i.saturating_sub(1)).cast()) };
                    let mask = _mm_set1_epi32((bit as i32).wrapping_neg());
                    let masked = _mm_and_si128(v, mask);
                    i -= bit as usize;
                    // SAFETY: [local] `base + j < base + 64 <= p.len()`.
                    unsafe { _mm_storeu_si128(ptr.add(base + j).cast(), masked) };
                }
            }
        }
        k = first;
    }
    debug_assert_eq!(k, 64 * w);
}

#[inline(never)]
fn spread_in_place_width(
    width: usize,
    p: &mut [MaybeUninit<u8>],
    validity: &BitSlice<'_>,
    default: &[u8],
    use_avx2: bool,
) {
    assert_eq!(p.len(), validity.len() * width);
    assert_eq!(default.len(), width);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: [cpu-feature] caller checked `avx2::applies::<T>()` (AVX2, POPCNT, zero default, width 4 or 8).
        #[expect(unsafe_code)]
        unsafe {
            match width {
                4 => avx2::in_place4(validity, p.as_chunks_mut::<4>().0),
                _ => avx2::in_place8(validity, p.as_chunks_mut::<8>().0),
            }
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    match width {
        1 => spread_in_place_unit(p, validity, MaybeUninit::new(default[0])),
        2 => spread_in_place_unit(
            p.as_chunks_mut::<2>().0,
            validity,
            <[u8; 2]>::try_from(default).unwrap().map(MaybeUninit::new),
        ),
        4 => spread_in_place_unit(
            p.as_chunks_mut::<4>().0,
            validity,
            <[u8; 4]>::try_from(default).unwrap().map(MaybeUninit::new),
        ),
        8 => spread_in_place_unit(
            p.as_chunks_mut::<8>().0,
            validity,
            <[u8; 8]>::try_from(default).unwrap().map(MaybeUninit::new),
        ),
        12 => spread_in_place_unit(
            p.as_chunks_mut::<12>().0,
            validity,
            <[u8; 12]>::try_from(default).unwrap().map(MaybeUninit::new),
        ),
        16 => {
            let d: [u8; 16] = default.try_into().unwrap();
            let slots = p.as_chunks_mut::<16>().0;
            #[cfg(target_arch = "x86_64")]
            // SAFETY: [cpu-feature] SSE2 is baseline on `x86_64`.
            #[expect(unsafe_code)]
            unsafe {
                spread_in_place_u128_sse2(slots, validity, d);
            }
            #[cfg(not(target_arch = "x86_64"))]
            spread_in_place_unit(slots, validity, d.map(MaybeUninit::new));
        }
        32 => spread_in_place_unit(
            p.as_chunks_mut::<32>().0,
            validity,
            <[u8; 32]>::try_from(default).unwrap().map(MaybeUninit::new),
        ),
        _ => unreachable!("unsupported erased width {width}"),
    }
}

#[inline(never)]
fn spread_in_place_unit<U: Copy>(p: &mut [U], validity: &BitSlice<'_>, default: U) {
    let validity = &exact_mask(validity);
    assert_eq!(p.len(), validity.len());
    let valid = validity.valid_count();
    let chunks = chunks(validity);
    let words = chunks.chunk_len();
    let mut k = spread_word_back_scalar(
        chunks.remainder_bits(),
        chunks.remainder_len(),
        p,
        64 * words,
        valid,
        default,
    );
    let mut w = words;
    while w > 0 && k < 64 * w {
        w -= 1;
        k = spread_word_back_unit(chunks.chunk(w), p, 64 * w, k, default);
    }
    debug_assert_eq!(k, 64 * w);
}

#[cold]
#[inline(never)]
fn spread_word_back_scalar<U: Copy>(
    word: u64,
    width: usize,
    p: &mut [U],
    base: usize,
    k: usize,
    default: U,
) -> usize {
    let ones = word.count_ones() as usize;
    let first = k - ones;
    assert!(first <= base && base + width <= p.len() && k <= p.len());
    let mut i = k;
    for j in (0..width).rev() {
        let bit = (word >> j) & 1;
        let v = if bit != 0 {
            i -= 1;
            p[i]
        } else {
            default
        };
        p[base + j] = v;
    }
    first
}

/// Moves the dense values to the 64 slots from `base` of `word`, from the
/// last, returning the number of dense values before them.
#[inline(always)]
fn spread_word_back_unit<U: Copy>(
    word: u64,
    p: &mut [U],
    base: usize,
    k: usize,
    default: U,
) -> usize {
    let ones = word.count_ones() as usize;
    let first = k - ones;
    assert!(first <= base && base + 64 <= p.len() && k <= p.len());
    if ones == 64 {
        if first != base {
            p.copy_within(first..first + 64, base);
        }
    } else if ones == 0 {
        p[base..base + 64].fill(default);
    } else if first > 0 {
        let mut i = k;
        for c in (0..8).rev() {
            let byte = word >> (8 * c);
            for j in (0..8).rev() {
                let bit = (byte >> j) & 1;
                let v = p[i - 1];
                i -= bit as usize;
                p[base + 8 * c + j] = if bit != 0 { v } else { default };
            }
        }
    } else {
        let mut i = k;
        for j in (0..64).rev() {
            let bit = (word >> j) & 1;
            let v = p[i.saturating_sub(1)];
            i -= bit as usize;
            p[base + j] = if bit != 0 { v } else { default };
        }
    }
    first
}

/// Spreads dense offsets to slotted ones in place, from the back.
///
/// `offsets[start..]` holds the dense offsets of the valid slots: the start
/// of the first value, then the end of each value. It grows to the
/// `validity.len() + 1` offsets of all slots from `start`, in which a null
/// slot is empty: it repeats the offset before it. No value bytes move.
///
/// Returns an error unless `offsets[start..]` has one offset per valid slot
/// plus one.
#[expect(unsafe_code)]
pub fn spread_offsets_in_place<O: Offset>(
    offsets: &mut Vec<O>,
    start: usize,
    validity: &BitSlice<'_>,
) -> Result<()> {
    let dense = offsets
        .len()
        .checked_sub(start)
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "dense offsets start at {start}, at or past the {} offsets",
                offsets.len()
            ))
        })?;
    let validity = &checked_dense(validity, dense)?;
    let (len, valid) = (validity.len(), validity.valid_count());
    reserve(offsets, len - valid)?;
    // SAFETY: [local] `start < offsets.len()` and `reserve` ensures capacity for `start + len + 1` offsets.
    let q = unsafe {
        std::slice::from_raw_parts_mut(
            offsets.as_mut_ptr().add(start).cast::<MaybeUninit<O>>(),
            len + 1,
        )
    };
    let chunks = chunks(validity);
    let words = chunks.chunk_len();
    let mut c = spread_offsets_word_back(
        chunks.remainder_bits(),
        chunks.remainder_len(),
        q,
        64 * words,
        valid,
    );
    let mut w = words;
    while w > 0 && c < 64 * w {
        w -= 1;
        c = spread_offsets_word_back(chunks.chunk(w), 64, q, 64 * w, c);
    }
    debug_assert_eq!(c, 64 * w);

    // SAFETY: [local] all `len + 1` offsets starting at `start` are now initialized.
    unsafe { offsets.set_len(start + len + 1) };
    Ok(())
}

/// Writes the end offsets `q[base + 1..=base + width]` of the `width` slots
/// of `word`, from the last, where `c` dense values precede slot
/// `base + width`, and returns the number that precede slot `base`.
#[inline(always)]
fn spread_offsets_word_back<O: Copy>(
    word: u64,
    width: usize,
    q: &mut [MaybeUninit<O>],
    base: usize,
    c: usize,
) -> usize {
    let ones = word.count_ones() as usize;
    let first = c - ones;
    assert!(first <= base && base + width < q.len() && c < q.len());
    if ones == width {
        if first != base {
            q.copy_within(first + 1..first + 1 + width, base + 1);
        }
    } else if ones == 0 {
        let fill = q[c];
        q[base + 1..=base + width].fill(fill);
    } else {
        let mut i = c;
        for j in (0..width).rev() {
            q[base + j + 1] = q[i];
            i -= ((word >> j) & 1) as usize;
        }
    }
    first
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::compact::tests::mixed_validity;
    use crate::test_sizes::{StdRng, or_miri};
    use par1_ir::bitmap::BitBuilder;
    use rand::prelude::*;

    /// Random validity of `n` slots after `shift` bits, as a bitmap and bools.
    pub(crate) fn random_validity(rng: &mut impl Rng, n: usize) -> (Vec<u8>, usize, Vec<bool>) {
        let shift = rng.random_range(0..70);
        let mut all = match rng.random_range(0..6) {
            0 => vec![true; shift + n],
            1 => vec![false; shift + n],
            _ => mixed_validity(rng, shift + n, shift),
        };
        for v in &mut all[..shift] {
            *v = rng.random();
        }
        let mut b = BitBuilder::new(shift + n);
        b.append_slice(&all);
        // Trailing bytes past the bits must not matter
        let mut bits = b.as_slice().to_vec();
        bits.extend_from_slice(&[0xff; 3]);
        (bits, shift, all[shift..].to_vec())
    }

    fn lengths(rng: &mut StdRng) -> usize {
        match rng.random_range(0..4) {
            0 => rng.random_range(0..4),
            1 => 64 * rng.random_range(1..5),
            2 => 64 * rng.random_range(1..5) + rng.random_range(1..64),
            _ => rng.random_range(0..700),
        }
    }

    #[test]
    fn validity_bounds() {
        assert!(BitSlice::try_new(&[0xff], 0, 8).is_ok());
        assert!(BitSlice::try_new(&[0xff], 1, 8).is_err());
        assert!(BitSlice::try_new(&[], 0, 0).is_ok());
        assert!(BitSlice::try_new(&[], usize::MAX, 1).is_err());
        assert!(BitSlice::try_new(&[0xff; 2], 3, usize::MAX).is_err());
        assert_eq!(BitSlice::try_new(&[0b1011], 1, 3).unwrap().valid_count(), 2);
        assert_eq!(
            BitSlice::try_new(&[0b101], 0, 3)
                .unwrap()
                .window(1, 2)
                .unwrap()
                .valid_count(),
            1
        );
    }

    fn model<T: Copy + Default>(dense: &[T], valid: &[bool]) -> Vec<T> {
        let mut it = dense.iter();
        valid
            .iter()
            .map(|&v| if v { *it.next().unwrap() } else { T::default() })
            .collect()
    }

    #[test]
    fn spread_matches_model() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..or_miri(600, 12) {
            let n = lengths(&mut rng);
            let (bits, shift, valid) = random_validity(&mut rng, n);
            let validity = BitSlice::try_new(&bits, shift, n).unwrap();
            let count = valid.iter().filter(|&&v| v).count();
            assert_eq!(validity.valid_count(), count);
            let dense: Vec<u64> = (0..count).map(|_| rng.random_range(1..u64::MAX)).collect();
            let expected = model(&dense, &valid);

            let mut out = vec![7u64];
            spread(&dense, &validity, &mut out).unwrap();
            assert_eq!(out[0], 7);
            assert_eq!(&out[1..], expected);

            let mut inplace = vec![9u64, 9];
            inplace.extend_from_slice(&dense);
            spread_in_place(&mut inplace, 2, &validity).unwrap();
            assert_eq!(&inplace[..2], [9, 9]);
            assert_eq!(&inplace[2..], expected);

            let views: Vec<u128> = dense.iter().map(|&v| v as u128 * 3).collect();
            let mut inplace = views.clone();
            spread_in_place(&mut inplace, 0, &validity).unwrap();
            assert_eq!(inplace, model(&views, &valid));

            if count > 0 {
                assert!(spread(&dense[1..], &validity, &mut out).is_err());
            }
            let mut bad = dense.clone();
            bad.push(1);
            assert!(spread_in_place(&mut bad, 0, &validity).is_err());
            let past = bad.len() + 1;
            assert!(spread_in_place(&mut bad, past, &validity).is_err());
        }
    }

    /// Long validities of words of every density, for values of 1, 8 and 16
    /// bytes, in both shapes: the words with a valid value after (or before)
    /// them, unrolled, and the last ones.
    #[test]
    fn long_validities_of_every_density() {
        fn check<T: Pod + Default + PartialEq + std::fmt::Debug>(
            rng: &mut StdRng,
            value: impl Fn(usize) -> T,
        ) {
            let n = rng.random_range(0..or_miri(5000, 1500));
            let (bits, shift, valid) = random_validity(rng, n);
            let validity = BitSlice::try_new(&bits, shift, n).unwrap();
            let dense: Vec<T> = (0..validity.valid_count()).map(&value).collect();
            let expected = model(&dense, &valid);
            let mut out = vec![value(9999)];
            spread(&dense, &validity, &mut out).unwrap();
            assert_eq!(out[1..], expected);
            let mut inplace = vec![value(9998)];
            inplace.extend_from_slice(&dense);
            spread_in_place(&mut inplace, 1, &validity).unwrap();
            assert_eq!(inplace[1..], expected);
        }

        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..or_miri(200, 3) {
            check(&mut rng, |i| (i % 251) as u8 + 1);
            check(&mut rng, |i| i as u64 + 1);
            check(&mut rng, |i| (i as u128 + 1) << 64);
        }
    }

    /// A validity from a sliced `BooleanBuffer`, whose bit offset is not 0 and
    /// whose bytes extend past its bits on both sides.
    #[test]
    fn sliced_boolean_buffers() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..or_miri(300, 15) {
            let total = rng.random_range(0..600);
            let all: Vec<bool> = (0..total).map(|_| rng.random_bool(0.6)).collect();
            let buffer = crate::compact::tests::bitmap(&all);
            let start = rng.random_range(0..=total);
            let len = rng.random_range(0..=total - start);
            let validity = BitSlice::try_new(buffer.as_slice(), 0, total)
                .unwrap()
                .window(start, len)
                .unwrap();
            let valid = &all[start..start + len];
            assert_eq!(validity.len(), len);
            assert_eq!(validity.valid_count(), valid.iter().filter(|&&v| v).count());

            let dense: Vec<u32> = (0..validity.valid_count() as u32).map(|i| i + 1).collect();
            let mut out = vec![9u32];
            spread(&dense, &validity, &mut out).unwrap();
            assert_eq!(out[1..], model(&dense, valid));
            let mut inplace = dense.clone();
            spread_in_place(&mut inplace, 0, &validity).unwrap();
            assert_eq!(inplace, model(&dense, valid));
            let mut offsets: Vec<i32> = (0..=dense.len() as i32).collect();
            spread_offsets_in_place(&mut offsets, 0, &validity).unwrap();
            assert_eq!(offsets.len(), len + 1);
            let mut k = 0;
            for (i, &v) in valid.iter().enumerate() {
                k += i32::from(v);
                assert_eq!(offsets[i + 1], k);
            }
        }
    }

    /// Contract A: on every error the outputs are as they were.
    #[test]
    fn short_dense_input_fails_for_unverified_and_verified_masks() {
        let unverified = BitSlice::try_new(&[0b11], 0, 2).unwrap();
        for mask in [unverified, unverified.verify()] {
            let mut out = vec![5i32];
            assert!(spread(&[7], &mask, &mut out).is_err());
            assert_eq!(out, [5]);
            assert!(spread_in_place(&mut out, 0, &mask).is_err());
            assert_eq!(out, [5]);
            let mut offsets = vec![0i32, 1];
            assert!(spread_offsets_in_place(&mut offsets, 0, &mask).is_err());
            assert_eq!(offsets, [0, 1]);
        }
    }

    #[test]
    fn errors_leave_outputs_unchanged() {
        let bits = [0b1011_0110u8; 4];
        let validity = BitSlice::try_new(&bits, 1, 30).unwrap();
        let mut out = vec![1u64, 2];
        assert!(spread(&[5; 3], &validity, &mut out).is_err());
        assert_eq!(out, [1, 2]);
        let mut values = vec![1u64, 2, 3];
        assert!(spread_in_place(&mut values, 0, &validity).is_err());
        assert!(spread_in_place(&mut values, 4, &validity).is_err());
        assert_eq!(values, [1, 2, 3]);
        let mut offsets = vec![0i64, 1, 2];
        assert!(spread_offsets_in_place(&mut offsets, 0, &validity).is_err());
        assert!(spread_offsets_in_place(&mut offsets, 3, &validity).is_err());
        assert_eq!(offsets, [0, 1, 2]);
    }

    #[test]
    fn offsets_match_model() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..or_miri(600, 20) {
            let n = lengths(&mut rng);
            let (bits, shift, valid) = random_validity(&mut rng, n);
            let validity = BitSlice::try_new(&bits, shift, n).unwrap();
            let count = validity.valid_count();
            let base = rng.random_range(0..100i32);
            let mut dense = vec![base];
            for _ in 0..count {
                let last = *dense.last().unwrap();
                dense.push(last + rng.random_range(0..5));
            }
            let mut expected = vec![base];
            let mut it = dense[1..].iter();
            for &v in &valid {
                let last = *expected.last().unwrap();
                expected.push(if v { *it.next().unwrap() } else { last });
            }

            let mut got = vec![-1, -2];
            got.extend_from_slice(&dense);
            spread_offsets_in_place(&mut got, 2, &validity).unwrap();
            assert_eq!(&got[..2], [-1, -2]);
            assert_eq!(&got[2..], expected);

            let mut wide: Vec<i64> = dense.iter().map(|&v| v as i64).collect();
            spread_offsets_in_place(&mut wide, 0, &validity).unwrap();
            assert!(wide.iter().zip(&expected).all(|(&a, &b)| a == b as i64));

            let mut bad = dense.clone();
            bad.pop();
            assert!(spread_offsets_in_place(&mut bad, 0, &validity).is_err());
            let past = bad.len();
            assert!(spread_offsets_in_place(&mut bad, past, &validity).is_err());
        }
    }

    #[test]
    fn spread_in_place_under_aligned_erased_types() {
        use par1_ir::column::{DayTime, Int256, MonthDayNano};

        // 3 full 64-slot words (all-valid, all-null, mixed) plus a partial tail.
        let mut bits = vec![0u8; 26];
        bits[0..8].fill(0xff);
        bits[8..16].fill(0x00);
        for b in &mut bits[16..24] {
            *b = 0b1011_0101;
        }
        bits[24] = 0b0101_1011;
        let len = 199usize;
        let validity = BitSlice::try_new(&bits, 0, len).unwrap();
        let valid: Vec<bool> = (0..len)
            .map(|i| (bits[i / 8] >> (i % 8)) & 1 != 0)
            .collect();
        let dense_len = validity.valid_count();

        fn check<T: Pod + Default + PartialEq + std::fmt::Debug>(
            validity: &BitSlice<'_>,
            valid: &[bool],
            dense_len: usize,
            make: impl Fn(usize) -> T,
        ) {
            let dense: Vec<T> = (0..dense_len).map(&make).collect();
            let expected = model(&dense, valid);
            // Try several start offsets and capacities to exercise both aligned
            // and unaligned runtime addresses of under-aligned allocations.
            for extra_cap in 0..4usize {
                let mut buf = Vec::with_capacity(1 + validity.len() + extra_cap);
                buf.push(make(999));
                buf.extend_from_slice(&dense);
                spread_in_place(&mut buf, 1, validity).unwrap();
                assert_eq!(buf[0], make(999));
                assert_eq!(&buf[1..], expected.as_slice());
            }
        }

        check(&validity, &valid, dense_len, |i| [i as u8, (i >> 8) as u8]);
        check(&validity, &valid, dense_len, |i| (i as u32).to_le_bytes());
        check(&validity, &valid, dense_len, |i| (i as u64).to_le_bytes());
        check(&validity, &valid, dense_len, |i| (i as u128).to_le_bytes());
        check(&validity, &valid, dense_len, |i| {
            let mut b = [0u8; 32];
            b[..16].copy_from_slice(&(i as u128).to_le_bytes());
            b[16..].copy_from_slice(&((i as u128) ^ 0xA55A).to_le_bytes());
            b
        });
        check(&validity, &valid, dense_len, |i| DayTime {
            days: i as i32,
            milliseconds: (i * 11) as i32,
        });
        check(&validity, &valid, dense_len, |i| MonthDayNano {
            months: i as i32,
            days: (i * 5) as i32,
            nanoseconds: (i as i64) * 100,
        });
        check(&validity, &valid, dense_len, |i| Int256 {
            low: i as u128,
            high: -(i as i128),
        });
    }

    #[test]
    fn spread_bytes_matches_model_and_preserves_errors() {
        let mut rng = StdRng::seed_from_u64(0x5B2E_AD01);
        for width in [1usize, 3, 4, 7, 16, 19] {
            for len in [0usize, 1, 63, 64, 65, 128] {
                let (bits, shift, valid) = random_validity(&mut rng, len);
                let validity = BitSlice::try_new(&bits, shift, len).unwrap();
                let count = validity.valid_count();
                let dense: Vec<u8> = (0..count * width).map(|i| (i * 31 + 7) as u8).collect();
                let mut expected = vec![0xEE, 0xDD, 0xCC];
                let mut src = 0usize;
                for &is_valid in &valid {
                    if is_valid {
                        expected.extend_from_slice(&dense[src..src + width]);
                        src += width;
                    } else {
                        expected.extend(std::iter::repeat_n(0u8, width));
                    }
                }
                let mut got = vec![0xEE, 0xDD, 0xCC];
                got.extend_from_slice(&dense);
                spread_bytes_in_place(&mut got, 3, width, &validity).unwrap();
                assert_eq!(got, expected, "width={width} len={len}");
            }
        }
        let mask = BitSlice::try_new(&[0b0101u8], 0, 4).unwrap();
        let mut buf = vec![1u8, 2, 3];
        assert!(spread_bytes_in_place(&mut buf, 0, 0, &mask).is_err());
        assert!(spread_bytes_in_place(&mut buf, 4, 2, &mask).is_err());
        assert!(spread_bytes_in_place(&mut buf, 0, 2, &mask).is_err());
        assert_eq!(buf, [1, 2, 3]);
    }

    #[test]
    fn spread_preserves_prefix_and_float_bits() {
        let dense_f32 = [-0.0f32, f32::from_bits(0x7FC0_1234), f32::INFINITY];
        let mask = BitSlice::try_new(&[0b010_110u8], 0, 6).unwrap();
        let mut out_f32 = vec![1.5f32];
        spread(&dense_f32, &mask, &mut out_f32).unwrap();
        let got_f32: Vec<u32> = out_f32.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_f32,
            [
                1.5f32.to_bits(),
                0,
                0x8000_0000,
                0x7FC0_1234,
                0,
                f32::INFINITY.to_bits(),
                0,
            ]
        );

        let dense_f64 = [-0.0f64, f64::from_bits(0x7FF8_0000_0000_00AB)];
        let mask64 = BitSlice::try_new(&[0b1001u8], 0, 4).unwrap();
        let mut out_f64 = vec![-2.0f64];
        spread(&dense_f64, &mask64, &mut out_f64).unwrap();
        let got_f64: Vec<u64> = out_f64.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_f64,
            [
                (-2.0f64).to_bits(),
                0x8000_0000_0000_0000,
                0,
                0,
                0x7FF8_0000_0000_00AB
            ]
        );

        let empty = BitSlice::try_new(&[], 0, 0).unwrap();
        spread(&[] as &[f64], &empty, &mut out_f64).unwrap();
        assert_eq!(out_f64.len(), 5);
    }
}
