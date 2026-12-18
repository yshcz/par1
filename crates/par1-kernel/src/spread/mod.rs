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

mod in_place;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::{BitSlice, Offset, Pod};

use crate::buffers::{InitCursor, is_erased_width, try_extend_pod_bytes, try_extend_with};
use crate::compact::SPARSE_WORD;
pub(crate) use in_place::{InPlaceSpread, try_spread_in_place};

/// Validates and computes `(masked, ones, base, first)` for one `<= 64`-slot
/// back-to-front in-place spread step (`None` when `width == 0`).
#[inline(always)]
pub(super) fn spread_window_bounds(
    write_end: usize,
    read_end: usize,
    word: u64,
    width: usize,
    min_pos: usize,
) -> Option<(u64, usize, usize, usize)> {
    assert!(width <= 64);
    if width == 0 {
        return None;
    }
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let masked = word & mask;
    let ones = masked.count_ones() as usize;
    let base = write_end
        .checked_sub(width)
        .expect("in-place spread past start");
    let first = read_end
        .checked_sub(ones)
        .expect("in-place spread underflow");
    assert!(base >= min_pos && first >= min_pos && first <= base && read_end <= write_end);
    Some((masked, ones, base, first))
}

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

/// Appends `validity.len()` values to `dst`: `read(k)` for the `k`-th valid
/// slot, and `T::default()` for a null slot.
#[inline(always)]
pub(crate) fn scatter<T: Copy + Default>(
    validity: &BitSlice<'_>,
    dst: &mut [std::mem::MaybeUninit<T>],
    read: impl Fn(usize) -> T,
) {
    let mut cur = InitCursor::new(dst);
    scatter_cursor(validity, &mut cur, read);
    assert_eq!(cur.len(), validity.len());
}

/// Like [`scatter`], writing `default` into null slots without requiring
/// `T: Default`.
#[inline(always)]
pub(crate) fn scatter_with_default<T: Copy>(
    validity: &BitSlice<'_>,
    dst: &mut [std::mem::MaybeUninit<T>],
    default: T,
    read: impl Fn(usize) -> T,
) {
    let mut cur = InitCursor::new(dst);
    scatter_cursor_with_default(validity, &mut cur, default, read);
    assert_eq!(cur.len(), validity.len());
}

/// Appends `validity.len()` values to `dst`: `read(k)` for the `k`-th valid
/// slot, and `T::default()` for a null slot.
#[inline(always)]
pub(crate) fn scatter_cursor<T: Copy + Default>(
    validity: &BitSlice<'_>,
    dst: &mut InitCursor<'_, T>,
    read: impl Fn(usize) -> T,
) {
    scatter_cursor_with_default(validity, dst, T::default(), read);
}

/// Like [`scatter_cursor`], writing `default` into null slots without requiring
/// `T: Default`.
#[inline(always)]
pub(crate) fn scatter_cursor_with_default<T: Copy>(
    validity: &BitSlice<'_>,
    dst: &mut InitCursor<'_, T>,
    default: T,
    read: impl Fn(usize) -> T,
) {
    let validity = &exact_mask(validity);
    assert!(dst.remaining_len() >= validity.len());
    let chunks = chunks(validity);
    let valid = validity.valid_count();
    let mut k = 0;
    for word in chunks {
        k = scatter_word_default_cursor(word, dst, k, valid, default, &read);
    }
    let rem_len = chunks.remainder_len();
    if rem_len > 0 {
        let mut word = chunks.remainder_bits();
        dst.write_with(rem_len, |_| {
            let bit = (word & 1) != 0;
            word >>= 1;
            if bit {
                let v = read(k);
                k += 1;
                v
            } else {
                default
            }
        });
    }
    debug_assert_eq!(k, valid);
}

/// Writes the 64 slots of `word` to `dst`, reading valid ones from `k` on, and
/// returns `k` plus the set bits of `word`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn scatter_word_cursor<T: Copy + Default>(
    word: u64,
    dst: &mut InitCursor<'_, T>,
    k: usize,
    valid: usize,
    read: &impl Fn(usize) -> T,
) -> usize {
    scatter_word_default_cursor(word, dst, k, valid, T::default(), read)
}

/// Writes the 64 slots of `word` to `dst`, using `default` for null slots.
#[inline(always)]
fn scatter_word_default_cursor<T: Copy>(
    word: u64,
    dst: &mut InitCursor<'_, T>,
    k: usize,
    valid: usize,
    default: T,
    read: &impl Fn(usize) -> T,
) -> usize {
    let ones = word.count_ones() as usize;
    if ones == 64 {
        dst.write_with(64, |j| read(k + j));
    } else if ones == 0 {
        dst.write_fill(64, default);
    } else if ones <= SPARSE_WORD as usize {
        dst.write_fill(64, default);
        let slots = dst.tail_mut(64);
        let (mut m, mut i) = (word, k);
        while m != 0 {
            slots[(m.trailing_zeros() as usize) & 63] = read(i);
            i += 1;
            m &= m - 1;
        }
    } else if k + ones < valid {
        // A valid value follows the word, so a null slot reads one (at
        // most `k + ones`) and drops it; 8 slots at a time, unrolled.
        let mut i = k;
        dst.write_arrays_with::<8>(8, |c| {
            let byte = word >> (8 * c);
            std::array::from_fn(|j| {
                let bit = (byte >> j) & 1 != 0;
                let v = read(i);
                i += usize::from(bit);
                if bit { v } else { default }
            })
        });
    } else {
        // `valid >= 1`, as the word has a set bit; a null slot reads a
        // valid value and drops it.
        let (last, mut i) = (valid - 1, k);
        dst.write_with(64, |j| {
            let bit = (word >> j) & 1 != 0;
            let v = read(i.min(last));
            i += usize::from(bit);
            if bit { v } else { default }
        });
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
    try_extend_with(out, validity.len(), |cursor| {
        scatter_cursor(validity, cursor, read);
        Ok(())
    })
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
    assert_eq!(align_of::<T>(), size_of::<T>());
    assert!(matches!(size_of::<T>(), 2 | 4 | 8));
    let default = T::default();
    let def_bytes = T::as_pod_bytes(std::slice::from_ref(&default));
    assert!(def_bytes.iter().all(|&b| b == 0));
    let validity = &exact_mask(validity);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = avx2::applies::<T>();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    try_extend_pod_bytes(out, validity.len(), |bytes| {
        scatter_dense_bytes(size_of::<T>(), validity, bytes, src, def_bytes, use_avx2);
        Ok(())
    })
}

#[inline(never)]
fn scatter_dense_bytes(
    width: usize,
    validity: &BitSlice<'_>,
    dst: &mut InitCursor<'_, u8>,
    src: &[u8],
    def_bytes: &[u8],
    use_avx2: bool,
) {
    let validity = &exact_mask(validity);
    let len = validity.len();
    let valid = validity.valid_count();
    assert!(dst.remaining_len() >= len.checked_mul(width).expect("dense byte count overflow"));
    assert_eq!(def_bytes.len(), width);
    let src = &src[..valid.checked_mul(width).expect("dense byte count overflow")];
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        match width {
            4 => dst.write_unaligned_pod::<[u8; 4], _>(|out| {
                // SAFETY: [cpu-feature] caller checked `avx2::applies` (AVX2, POPCNT, zero default, width 4).
                #[expect(unsafe_code, reason = "AVX2/POPCNT runtime feature dispatch")]
                unsafe {
                    avx2::scatter4(validity, out, src.as_chunks::<4>().0);
                }
            }),
            8 => dst.write_unaligned_pod::<[u8; 8], _>(|out| {
                // SAFETY: [cpu-feature] caller checked `avx2::applies` (AVX2, POPCNT, zero default, width 8).
                #[expect(unsafe_code, reason = "AVX2/POPCNT runtime feature dispatch")]
                unsafe {
                    avx2::scatter8(validity, out, src.as_chunks::<8>().0);
                }
            }),
            _ => unreachable!("AVX2 scatter only supports widths 4 and 8"),
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    fn scatter_dense_unit<const W: usize>(
        validity: &BitSlice<'_>,
        dst: &mut InitCursor<'_, u8>,
        src: &[u8],
        def_bytes: &[u8],
    ) {
        const { assert!(W > 0) };
        let def: [u8; W] = def_bytes.try_into().unwrap();
        let src_u = src.as_chunks::<W>().0;
        dst.write_unaligned_pod::<[u8; W], _>(|out| {
            scatter_cursor_with_default(validity, out, def, |k| src_u[k]);
        });
    }

    match width {
        1 => scatter_dense_unit::<1>(validity, dst, src, def_bytes),
        2 => scatter_dense_unit::<2>(validity, dst, src, def_bytes),
        4 => scatter_dense_unit::<4>(validity, dst, src, def_bytes),
        8 => scatter_dense_unit::<8>(validity, dst, src, def_bytes),
        _ => {
            let chunks = chunks(validity);
            let mut k = 0usize;
            for word in chunks {
                let ones = word.count_ones() as usize;
                if ones == 64 {
                    dst.write_slice(&src[k * width..(k + 64) * width]);
                    k += 64;
                } else {
                    for j in 0..64 {
                        if (word >> j) & 1 != 0 {
                            dst.write_slice(&src[k * width..(k + 1) * width]);
                            k += 1;
                        } else {
                            dst.write_slice(def_bytes);
                        }
                    }
                }
            }
            let rem_len = chunks.remainder_len();
            let rem = chunks.remainder_bits();
            for j in 0..rem_len {
                if (rem >> j) & 1 != 0 {
                    dst.write_slice(&src[k * width..(k + 1) * width]);
                    k += 1;
                } else {
                    dst.write_slice(def_bytes);
                }
            }
            debug_assert_eq!(k, valid);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn scatter_dense<T: Pod + Default>(
    validity: &BitSlice<'_>,
    dst: &mut [std::mem::MaybeUninit<T>],
    src: &[u8],
) {
    let mut cur = InitCursor::new(dst);
    scatter_dense_cursor(validity, &mut cur, src);
    assert_eq!(cur.len(), validity.len());
}

/// [`scatter_cursor`] of the dense values packed in `src` (unaligned bytes):
/// on x86_64 with AVX2, values of 4 and 8 bytes whose default is zero spread a
/// vector at a time (`avx2`).
#[inline]
pub(crate) fn scatter_dense_cursor<T: Pod + Default>(
    validity: &BitSlice<'_>,
    dst: &mut InitCursor<'_, T>,
    src: &[u8],
) {
    let default = T::default();
    let def_bytes = T::as_pod_bytes(std::slice::from_ref(&default));
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = avx2::applies::<T>();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    dst.as_pod_bytes_cursor(|bytes| {
        scatter_dense_bytes(size_of::<T>(), validity, bytes, src, def_bytes, use_avx2);
    });
}

/// Whether [`scatter_dense_cursor`] spreads values of `T` a vector at a time.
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
        _mm256_permutevar8x32_epi32,
    };

    use crate::buffers::InitCursor;
    use crate::simd::x86::{load_m256i, m256i_to_u8x4_8, m256i_to_u8x8_4};

    use super::{BitSlice, InPlaceSpread, Pod, chunks, exact_mask, scatter_word_cursor};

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
    #[target_feature(enable = "avx2,popcnt")]
    fn scatter4_word(word: u64, dst: &mut InitCursor<'_, [u8; 4]>, src: &[[u8; 4]; 64]) {
        let bytes = src.as_flattened();
        let mut k = 0usize;
        dst.write_arrays_with::<8>(8, |c| {
            let b = ((word >> (8 * c)) & 0xFF) as usize;
            let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(BELOW[b] as i64));
            let lanes = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(LANES[b] as i64));
            let at = k.min(56);
            let slice: &[u8; 32] = bytes[at * 4..at * 4 + 32].try_into().unwrap();
            let v = load_m256i(slice);
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, idx), lanes);
            k += b.count_ones() as usize;
            m256i_to_u8x4_8(v)
        });
    }

    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    fn scatter8_word(word: u64, dst: &mut InitCursor<'_, [u8; 8]>, src: &[[u8; 8]; 64]) {
        let bytes = src.as_flattened();
        let mut k = 0usize;
        dst.write_arrays_with::<4>(16, |q| {
            let m = ((word >> (4 * q)) & 15) as usize;
            let perm = load_u32x8(&WIDE.0[m]);
            let mask = load_u32x8(&WIDE.1[m]);
            let at = k.min(60);
            let slice: &[u8; 32] = bytes[at * 8..at * 8 + 32].try_into().unwrap();
            let v = load_m256i(slice);
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, perm), mask);
            k += m.count_ones() as usize;
            m256i_to_u8x8_4(v)
        });
    }

    /// [`super::scatter_dense_cursor`] of 4-byte values.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn scatter4(
        validity: &BitSlice<'_>,
        dst: &mut InitCursor<'_, [u8; 4]>,
        src: &[[u8; 4]],
    ) {
        words(validity, dst, src, |word, dst, src| {
            scatter4_word(word, dst, src);
        });
    }

    /// [`super::scatter_dense_cursor`] of 8-byte values.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn scatter8(
        validity: &BitSlice<'_>,
        dst: &mut InitCursor<'_, [u8; 8]>,
        src: &[[u8; 8]],
    ) {
        words(validity, dst, src, |word, dst, src| {
            scatter8_word(word, dst, src);
        });
    }

    /// Spreads the words of `validity`: whole and empty words, those near the
    /// end of the dense values and the last partial word as [`super::scatter_cursor`]
    /// does, the others with `mixed(word, dst, src)`, given a 64-entry dense
    /// window starting at `k`.
    #[inline(always)]
    fn words<T: Copy + Default>(
        validity: &BitSlice<'_>,
        dst: &mut InitCursor<'_, T>,
        src: &[T],
        mixed: impl Fn(u64, &mut InitCursor<'_, T>, &[T; 64]),
    ) {
        let validity = &exact_mask(validity);
        let valid = validity.valid_count();
        assert!(dst.remaining_len() >= validity.len());
        assert_eq!(src.len(), valid);
        let chunks = chunks(validity);
        let read = |k: usize| src[k];
        let mut k = 0;
        for word in chunks {
            let ones = word.count_ones() as usize;
            if ones != 64 && ones != 0 && k + 64 <= valid {
                let block: &[T; 64] = src[k..k + 64].try_into().unwrap();
                mixed(word, dst, block);
                k += ones;
            } else {
                k = scatter_word_cursor(word, dst, k, valid, &read);
            }
        }
        let rem_len = chunks.remainder_len();
        if rem_len > 0 {
            let mut word = chunks.remainder_bits();
            dst.write_with(rem_len, |_| {
                let bit = (word & 1) != 0;
                word >>= 1;
                if bit {
                    let v = read(k);
                    k += 1;
                    v
                } else {
                    T::default()
                }
            });
        }
        debug_assert_eq!(k, valid);
    }

    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    fn in_place4_word(word: u64, spread: &mut InPlaceSpread<'_, [u8; 4]>) {
        spread.spread_word_back::<8, 8>(word, |dense, b| {
            let ones = b.count_ones() as usize;
            // The group's dense values are the last `ones` of the 8 loaded, so
            // lane `j` takes the one of rank `BELOW[b][j]` plus `8 - ones`.
            let below = BELOW[b] + (8 - ones) as u64 * 0x0101_0101_0101_0101;
            let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(below as i64));
            let lanes = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(LANES[b] as i64));
            let slice: &[u8; 32] = dense.as_flattened().try_into().unwrap();
            let v = load_m256i(slice);
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, idx), lanes);
            m256i_to_u8x4_8(v)
        });
    }

    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    fn in_place8_word(word: u64, spread: &mut InPlaceSpread<'_, [u8; 8]>) {
        spread.spread_word_back::<4, 16>(word, |dense, m| {
            let perm = load_u32x8(&WIDE.2[m]);
            let mask = load_u32x8(&WIDE.1[m]);
            let slice: &[u8; 32] = dense.as_flattened().try_into().unwrap();
            let v = load_m256i(slice);
            let v = _mm256_and_si256(_mm256_permutevar8x32_epi32(v, perm), mask);
            m256i_to_u8x8_4(v)
        });
    }

    /// [`super::spread_in_place`] of 4-byte values.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn in_place4(validity: &BitSlice<'_>, spread: &mut InPlaceSpread<'_, [u8; 4]>) {
        words_back(validity, spread, [0u8; 4], |word, spread| {
            in_place4_word(word, spread);
        });
    }

    /// [`super::spread_in_place`] of 8-byte values.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn in_place8(validity: &BitSlice<'_>, spread: &mut InPlaceSpread<'_, [u8; 8]>) {
        words_back(validity, spread, [0u8; 8], |word, spread| {
            in_place8_word(word, spread);
        });
    }

    /// Spreads the words of `validity` in place from the last, as
    /// [`super::spread_in_place`] does: whole and empty words and those with
    /// fewer than 8 dense values before them via scalar fallback, the others
    /// with `mixed(word, spread)`.
    #[inline(always)]
    fn words_back<T: Copy>(
        validity: &BitSlice<'_>,
        spread: &mut InPlaceSpread<'_, T>,
        default: T,
        mixed: impl Fn(u64, &mut InPlaceSpread<'_, T>),
    ) {
        let validity = &exact_mask(validity);
        assert_eq!(spread.len(), validity.len());
        assert_eq!(spread.read_end(), validity.valid_count());
        let chunks = chunks(validity);
        let words = chunks.chunk_len();
        spread.spread_bits_back(chunks.remainder_bits(), chunks.remainder_len(), default);
        let mut w = words;
        while w > 0 && !spread.is_done() {
            w -= 1;
            let word = chunks.chunk(w);
            let ones = word.count_ones() as usize;
            if ones != 64 && ones != 0 && spread.read_end() >= ones + 8 {
                mixed(word, spread);
            } else {
                spread.spread_bits_back(word, 64, default);
            }
        }
        debug_assert_eq!(spread.read_end(), 64 * w);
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
    try_extend_with(out, validity.len(), |cursor| {
        scatter_dense_cursor(validity, cursor, T::as_pod_bytes(dense));
        Ok(())
    })
}

/// Spreads the dense values `values[start..]`, one per valid slot, to the
/// `validity.len()` slots from `start` on, in place, from the back:
/// `values` grows to `start + validity.len()` values, `T::default()` at the
/// null slots.
///
/// Returns an error unless `values[start..]` has one value per valid slot.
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
    let len = validity.len();
    try_spread_in_place(values, start, len, |spread| {
        if is_erased_width::<T>() {
            let default = T::default();
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = align_of::<T>() >= size_of::<T>() && avx2::applies::<T>();
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;
            spread.as_pod_bytes(|bytes| {
                spread_in_place_width(
                    size_of::<T>(),
                    bytes,
                    validity,
                    T::as_pod_bytes(std::slice::from_ref(&default)),
                    use_avx2,
                );
            });
        } else {
            spread_in_place_fallback(spread, validity);
        }
    })
}

/// Spreads dense `width`-byte records stored in `values[start..]`, one per
/// valid slot of `validity`, across `validity.len()` slots starting at `start`,
/// zero-filling null slots in place from back to front.
///
/// Leaves `values` unchanged if `width == 0`, `start > values.len()`,
/// `values.len() - start` does not equal `validity.valid_count() * width`, the
/// target byte length overflows, or reservation fails.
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
    let new_len = start.checked_add(total_bytes).ok_or_else(|| {
        ParquetError::general_fmt(format_args!(
            "spread byte length {start} + {total_bytes} overflows"
        ))
    })?;
    if matches!(width, 1 | 2 | 4 | 8 | 12 | 16 | 32) {
        let zero = [0u8; 32];
        return try_spread_in_place(values, start, total_bytes, |bytes| {
            spread_in_place_width(width, bytes, &validity, &zero[..width], false);
        });
    }
    crate::buffers::reserve(values, extra_bytes)?;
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
fn spread_in_place_fallback<T: Copy + Default>(
    spread: &mut InPlaceSpread<'_, T>,
    validity: &BitSlice<'_>,
) {
    spread_in_place_unit(spread, validity, T::default());
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn scatter_u128_zero(
    validity: &BitSlice<'_>,
    dst: &mut [std::mem::MaybeUninit<[u8; 16]>],
    read: impl Fn(usize) -> core::arch::x86_64::__m128i,
) {
    let mut cur = InitCursor::new(dst);
    scatter_u128_zero_cursor(validity, &mut cur, read);
    assert_eq!(cur.len(), validity.len());
}

/// Scatters 16-byte values with a zero default using baseline SSE2 `__m128i`
/// masks and stores so LLVM does not split `u128` into two 64-bit GPR copies
/// on `x86_64`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[expect(unsafe_code, reason = "baseline SSE2 target_feature dispatch")]
pub(crate) fn scatter_u128_zero_cursor(
    validity: &BitSlice<'_>,
    dst: &mut InitCursor<'_, [u8; 16]>,
    read: impl Fn(usize) -> core::arch::x86_64::__m128i,
) {
    // SAFETY: [cpu-feature] SSE2 is baseline on `x86_64`.
    unsafe { scatter_u128_zero_sse2(validity, dst, read) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
fn scatter_u128_zero_sse2(
    validity: &BitSlice<'_>,
    dst: &mut InitCursor<'_, [u8; 16]>,
    read: impl Fn(usize) -> core::arch::x86_64::__m128i,
) {
    use core::arch::x86_64::{_mm_and_si128, _mm_set1_epi32};

    use crate::simd::x86::m128i_to_u8x16;

    let validity = &exact_mask(validity);
    assert!(dst.remaining_len() >= validity.len());
    let zero = [0u8; 16];
    let chunks = chunks(validity);
    let valid = validity.valid_count();
    let mut k = 0usize;
    for word in chunks {
        let ones = word.count_ones() as usize;
        if ones == 64 {
            dst.write_with(64, |j| m128i_to_u8x16(read(k + j)));
        } else if ones == 0 {
            dst.write_fill(64, zero);
        } else if ones <= SPARSE_WORD as usize {
            dst.write_fill(64, zero);
            let slots = dst.tail_mut(64);
            let (mut m, mut i) = (word, k);
            while m != 0 {
                slots[(m.trailing_zeros() as usize) & 63] = m128i_to_u8x16(read(i));
                i += 1;
                m &= m - 1;
            }
        } else if k + ones < valid {
            let mut i = k;
            dst.write_arrays_with::<8>(8, |c| {
                let byte = word >> (8 * c);
                std::array::from_fn(|j| {
                    let bit = (byte >> j) & 1;
                    let v = read(i);
                    let mask = _mm_set1_epi32((bit as i32).wrapping_neg());
                    i += bit as usize;
                    m128i_to_u8x16(_mm_and_si128(v, mask))
                })
            });
        } else {
            let (last, mut i) = (valid - 1, k);
            dst.write_with(64, |j| {
                let bit = (word >> j) & 1;
                let v = read(i.min(last));
                let mask = _mm_set1_epi32((bit as i32).wrapping_neg());
                i += bit as usize;
                m128i_to_u8x16(_mm_and_si128(v, mask))
            });
        }
        k += ones;
    }
    let rem_len = chunks.remainder_len();
    if rem_len > 0 {
        let mut word = chunks.remainder_bits();
        dst.write_with(rem_len, |_| {
            let bit = (word & 1) != 0;
            word >>= 1;
            if bit {
                let v = m128i_to_u8x16(read(k));
                k += 1;
                v
            } else {
                zero
            }
        });
    }
    debug_assert_eq!(k, valid);
}

#[inline(never)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
fn spread_in_place_u128_sse2(
    spread: &mut InPlaceSpread<'_, [u8; 16]>,
    validity: &BitSlice<'_>,
    default: [u8; 16],
) {
    use core::arch::x86_64::{_mm_and_si128, _mm_set1_epi32};

    use crate::simd::x86::{load_m128i, m128i_to_u8x16};

    if default != [0u8; 16] {
        spread_in_place_unit(spread, validity, default);
        return;
    }
    let validity = &exact_mask(validity);
    assert_eq!(spread.len(), validity.len());
    assert_eq!(spread.read_end(), validity.valid_count());
    let chunks = chunks(validity);
    let words = chunks.chunk_len();
    spread.spread_bits_back(chunks.remainder_bits(), chunks.remainder_len(), [0u8; 16]);
    let mut w = words;
    while w > 0 && !spread.is_done() {
        w -= 1;
        let word = chunks.chunk(w);
        let ones = word.count_ones() as usize;
        if ones != 0 && ones != 64 && spread.read_end() > ones {
            spread.spread_word_back::<1, 64>(word, |dense, bit| {
                let v = load_m128i(&dense[0]);
                let mask = _mm_set1_epi32((bit as i32).wrapping_neg());
                [m128i_to_u8x16(_mm_and_si128(v, mask))]
            });
        } else {
            spread.spread_bits_back(word, 64, [0u8; 16]);
        }
    }
    debug_assert_eq!(spread.read_end(), 64 * w);
}

#[inline(never)]
fn spread_in_place_width(
    width: usize,
    bytes: &mut InPlaceSpread<'_, u8>,
    validity: &BitSlice<'_>,
    default: &[u8],
    use_avx2: bool,
) {
    assert_eq!(bytes.len(), validity.len() * width);
    assert_eq!(default.len(), width);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        match width {
            4 => bytes.with_unaligned_pod::<[u8; 4], _>(|slots| {
                // SAFETY: [cpu-feature] caller checked `avx2::applies` (AVX2, POPCNT, zero default, width 4).
                #[expect(unsafe_code, reason = "AVX2/POPCNT runtime feature dispatch")]
                unsafe {
                    avx2::in_place4(validity, slots);
                }
            }),
            8 => bytes.with_unaligned_pod::<[u8; 8], _>(|slots| {
                // SAFETY: [cpu-feature] caller checked `avx2::applies` (AVX2, POPCNT, zero default, width 8).
                #[expect(unsafe_code, reason = "AVX2/POPCNT runtime feature dispatch")]
                unsafe {
                    avx2::in_place8(validity, slots);
                }
            }),
            _ => unreachable!("AVX2 in-place spread only supports widths 4 and 8"),
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    match width {
        1 => spread_in_place_unit(bytes, validity, default[0]),
        2 => bytes.with_unaligned_pod::<[u8; 2], _>(|slots| {
            spread_in_place_unit(slots, validity, default.try_into().unwrap());
        }),
        4 => bytes.with_unaligned_pod::<[u8; 4], _>(|slots| {
            spread_in_place_unit(slots, validity, default.try_into().unwrap());
        }),
        8 => bytes.with_unaligned_pod::<[u8; 8], _>(|slots| {
            spread_in_place_unit(slots, validity, default.try_into().unwrap());
        }),
        12 => bytes.with_unaligned_pod::<[u8; 12], _>(|slots| {
            spread_in_place_unit(slots, validity, default.try_into().unwrap());
        }),
        16 => bytes.with_unaligned_pod::<[u8; 16], _>(|slots| {
            let d: [u8; 16] = default.try_into().unwrap();
            #[cfg(target_arch = "x86_64")]
            // SAFETY: [cpu-feature] SSE2 is baseline on `x86_64`.
            #[expect(unsafe_code, reason = "baseline SSE2 target_feature dispatch")]
            unsafe {
                spread_in_place_u128_sse2(slots, validity, d);
            }
            #[cfg(not(target_arch = "x86_64"))]
            spread_in_place_unit(slots, validity, d);
        }),
        32 => bytes.with_unaligned_pod::<[u8; 32], _>(|slots| {
            spread_in_place_unit(slots, validity, default.try_into().unwrap());
        }),
        _ => unreachable!("unsupported erased width {width}"),
    }
}

#[inline(never)]
fn spread_in_place_unit<U: Copy>(
    spread: &mut InPlaceSpread<'_, U>,
    validity: &BitSlice<'_>,
    default: U,
) {
    let validity = &exact_mask(validity);
    assert_eq!(spread.len(), validity.len());
    assert_eq!(spread.read_end(), validity.valid_count());
    let chunks = chunks(validity);
    let words = chunks.chunk_len();
    spread.spread_bits_back(chunks.remainder_bits(), chunks.remainder_len(), default);
    let mut w = words;
    while w > 0 && !spread.is_done() {
        w -= 1;
        spread.spread_bits_back(chunks.chunk(w), 64, default);
    }
    debug_assert_eq!(spread.read_end(), 64 * w);
}

/// Spreads dense offsets inside `spread` to slotted offsets in place, from the
/// back: `spread`'s initialized dense prefix holds one offset per valid slot
/// plus the leading start offset at index `0`, and each null slot repeats the
/// preceding offset.
#[inline(always)]
pub(crate) fn spread_offsets_cursor<O: Offset>(
    spread: &mut InPlaceSpread<'_, O>,
    validity: &BitSlice<'_>,
) {
    let chunks = chunks(validity);
    let mut w = chunks.chunk_len();
    spread.spread_offsets_bits_back(chunks.remainder_bits(), chunks.remainder_len());
    while w > 0 && !spread.is_done() {
        w -= 1;
        spread.spread_offsets_bits_back(chunks.chunk(w), 64);
    }
    debug_assert_eq!(spread.read_end(), 64 * w + 1);
}

/// Spreads dense `offsets[start..]` across `validity` in place.
///
/// `offsets[start..]` holds one offset per valid slot plus one: the start
/// of the first value, then the end of each value. It grows to the
/// `validity.len() + 1` offsets of all slots from `start`, in which a null
/// slot is empty: it repeats the offset before it. No value bytes move.
///
/// Returns an error unless `offsets[start..]` has one offset per valid slot
/// plus one.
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
    let len = validity.len();
    let total = len.checked_add(1).ok_or_else(|| {
        ParquetError::general_fmt(format_args!("offset count {len} + 1 overflows"))
    })?;
    try_spread_in_place(offsets, start, total, |spread| {
        spread_offsets_cursor(spread, validity);
    })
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

    /// Under the [decoding contract](crate#decoding-contract), every error
    /// leaves the outputs as they were.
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
