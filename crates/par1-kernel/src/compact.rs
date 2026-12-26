//! Branchless and SIMD compress-store compaction kernels for slices selected
//! by packed little-endian bitmasks.
//!
//! Compact selected elements from a slice into an output `Vec` without branch
//! mispredictions:
//!
//! - [`compact_copy_into`] and [`compact_mask_copy_into`] copy [`Pod`]
//!   elements unchanged, dispatching sparse 64-bit mask words through
//!   bit-iteration loops and denser words through byte-indexed lookup tables
//!   or SIMD shuffles (`AVX2` / `NEON`).
//! - [`compact_into`] maps each selected element through a closure `T -> O`
//!   while compacting.
//!
//! # Example
//!
//! ```
//! use par1_ir::BitSlice;
//! use par1_kernel::compact::compact_mask_copy_into;
//!
//! let values = [10_i32, 20, 30, 40, 50];
//! let mask = BitSlice::try_new(&[0b10101_u8], 0, values.len())?;
//! let mut out = Vec::new();
//! compact_mask_copy_into(&values, mask, &mut out);
//! assert_eq!(out, [10, 30, 50]);
//! # Ok::<(), par1_ir::IrError>(())
//! ```

use par1_format::errors::Result;
use par1_ir::bit::BitChunks;
use par1_ir::{BitSlice, Pod};

use crate::bitpack::low_bits;
use crate::buffers::{InitCursor, extend_spare, overwrite_slice, try_extend_spare};

/// Words with at most this many valid rows are compacted one valid row at a
/// time; denser ones use byte-indexed tables or SIMD permutes.
pub(crate) const SPARSE_WORD: u32 = 16;

/// 256-entry lane-compaction table (2 KiB): for each 8-bit mask `m`, the low
/// `m.count_ones()` bytes hold the indices `0..8` of set bits in ascending
/// order. Shared across scalar byte-at-a-time compaction and SIMD shuffles.
static SET_BITS: [[u8; 8]; 256] = {
    let mut table = [[0u8; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (m >> lane) & 1 != 0 {
                table[m][dst] = lane as u8;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
};

/// 256-entry byte-shuffle table (4 KiB) for compacting 8 × 16-bit lanes.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
static COMPACT_LUT_8X16: [[u8; 16]; 256] = {
    let mut table = [[0u8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (m >> lane) & 1 != 0 {
                table[m][2 * dst] = (2 * lane) as u8;
                table[m][2 * dst + 1] = (2 * lane + 1) as u8;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
};

/// Single 32-byte aligned `vpermd` index vector for compacting 4 × 64-bit lanes.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Lane4x64([u32; 8]);

/// 16-entry `vpermd` table (512 B) for compacting 4 × 64-bit lanes on AVX2.
#[cfg(target_arch = "x86_64")]
static COMPACT_LUT_4X64: [Lane4x64; 16] = {
    let mut table = [const { Lane4x64([0u32; 8]) }; 16];
    let mut m = 0usize;
    while m < 16 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if (m >> lane) & 1 != 0 {
                table[m].0[2 * dst] = (2 * lane) as u32;
                table[m].0[2 * dst + 1] = (2 * lane + 1) as u32;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    table
};

/// 16-byte aligned NEON `vqtbl1q_u8` lookup table for 4 × 32-bit lanes.
#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
struct AlignedLanes4x32([[u8; 16]; 16]);

/// 16-entry byte-shuffle table (256 B) for compacting 4 × 32-bit lanes on NEON.
#[cfg(target_arch = "aarch64")]
static COMPACT_LUT_4X32: AlignedLanes4x32 = {
    let mut table = [[0u8; 16]; 16];
    let mut m = 0usize;
    while m < 16 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if (m >> lane) & 1 != 0 {
                let s = (4 * lane) as u8;
                table[m][4 * dst] = s;
                table[m][4 * dst + 1] = s + 1;
                table[m][4 * dst + 2] = s + 2;
                table[m][4 * dst + 3] = s + 3;
                dst += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    AlignedLanes4x32(table)
};

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
thread_local! {
    /// Whether to force the portable compaction kernels on this test thread.
    pub(crate) static PORTABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn allow_simd() -> bool {
    #[cfg(test)]
    {
        !PORTABLE.get()
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// Appends `map(v)` for each valid value `v` of `values` to `out`, in order.
///
/// When `mask` is present, its row `i` selects `values[i]`; otherwise every
/// value is mapped.
///
/// # Panics
///
/// Panics if the mask length differs from `values.len()`.
#[inline]
pub fn compact_into<T: Copy, O: Copy>(
    values: &[T],
    mask: Option<BitSlice<'_>>,
    out: &mut Vec<O>,
    map: impl Fn(T) -> O,
) {
    match mask {
        Some(mask) => {
            assert_eq!(mask.len(), values.len(), "selection length mismatch");
            let chunks = mask.bit_chunks();
            let valid = mask.valid_count();
            extend_spare(out, valid, |cursor| {
                let written = compact_map(&chunks, values, cursor, map);
                assert_eq!(written, valid, "valid count larger than set bits");
            });
        }
        None => {
            out.extend(values.iter().copied().map(map));
        }
    }
}

/// Compacts the 64 `u32` lanes of `src` selected by `w` into `dst` (which must
/// hold at least 64 slots to accommodate SIMD overshoot writes) and returns the
/// number of lanes written.
#[inline]
pub(crate) fn compact_u32_word(w: u64, src: &[u32; 64], dst: &mut [u32]) -> usize {
    overwrite_slice(&mut dst[..64], |cursor| {
        #[cfg(target_arch = "x86_64")]
        if allow_simd() && crate::dispatch::has_avx2_popcnt() {
            let rows: &[[u8; 4]; 64] = Pod::as_pod_bytes(src)
                .as_chunks::<4>()
                .0
                .try_into()
                .unwrap();
            return cursor.as_pod_cursor::<[u8; 4], _>(|out4| {
                // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 + POPCNT support.
                #[expect(unsafe_code, reason = "AVX2/POPCNT runtime feature dispatch")]
                unsafe {
                    avx2::compact_word_4(w, rows, out4)
                }
            });
        }
        compact_copy_word(w, src, cursor)
    })
}

/// Appends `selected` little-endian raw elements of width `size_of::<T>()`
/// (`1`, `2`, `4`, `8`, or `16`) selected by `mask` from `input` into `out`.
#[inline]
pub(crate) fn compact_append_le_bytes<T: Pod>(
    input: &[u8],
    mask: &BitChunks<'_>,
    selected: usize,
    out: &mut Vec<T>,
) -> Result<()> {
    const {
        assert!(cfg!(target_endian = "little"));
        assert!(matches!(size_of::<T>(), 1 | 2 | 4 | 8 | 16));
    }
    try_extend_spare(out, selected, |cursor| {
        let written = cursor.as_pod_bytes_cursor(|bytes| {
            compact_copy_bytes_width(size_of::<T>(), input, mask, bytes)
        });
        assert_eq!(written, selected, "valid count does not match set bits");
        Ok(())
    })
}

/// Appends `selected` mapped elements `f(v)` selected by `mask` from `values`
/// into `out`.
#[inline]
pub(crate) fn compact_append_mapped<T: Copy, O: Copy>(
    values: &[T],
    mask: &BitChunks<'_>,
    selected: usize,
    out: &mut Vec<O>,
    f: impl Fn(T) -> O,
) -> Result<()> {
    try_extend_spare(out, selected, |cursor| {
        let written = compact_map(mask, values, cursor, f);
        assert_eq!(written, selected, "valid count does not match set bits");
        Ok(())
    })
}

/// Compacts the elements of `values` (at most 64) selected by `mask` into
/// `out` using SIMD dispatch certified by `token`, returning how many elements
/// were written.
#[inline(always)]
pub(crate) fn compact_word_cursor<T: CompactPrimitive, C: crate::dispatch::CpuToken>(
    values: &[T],
    mask: u64,
    out: &mut InitCursor<'_, T>,
    token: C,
) -> usize {
    let ones = mask.count_ones() as usize;
    let wrote = T::compact_chunk_cursor(values, mask, out, token);
    debug_assert_eq!(wrote, ones);
    wrote
}

#[inline]
fn compact_copy_with_count<T: Pod>(
    values: &[T],
    mask: &BitChunks<'_>,
    selected: usize,
    out: &mut Vec<T>,
) {
    extend_spare(out, selected, |cursor| {
        let written = if matches!(size_of::<T>(), 1 | 2 | 4 | 8 | 16) {
            cursor.as_pod_bytes_cursor(|bytes| {
                compact_copy_bytes_width(size_of::<T>(), T::as_pod_bytes(values), mask, bytes)
            })
        } else {
            compact_copy(mask, values, cursor)
        };
        assert_eq!(written, selected, "valid count does not match set bits");
    });
}

/// Compacts elements of byte width `width` (`1`, `2`, `4`, `8`, or `16`)
/// selected by `mask` from `src` into `dst`, returning how many were written.
#[inline(never)]
pub(crate) fn compact_copy_bytes_width(
    width: usize,
    src: &[u8],
    mask: &BitChunks<'_>,
    dst: &mut InitCursor<'_, u8>,
) -> usize {
    #[inline(always)]
    fn go<const W: usize>(src: &[u8], mask: &BitChunks<'_>, dst: &mut InitCursor<'_, u8>) -> usize {
        let (src_u, rem) = src.as_chunks::<W>();
        assert!(rem.is_empty());
        dst.write_unaligned_pod::<[u8; W], _>(|dst_u| compact_copy(mask, src_u, dst_u))
    }
    match width {
        1 => compact_copy(mask, src, dst),
        2 => go::<2>(src, mask, dst),
        4 => go::<4>(src, mask, dst),
        8 => go::<8>(src, mask, dst),
        16 => go::<16>(src, mask, dst),
        _ => unreachable!("unsupported compact width {width}"),
    }
}

/// Appends the raw bytes of `f(v)` for each element `v` of `values` whose bit
/// in `chunks` is set into `out`, verifying exactly `valid` elements are written.
#[inline]
pub(crate) fn compact_append_mapped_bytes<T: Copy, O: Pod>(
    values: &[T],
    chunks: &BitChunks<'_>,
    valid: usize,
    out: &mut Vec<u8>,
    f: impl Fn(T) -> O,
) {
    let width = size_of::<O>();
    let bytes = valid
        .checked_mul(width)
        .expect("the selected values fit a buffer");
    extend_spare(out, bytes, |cursor| {
        let written = if align_of::<O>() == 1 {
            cursor.write_unaligned_pod::<O, _>(|dst| compact_map(chunks, values, dst, f))
        } else {
            let (words, tail) = values.as_chunks::<64>();
            let cap_elems = cursor.remaining_len() / width;
            let mut k = 0;
            for (mut m, rows) in chunks.iter().zip(words) {
                assert!(
                    k + m.count_ones() as usize <= cap_elems,
                    "valid count smaller than set bits"
                );
                while m != 0 {
                    let v = f(rows[m.trailing_zeros() as usize]);
                    cursor.write_slice(O::as_pod_bytes(std::slice::from_ref(&v)));
                    k += 1;
                    m &= m - 1;
                }
            }
            let mut m = chunks.remainder_bits();
            assert!(
                k + m.count_ones() as usize <= cap_elems,
                "valid count smaller than set bits"
            );
            while m != 0 {
                let v = f(tail[m.trailing_zeros() as usize]);
                cursor.write_slice(O::as_pod_bytes(std::slice::from_ref(&v)));
                k += 1;
                m &= m - 1;
            }
            k
        };
        assert_eq!(written, valid, "valid count larger than set bits");
    });
}

/// Appends the raw bytes of elements of width `width` (`1`, `2`, `4`, `8`, or
/// `16`) selected by `chunks` from `src` into `out`, verifying `valid` elements
/// are written.
#[inline]
pub(crate) fn compact_append_bytes_width(
    width: usize,
    src: &[u8],
    chunks: &BitChunks<'_>,
    valid: usize,
    out: &mut Vec<u8>,
) {
    let bytes = valid
        .checked_mul(width)
        .expect("the selected values fit a buffer");
    extend_spare(out, bytes, |cursor| {
        let written = compact_copy_bytes_width(width, src, chunks, cursor);
        assert_eq!(written, valid, "valid count larger than set bits");
    });
}

/// Appends the values selected by `mask` in order, without converting them.
/// The mask must have one bit per value in `values`.
///
/// # Panics
///
/// Panics if the logical bit length of `mask` differs from `values.len()`.
#[inline]
pub fn compact_copy_into<T: Pod>(values: &[T], mask: &BitChunks<'_>, out: &mut Vec<T>) {
    assert_eq!(values.len(), mask.chunk_len() * 64 + mask.remainder_len());
    compact_copy_with_count(values, mask, mask.count_ones(), out);
}

/// Appends the values selected by `mask` in order without converting them,
/// reusing [`BitSlice::valid_count`] when already verified.
///
/// # Panics
///
/// Panics if `mask.len() != values.len()`.
#[inline]
pub fn compact_mask_copy_into<T: Pod>(values: &[T], mask: BitSlice<'_>, out: &mut Vec<T>) {
    assert_eq!(mask.len(), values.len(), "selection length mismatch");
    let chunks = mask.bit_chunks();
    compact_copy_with_count(values, &chunks, mask.valid_count(), out);
}

pub(crate) fn count_set_bits(chunks: &BitChunks<'_>) -> usize {
    chunks.count_ones()
}

/// Copies each value of `src` whose bit in `chunks` is set into `out` in order,
/// returning how many values were written.
#[inline]
fn compact_copy<T: Pod>(chunks: &BitChunks<'_>, src: &[T], out: &mut InitCursor<'_, T>) -> usize {
    assert_eq!(src.len(), chunks.chunk_len() * 64 + chunks.remainder_len());
    #[cfg(target_arch = "x86_64")]
    if matches!(size_of::<T>(), 4 | 8) && allow_simd() && crate::dispatch::has_avx2_popcnt() {
        return out.as_pod_bytes_cursor(|bytes| match size_of::<T>() {
            4 => bytes.write_unaligned_pod::<[u8; 4], _>(|out4| {
                let src4 = Pod::as_pod_bytes(src).as_chunks::<4>().0;
                // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 + POPCNT support.
                #[expect(unsafe_code, reason = "AVX2/POPCNT runtime feature dispatch")]
                unsafe {
                    avx2::compact4(chunks, src4, out4)
                }
            }),
            _ => bytes.write_unaligned_pod::<[u8; 8], _>(|out8| {
                let src8 = Pod::as_pod_bytes(src).as_chunks::<8>().0;
                // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 + POPCNT support.
                #[expect(unsafe_code, reason = "AVX2/POPCNT runtime feature dispatch")]
                unsafe {
                    avx2::compact8(chunks, src8, out8)
                }
            }),
        });
    }

    let (words, tail) = src.as_chunks::<64>();
    let mut k = 0;

    for (w, rows) in chunks.iter().zip(words) {
        k += if out.remaining_len() >= 64 {
            compact_copy_word(w, rows, out)
        } else {
            assert!(
                w.count_ones() as usize <= out.remaining_len(),
                "valid count smaller than set bits"
            );
            compact_exact(w, rows, out, &|v| v)
        };
    }

    let w = chunks.remainder_bits();
    assert!(
        w.count_ones() as usize <= out.remaining_len(),
        "valid count smaller than set bits"
    );
    k + compact_exact(w, tail, out, &|v| v)
}

/// Writes `f(v)` to `out`, in order, for each value `v` of `src` whose bit in
/// `chunks` is set, returning how many values were written.
#[inline]
fn compact_map<T: Copy, O: Copy>(
    chunks: &BitChunks<'_>,
    src: &[T],
    out: &mut InitCursor<'_, O>,
    f: impl Fn(T) -> O,
) -> usize {
    assert_eq!(src.len(), chunks.chunk_len() * 64 + chunks.remainder_len());
    let (words, tail) = src.as_chunks::<64>();
    let mut k = 0;

    for (w, rows) in chunks.iter().zip(words) {
        k += if out.remaining_len() >= 64 {
            compact_map_word(w, rows, out, &f)
        } else {
            assert!(
                w.count_ones() as usize <= out.remaining_len(),
                "valid count smaller than set bits"
            );
            compact_exact(w, rows, out, &f)
        };
    }

    let w = chunks.remainder_bits();
    assert!(
        w.count_ones() as usize <= out.remaining_len(),
        "valid count smaller than set bits"
    );
    k + compact_exact(w, tail, out, &f)
}

/// Writes `f(v)` to `out`, in order, for each value `v` of `rows` whose bit
/// is set in `w`, without overshoot, and returns how many it wrote.
#[inline(always)]
fn compact_exact<T: Copy, O: Copy>(
    w: u64,
    rows: &[T],
    out: &mut InitCursor<'_, O>,
    f: &impl Fn(T) -> O,
) -> usize {
    let count = w.count_ones() as usize;
    let mut m = w;
    if let Ok(block) = <&[T; 64]>::try_from(rows) {
        out.write_with(count, |_| {
            let j = (m.trailing_zeros() as usize) & 63;
            m &= m - 1;
            f(block[j])
        });
        return count;
    }
    if w != 0 {
        assert!((63 - w.leading_zeros() as usize) < rows.len());
    }
    out.write_with(count, |_| {
        let j = m.trailing_zeros() as usize;
        m &= m - 1;
        f(rows[j])
    });
    count
}

/// Writes each value of `rows` whose bit is set in `w` to `out` in order,
/// returning how many it wrote. Requires at least 64 remaining slots in `out`.
#[inline(always)]
fn compact_copy_word<T: Pod>(w: u64, rows: &[T; 64], out: &mut InitCursor<'_, T>) -> usize {
    if w == u64::MAX {
        out.write_slice(rows);
        return 64;
    }

    let n = w.count_ones();
    if n <= SPARSE_WORD {
        return compact_exact(w, rows, out, &|v| v);
    }

    // For 16-byte descriptors (such as `Utf8View`) with few contiguous runs,
    // copy runs directly instead of 64 table-indexed moves.
    if size_of::<T>() == 16 && (w & !(w << 1)).count_ones() <= 8 {
        let mut m = w;
        let mut k = 0;
        while m != 0 {
            let start = m.trailing_zeros() as usize;
            let shifted = m >> start;
            let run = shifted.trailing_ones() as usize;
            out.write_slice(&rows[start..start + run]);
            k += run;
            if start + run >= 64 {
                break;
            }
            m = (shifted >> run) << (start + run);
        }
        return k;
    }

    // A shuffle per 4 values beats the scalar byte table for 4-byte lanes, but
    // not for 8-byte lanes.
    #[cfg(target_arch = "aarch64")]
    if size_of::<T>() == 4 && allow_simd() {
        let src_b: &[u8; 256] = Pod::as_pod_bytes(rows).try_into().unwrap();
        return out.as_pod_bytes_cursor(|bytes| {
            bytes.write_unaligned_pod::<[u8; 4], _>(|out4| neon::compact_word_4(w, src_b, out4))
        });
    }

    let blocks8 = rows.as_chunks::<8>().0;
    out.write_compacted_mask::<8, 8>(w, |g, b| {
        let eight = &blocks8[g];
        let at = &SET_BITS[b];
        std::array::from_fn(|j| eight[(at[j] as usize) & 7])
    });
    n as usize
}

/// Writes `f(v)` for each value `v` of `rows` whose bit is set in `w` to
/// `out` in order, returning how many it wrote. Requires at least 64 remaining
/// slots in `out`.
#[inline(always)]
fn compact_map_word<T: Copy, O: Copy>(
    w: u64,
    rows: &[T; 64],
    out: &mut InitCursor<'_, O>,
    f: &impl Fn(T) -> O,
) -> usize {
    if w == u64::MAX {
        out.write_map(rows, f);
        return 64;
    }

    let n = w.count_ones();
    if n <= SPARSE_WORD {
        return compact_exact(w, rows, out, f);
    }

    let blocks8 = rows.as_chunks::<8>().0;
    out.write_compacted_mask::<8, 8>(w, |g, b| {
        let eight = &blocks8[g];
        let at = &SET_BITS[b];
        std::array::from_fn(|j| f(eight[(at[j] as usize) & 7]))
    });
    n as usize
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::vqtbl1q_u8;

    use crate::buffers::InitCursor;
    use crate::simd::neon::{load_u8x16, u8x16_to_array};

    use super::COMPACT_LUT_4X32;

    #[target_feature(enable = "neon")]
    #[inline]
    fn compact_word_4_neon(w: u64, src: &[u8; 256], out: &mut InitCursor<'_, [u8; 4]>) -> usize {
        let chunks = src.as_chunks::<16>().0;
        out.write_compacted_mask::<4, 16>(w, |i, m| {
            let v = load_u8x16(&chunks[i]);
            let lanes = load_u8x16(&COMPACT_LUT_4X32.0[m]);
            let bytes = u8x16_to_array(vqtbl1q_u8(v, lanes));
            let (lanes4, _) = bytes.as_chunks::<4>();
            [lanes4[0], lanes4[1], lanes4[2], lanes4[3]]
        });
        w.count_ones() as usize
    }

    /// Copies the 4-byte values of `src` whose bit is set in `w` to `out` in
    /// order, returning the count copied.
    #[inline(always)]
    pub(super) fn compact_word_4(
        w: u64,
        src: &[u8; 256],
        out: &mut InitCursor<'_, [u8; 4]>,
    ) -> usize {
        // SAFETY: [cpu-feature] NEON is baseline on aarch64.
        #[expect(unsafe_code, reason = "baseline NEON target_feature dispatch")]
        unsafe {
            compact_word_4_neon(w, src, out)
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{_mm256_cvtepu8_epi32, _mm256_permutevar8x32_epi32};

    use par1_ir::Pod;
    use par1_ir::bit::BitChunks;

    use crate::buffers::InitCursor;
    use crate::simd::x86::{load_m128i_u64, load_m256i, m256i_to_u8x4_8, m256i_to_u8x8_4};

    use super::{COMPACT_LUT_4X64, SET_BITS, SPARSE_WORD, compact_exact};

    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn compact4(
        chunks: &BitChunks<'_>,
        src: &[[u8; 4]],
        out: &mut InitCursor<'_, [u8; 4]>,
    ) -> usize {
        let (words, tail) = src.as_chunks::<64>();
        let mut k = 0;

        for (w, rows) in chunks.iter().zip(words) {
            k += if out.remaining_len() >= 64 {
                compact_word_4(w, rows, out)
            } else {
                assert!(
                    w.count_ones() as usize <= out.remaining_len(),
                    "valid count smaller than set bits"
                );
                compact_exact(w, rows, out, &|v| v)
            };
        }

        let w = chunks.remainder_bits();
        assert!(
            w.count_ones() as usize <= out.remaining_len(),
            "valid count smaller than set bits"
        );
        k + compact_exact(w, tail, out, &|v| v)
    }

    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn compact8(
        chunks: &BitChunks<'_>,
        src: &[[u8; 8]],
        out: &mut InitCursor<'_, [u8; 8]>,
    ) -> usize {
        let (words, tail) = src.as_chunks::<64>();
        let mut k = 0;

        for (w, rows) in chunks.iter().zip(words) {
            k += if out.remaining_len() >= 64 {
                compact_word_8(w, rows, out)
            } else {
                assert!(
                    w.count_ones() as usize <= out.remaining_len(),
                    "valid count smaller than set bits"
                );
                compact_exact(w, rows, out, &|v| v)
            };
        }

        let w = chunks.remainder_bits();
        assert!(
            w.count_ones() as usize <= out.remaining_len(),
            "valid count smaller than set bits"
        );
        k + compact_exact(w, tail, out, &|v| v)
    }

    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    pub(super) fn compact_word_4(
        w: u64,
        rows: &[[u8; 4]; 64],
        out: &mut InitCursor<'_, [u8; 4]>,
    ) -> usize {
        if w == u64::MAX {
            out.write_slice(rows);
            return 64;
        }

        let n = w.count_ones();
        if n <= SPARSE_WORD {
            return compact_exact(w, rows, out, &|v| v);
        }

        let chunks = rows.as_slice().as_flattened().as_chunks::<32>().0;
        out.write_compacted_mask::<8, 8>(w, |i, m| {
            let v = load_m256i(&chunks[i]);
            let lanes = _mm256_cvtepu8_epi32(load_m128i_u64(&SET_BITS[m]));
            let packed = _mm256_permutevar8x32_epi32(v, lanes);
            m256i_to_u8x4_8(packed)
        });
        n as usize
    }

    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    pub(super) fn compact_word_8(
        w: u64,
        rows: &[[u8; 8]; 64],
        out: &mut InitCursor<'_, [u8; 8]>,
    ) -> usize {
        if w == u64::MAX {
            out.write_slice(rows);
            return 64;
        }

        let n = w.count_ones();
        if n <= SPARSE_WORD {
            return compact_exact(w, rows, out, &|v| v);
        }

        let chunks = rows.as_slice().as_flattened().as_chunks::<32>().0;
        out.write_compacted_mask::<4, 16>(w, |i, m| {
            let v = load_m256i(&chunks[i]);
            let lut_bytes: &[u8; 32] = Pod::as_pod_bytes(&COMPACT_LUT_4X64[m].0)
                .try_into()
                .unwrap();
            let lanes = load_m256i(lut_bytes);
            let packed = _mm256_permutevar8x32_epi32(v, lanes);
            m256i_to_u8x8_4(packed)
        });
        n as usize
    }
}

/// Portable scalar compaction of at most 64 elements selected by `mask_word`.
#[inline(always)]
fn compact_chunk_scalar<T: Copy>(
    values: &[T],
    mask_word: u64,
    out: &mut InitCursor<'_, T>,
) -> usize {
    debug_assert!(values.len() <= 64);
    if mask_word == 0 {
        return 0;
    }
    if values.len() == 64 && mask_word == u64::MAX {
        out.write_slice(values);
        return 64;
    }
    compact_exact(mask_word, values, out, &|v| v)
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
macro_rules! define_compact_chunk64 {
    (
        $(#[$meta:meta])*
        fn_name: $fn_name:ident,
        width: $w:literal,
        groups: $groups:literal,
        lanes: $lanes:literal,
        mask: $mask:literal,
        step: |$values:ident, $g:ident, $bits:ident| $step:block
    ) => {
        $(#[$meta])*
        #[inline]
        fn $fn_name(
            $values: &[[u8; $w]; 64],
            mask_word: u64,
            out: &mut InitCursor<'_, [u8; $w]>,
        ) -> usize {
            let pop = mask_word.count_ones() as usize;
            if (pop + $lanes).min(64) <= out.remaining_len() {
                out.write_compacted_mask::<$lanes, $groups>(mask_word, |$g, $bits| $step);
                return pop;
            }
            for $g in 0..$groups {
                let $bits = ((mask_word >> ($g * $lanes)) & $mask) as usize;
                if $bits == 0 {
                    continue;
                }
                let ones = $bits.count_ones() as usize;
                if out.remaining_len() >= $lanes {
                    let packed: [[u8; $w]; $lanes] = $step;
                    out.write_padded(&packed, ones);
                } else {
                    let mut m = $bits as u64;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        out.push($values[$g * $lanes + b]);
                    }
                }
            }
            pop
        }
    };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_8,
    width: 1,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |values, g, bits| {
        use std::arch::x86_64::_mm_shuffle_epi8;
        use crate::simd::x86::{load_m128i_u64, m128i_to_u8x1_8};
        let chunks = values.as_slice().as_flattened().as_chunks::<8>().0;
        let v = load_m128i_u64(&chunks[g]);
        let idx = load_m128i_u64(&SET_BITS[bits]);
        m128i_to_u8x1_8(_mm_shuffle_epi8(v, idx))
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_16,
    width: 2,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |values, g, bits| {
        use std::arch::x86_64::_mm_shuffle_epi8;
        use crate::simd::x86::{load_m128i, m128i_to_u8x16};
        let chunks = values.as_slice().as_flattened().as_chunks::<16>().0;
        let v = load_m128i(&chunks[g]);
        let idx = load_m128i(&COMPACT_LUT_8X16[bits]);
        let bytes = m128i_to_u8x16(_mm_shuffle_epi8(v, idx));
        let (lanes, _) = bytes.as_chunks::<2>();
        lanes.try_into().unwrap()
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_32,
    width: 4,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |values, g, bits| {
        use std::arch::x86_64::{_mm256_cvtepu8_epi32, _mm256_permutevar8x32_epi32};
        use crate::simd::x86::{load_m128i_u64, load_m256i, m256i_to_u8x4_8};
        let chunks = values.as_slice().as_flattened().as_chunks::<32>().0;
        let v = load_m256i(&chunks[g]);
        let idx = _mm256_cvtepu8_epi32(load_m128i_u64(&SET_BITS[bits]));
        m256i_to_u8x4_8(_mm256_permutevar8x32_epi32(v, idx))
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_64,
    width: 8,
    groups: 16,
    lanes: 4,
    mask: 0x0F,
    step: |values, g, bits| {
        use std::arch::x86_64::_mm256_permutevar8x32_epi32;
        use crate::simd::x86::{load_m256i, m256i_to_u8x8_4};
        let chunks = values.as_slice().as_flattened().as_chunks::<32>().0;
        let v = load_m256i(&chunks[g]);
        let lut_bytes: &[u8; 32] = Pod::as_pod_bytes(&COMPACT_LUT_4X64[bits].0)
            .try_into()
            .unwrap();
        let idx = load_m256i(lut_bytes);
        m256i_to_u8x8_4(_mm256_permutevar8x32_epi32(v, idx))
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "neon")]
    fn_name: compact_chunk64_neon_8,
    width: 1,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |values, g, bits| {
        use std::arch::aarch64::{vcombine_u8, vdup_n_u8, vqtbl1_u8};
        use crate::simd::neon::{load_u8x8, u8x8_to_u8x1_8};
        let chunks = values.as_slice().as_flattened().as_chunks::<8>().0;
        let v = vcombine_u8(load_u8x8(&chunks[g]), vdup_n_u8(0));
        let idx = load_u8x8(&SET_BITS[bits]);
        u8x8_to_u8x1_8(vqtbl1_u8(v, idx))
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "neon")]
    fn_name: compact_chunk64_neon_16,
    width: 2,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |values, g, bits| {
        use std::arch::aarch64::vqtbl1q_u8;
        use crate::simd::neon::{load_u8x16, u8x16_to_array};
        let chunks = values.as_slice().as_flattened().as_chunks::<16>().0;
        let v = load_u8x16(&chunks[g]);
        let idx = load_u8x16(&COMPACT_LUT_8X16[bits]);
        let bytes = u8x16_to_array(vqtbl1q_u8(v, idx));
        let (lanes, _) = bytes.as_chunks::<2>();
        lanes.try_into().unwrap()
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "neon")]
    fn_name: compact_chunk64_neon_32,
    width: 4,
    groups: 16,
    lanes: 4,
    mask: 0x0F,
    step: |values, g, bits| {
        use std::arch::aarch64::vqtbl1q_u8;
        use crate::simd::neon::{load_u8x16, u8x16_to_array};
        let chunks = values.as_slice().as_flattened().as_chunks::<16>().0;
        let v = load_u8x16(&chunks[g]);
        let idx = load_u8x16(&COMPACT_LUT_4X32.0[bits]);
        let bytes = u8x16_to_array(vqtbl1q_u8(v, idx));
        let (lanes, _) = bytes.as_chunks::<4>();
        lanes.try_into().unwrap()
    }
);

#[inline(never)]
fn compact_count_and_last(len: usize, mask_words: &[u64]) -> (usize, u64) {
    let n_words = len.div_ceil(64);
    assert!(mask_words.len() >= n_words);
    if len == 0 {
        return (0, 0);
    }
    let mut total = 0usize;
    let full_words = len / 64;
    for &w in &mask_words[..full_words] {
        total += w.count_ones() as usize;
    }
    let rem = len % 64;
    let last_word = if rem > 0 {
        let w = mask_words[full_words] & low_bits(rem as u32);
        total += w.count_ones() as usize;
        w
    } else {
        0
    };
    (total, last_word)
}

macro_rules! define_compact_unit {
    ($chunk_fn:ident, $blocks_fn:ident, $w:literal, $avx2:ident $(, $neon:ident)?) => {
        #[inline(always)]
        fn $chunk_fn<C: crate::dispatch::CpuToken>(
            values: &[[u8; $w]],
            mask_word: u64,
            out: &mut InitCursor<'_, [u8; $w]>,
            _token: C,
        ) -> usize {
            if mask_word == 0 {
                return 0;
            }
            if values.len() == 64 && mask_word == u64::MAX {
                out.write_slice(values);
                return 64;
            }
            if let Ok(block) = <&[[u8; $w]; 64]>::try_from(values)
                && mask_word.count_ones() > 8
            {
                let _ = block;
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if C::HAS_AVX2 {
                    // SAFETY: [cpu-feature] `C::HAS_AVX2` is sealed to tokens certifying AVX2.
                    #[expect(unsafe_code, reason = "AVX2 witness target_feature dispatch")]
                    return unsafe { $avx2(block, mask_word, out) };
                }
                $(
                    #[cfg(all(target_arch = "aarch64", not(miri)))]
                    {
                        // SAFETY: [cpu-feature] NEON is baseline on aarch64.
                        #[expect(unsafe_code, reason = "baseline NEON target_feature dispatch")]
                        return unsafe { $neon(block, mask_word, out) };
                    }
                )?
            }
            compact_chunk_scalar(values, mask_word, out)
        }

        #[inline(never)]
        fn $blocks_fn(
            values: &[[u8; $w]],
            mask_words: &[u64],
            last_word: u64,
            out: &mut InitCursor<'_, [u8; $w]>,
        ) -> usize {
            struct Runner<'a, 'b, 'c> {
                values: &'a [[u8; $w]],
                mask_words: &'a [u64],
                last_word: u64,
                out: &'b mut InitCursor<'c, [u8; $w]>,
            }
            impl crate::dispatch::KernelRunner for Runner<'_, '_, '_> {
                type Output = usize;

                #[inline(always)]
                fn run<C: crate::dispatch::CpuToken>(self, token: C) -> usize {
                    let mut written = 0usize;
                    let (blocks, tail) = self.values.as_chunks::<64>();
                    for (block, &w) in blocks.iter().zip(&self.mask_words[..blocks.len()]) {
                        if w == 0 {
                            continue;
                        }
                        written += $chunk_fn(block, w, self.out, token);
                    }
                    if !tail.is_empty() && self.last_word != 0 {
                        written += compact_chunk_scalar(tail, self.last_word, self.out);
                    }
                    written
                }
            }
            crate::dispatch_tiers!(
                Runner {
                    values,
                    mask_words,
                    last_word,
                    out,
                };
                when cfg!(not(miri)) => Avx2Popcnt,
                Baseline
            )
        }
    };
}

define_compact_unit!(
    compact_chunk_w1,
    compact_blocks_w1,
    1,
    compact_chunk64_avx2_8,
    compact_chunk64_neon_8
);
define_compact_unit!(
    compact_chunk_w2,
    compact_blocks_w2,
    2,
    compact_chunk64_avx2_16,
    compact_chunk64_neon_16
);
define_compact_unit!(
    compact_chunk_w4,
    compact_blocks_w4,
    4,
    compact_chunk64_avx2_32,
    compact_chunk64_neon_32
);
define_compact_unit!(
    compact_chunk_w8,
    compact_blocks_w8,
    8,
    compact_chunk64_avx2_64
);

mod sealed {
    use crate::buffers::InitCursor;

    pub trait Sealed: Sized {
        #[expect(
            private_interfaces,
            reason = "Sealed is crate-private; InitCursor stays pub(crate)"
        )]
        fn compact_chunk_cursor<C: crate::dispatch::CpuToken>(
            values: &[Self],
            mask_word: u64,
            out: &mut InitCursor<'_, Self>,
            token: C,
        ) -> usize;
    }
}

/// Primitive types supporting register-resident SIMD compress-store compaction.
pub trait CompactPrimitive: Pod + sealed::Sealed {
    /// Appends every element of `values` whose bit in `mask_words` is set into
    /// `out`.
    ///
    /// # Panics
    ///
    /// Panics if `mask_words.len() < values.len().div_ceil(64)`.
    fn compact_by_mask(values: &[Self], mask_words: &[u64], out: &mut Vec<Self>);
}

macro_rules! impl_compact_primitive {
    ($t:ty, $w:literal, $chunk_fn:ident, $blocks_fn:ident) => {
        impl sealed::Sealed for $t {
            #[inline(always)]
            #[expect(
                private_interfaces,
                reason = "Sealed is crate-private; InitCursor stays pub(crate)"
            )]
            fn compact_chunk_cursor<C: crate::dispatch::CpuToken>(
                values: &[Self],
                mask_word: u64,
                out: &mut InitCursor<'_, Self>,
                token: C,
            ) -> usize {
                const { assert!(size_of::<$t>() == $w) };
                let ones = mask_word.count_ones() as usize;
                assert!(
                    values.len() <= 64
                        && (values.len() == 64 || (mask_word >> values.len()) == 0)
                        && out.remaining_len() >= ones
                );
                let src = Pod::as_pod_bytes(values).as_chunks::<$w>().0;
                out.as_pod_bytes_cursor(|bytes| {
                    bytes.write_unaligned_pod::<[u8; $w], _>(|dst| {
                        $chunk_fn(src, mask_word, dst, token)
                    })
                })
            }
        }

        impl CompactPrimitive for $t {
            #[inline]
            fn compact_by_mask(values: &[Self], mask_words: &[u64], out: &mut Vec<Self>) {
                const { assert!(size_of::<$t>() == $w) };
                let (total, last_word) = compact_count_and_last(values.len(), mask_words);
                if total == 0 {
                    return;
                }
                let src = Pod::as_pod_bytes(values).as_chunks::<$w>().0;
                // Reserve 8 extra slack slots so wide SIMD stores run on every
                // group including the last without writing out of bounds.
                extend_spare(out, total + 8, |cursor| {
                    let written = cursor.as_pod_bytes_cursor(|bytes| {
                        bytes.write_unaligned_pod::<[u8; $w], _>(|dst| {
                            $blocks_fn(src, mask_words, last_word, dst)
                        })
                    });
                    debug_assert_eq!(written, total);
                });
            }
        }
    };
}

impl_compact_primitive!(i8, 1, compact_chunk_w1, compact_blocks_w1);
impl_compact_primitive!(u8, 1, compact_chunk_w1, compact_blocks_w1);
impl_compact_primitive!(i16, 2, compact_chunk_w2, compact_blocks_w2);
impl_compact_primitive!(u16, 2, compact_chunk_w2, compact_blocks_w2);
impl_compact_primitive!(i32, 4, compact_chunk_w4, compact_blocks_w4);
impl_compact_primitive!(u32, 4, compact_chunk_w4, compact_blocks_w4);
impl_compact_primitive!(f32, 4, compact_chunk_w4, compact_blocks_w4);
impl_compact_primitive!(i64, 8, compact_chunk_w8, compact_blocks_w8);
impl_compact_primitive!(u64, 8, compact_chunk_w8, compact_blocks_w8);
impl_compact_primitive!(f64, 8, compact_chunk_w8, compact_blocks_w8);

/// Compacts `values` selected by `mask_words` into `out` using SIMD
/// compress-store when available.
#[inline]
pub fn compact_by_mask<T: CompactPrimitive>(values: &[T], mask_words: &[u64], out: &mut Vec<T>) {
    T::compact_by_mask(values, mask_words, out);
}

#[cfg(test)]
pub(crate) mod tests {
    use rand::prelude::*;

    use super::*;
    use crate::buffers::extend_with;
    use crate::test_sizes::{StdRng, or_miri};

    /// Validity bits whose 64-row words, from bit `shift` on, have random
    /// numbers of valid rows around the boundaries between the kernels.
    pub(crate) fn mixed_validity(rng: &mut impl Rng, n: usize, shift: usize) -> Vec<bool> {
        let mut valid = vec![false; n];
        for word in valid[shift.min(n)..].chunks_mut(64) {
            let len = word.len();
            let ones = match rng.random_range(0..8) {
                0 => 0,
                1 => len,
                2 => (SPARSE_WORD as usize).min(len),
                3 => (SPARSE_WORD as usize + 1).min(len),
                4 => len.saturating_sub(1),
                5 => rng.random_range(0..=len),
                _ => {
                    let density = [0.05, 0.25, 0.5, 0.75, 0.9, 0.97][rng.random_range(0..6)];
                    (0..len).filter(|_| rng.random_bool(density)).count()
                }
            };
            word[..ones].fill(true);
            word.shuffle(rng);
        }
        for v in &mut valid[..shift.min(n)] {
            *v = rng.random_bool(0.5);
        }
        valid
    }

    pub(crate) fn bitmap(values: &[bool]) -> par1_ir::bitmap::BitBuilder {
        let mut bits = par1_ir::bitmap::BitBuilder::new(values.len());
        bits.append_slice(values);
        bits
    }

    fn check_compaction<const N: usize>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(400, 2) {
            let n = rng.random_range(or_miri(0..400, 130..200));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<[u8; N]> = (0..n).map(|_| rng.random()).collect();
            let bits = bitmap(&valid);
            let nulls = BitSlice::try_new(bits.as_slice(), 0, n).unwrap();
            let offset = if rng.random_bool(0.5) {
                shift.min(n)
            } else {
                rng.random_range(0..=n)
            };
            let len = rng.random_range(0..=n - offset);
            let expected: Vec<[u8; N]> = (offset..offset + len)
                .filter(|&i| valid[i])
                .map(|i| values[i])
                .collect();

            let mut got = Vec::with_capacity(1 + expected.len());
            got.push([7u8; N]);
            let capacity = got.capacity();
            compact_into(
                &values[offset..offset + len],
                Some(nulls.window(offset, len).unwrap()),
                &mut got,
                |v| v,
            );
            assert_eq!(got.capacity(), capacity);
            assert_eq!(got[0], [7u8; N]);
            assert_eq!(&got[1..], expected);
        }
    }

    #[test]
    fn compaction_matches_reference() {
        check_compaction::<1>(1);
        check_compaction::<2>(2);
        check_compaction::<4>(4);
        check_compaction::<8>(8);
        check_compaction::<9>(9);
        check_compaction::<12>(12);
        check_compaction::<16>(16);
        check_compaction::<32>(32);
    }

    #[test]
    fn compaction_converts() {
        let values: Vec<i64> = (0..200).collect();
        let bits = bitmap(&(0..200).map(|i| i % 3 != 0).collect::<Vec<_>>());
        let nulls = BitSlice::try_new(bits.as_slice(), 0, 200).unwrap();
        let expected: Vec<i32> = (1i32..150).filter(|i| i % 3 != 0).collect();

        let mut got = Vec::new();
        compact_into(
            &values[1..150],
            Some(nulls.window(1, 149).unwrap()),
            &mut got,
            |v| v as i32,
        );
        assert_eq!(got, expected);

        let mut unmasked = Vec::new();
        compact_into(&values[1..150], None, &mut unmasked, |v| v as i32);
        assert_eq!(unmasked, (1i32..150).collect::<Vec<_>>());
    }

    fn check_compaction_copy<const N: usize>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(200, 2) {
            let n = rng.random_range(or_miri(0..400, 65..135));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<[u8; N]> = (0..n).map(|_| rng.random()).collect();
            let bits = bitmap(&valid);
            let offset = if rng.random_bool(0.5) {
                shift.min(n)
            } else {
                rng.random_range(0..=n)
            };
            let len = rng.random_range(0..=n - offset);
            let expected: Vec<[u8; N]> = (offset..offset + len)
                .filter(|&i| valid[i])
                .map(|i| values[i])
                .collect();

            let chunks = BitChunks::new(bits.as_slice(), offset, len);
            let mut got = Vec::with_capacity(1 + expected.len());
            got.push([9u8; N]);
            let cap = got.capacity();
            compact_copy_into(&values[offset..offset + len], &chunks, &mut got);
            assert_eq!(got.capacity(), cap);
            assert_eq!(got[0], [9u8; N]);
            assert_eq!(&got[1..], expected);
        }

        let offsets: &[usize] = or_miri(&[0, 1, 7, 15, 31, 63], &[0, 7, 63]);
        for &offset in offsets {
            let span = or_miri(220usize, 130usize);
            let total = offset + span;
            let mut valid = vec![false; total];
            if cfg!(miri) {
                valid[offset + 5..offset + 70].fill(true);
                valid[offset + 80..offset + 125].fill(true);
                valid[offset + 75] = true;
            } else {
                valid[offset + 10..offset + 90].fill(true);
                valid[offset + 120..offset + 210].fill(true);
                valid[offset + 100] = true;
            }
            let values: Vec<[u8; N]> = (0..total).map(|i| [(i & 0xFF) as u8; N]).collect();
            let bits = bitmap(&valid);
            let len = total - offset;
            let chunks = BitChunks::new(bits.as_slice(), offset, len);
            let expected: Vec<[u8; N]> = (offset..total)
                .filter(|&i| valid[i])
                .map(|i| values[i])
                .collect();
            let mut got = Vec::new();
            compact_copy_into(&values[offset..total], &chunks, &mut got);
            assert_eq!(got, expected, "N={N} offset={offset}");
        }
    }

    #[test]
    fn compaction_copy_matches_reference() {
        check_compaction_copy::<1>(101);
        check_compaction_copy::<2>(102);
        check_compaction_copy::<4>(104);
        check_compaction_copy::<8>(108);
        check_compaction_copy::<9>(109);
        check_compaction_copy::<12>(112);
        check_compaction_copy::<16>(116);
        check_compaction_copy::<32>(132);
    }

    #[test]
    fn compact_mask_copy_reuses_known_count_and_covers_boundaries() {
        let mut rng = StdRng::seed_from_u64(204);
        for offset in [0usize, 1, 7, 63] {
            for len in [0usize, 1, 63, 64, 65, 128] {
                let valid = mixed_validity(&mut rng, offset + len, offset);
                let bits = bitmap(&valid);
                let values: Vec<u64> = (0..len as u64).collect();
                let expected: Vec<u64> = (0..len)
                    .filter(|&i| valid[offset + i])
                    .map(|i| i as u64)
                    .collect();
                let mask = BitSlice::try_new(bits.as_slice(), offset, len)
                    .unwrap()
                    .verify();
                assert_eq!(mask.known_valid_count(), Some(expected.len()));
                let mut out = Vec::with_capacity(expected.len());
                let cap = out.capacity();
                compact_mask_copy_into(&values, mask, &mut out);
                assert_eq!(out.capacity(), cap);
                assert_eq!(out, expected, "offset={offset} len={len}");
            }
        }
    }

    #[test]
    fn simd_compact_by_mask_differential() {
        fn check_compact<T: CompactPrimitive + PartialEq + std::fmt::Debug>(
            values: &[T],
            to_bits: impl Fn(T) -> u64,
            label: &str,
        ) {
            let mut rng = StdRng::seed_from_u64(0xC099_AC70);
            let lens: &[usize] = or_miri(
                &[0, 1, 7, 8, 15, 16, 63, 64, 65, 128, 129, 257],
                &[0, 1, 15, 64, 65],
            );
            for &len in lens {
                let slice = &values[..len];
                let nw = len.div_ceil(64);
                let masks: [Vec<u64>; 5] = [
                    vec![0u64; nw],
                    vec![u64::MAX; nw],
                    vec![0x5555_5555_5555_5555; nw],
                    vec![0x8000_0001_0001_0003; nw],
                    (0..nw).map(|_| rng.random::<u64>()).collect(),
                ];
                for mask in &masks {
                    let mut got = Vec::new();
                    compact_by_mask(slice, mask, &mut got);
                    let mut exp = Vec::new();
                    for (i, &v) in slice.iter().enumerate() {
                        if (mask[i / 64] >> (i % 64)) & 1 != 0 {
                            exp.push(v);
                        }
                    }
                    assert_eq!(got.len(), exp.len(), "{label} len={len}");
                    for (g, e) in got.iter().zip(exp.iter()) {
                        assert_eq!(to_bits(*g), to_bits(*e), "{label} bit-exact len={len}");
                    }
                }
                if len >= 64 {
                    let blk = &slice[..64];
                    for &w in &[0u64, 1, u64::MAX, 0xAAAA_5555_F0F0_0F0F, rng.random()] {
                        let pop = w.count_ones() as usize;
                        let mut exact: Vec<T> = Vec::with_capacity(pop);
                        struct Runner<'a, 'b, 'c, U> {
                            values: &'a [U],
                            mask: u64,
                            out: &'b mut InitCursor<'c, U>,
                        }
                        impl<U: CompactPrimitive> crate::dispatch::KernelRunner for Runner<'_, '_, '_, U> {
                            type Output = usize;
                            fn run<C: crate::dispatch::CpuToken>(self, token: C) -> usize {
                                compact_word_cursor(self.values, self.mask, self.out, token)
                            }
                        }
                        let wrote = extend_with(&mut exact, pop, |out| {
                            crate::dispatch_tiers!(
                                Runner {
                                    values: blk,
                                    mask: w,
                                    out,
                                };
                                when cfg!(not(miri)) => Avx2Popcnt,
                                Baseline
                            )
                        });
                        assert_eq!(wrote, pop);
                        let exp: Vec<u64> = blk
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| (w >> i) & 1 != 0)
                            .map(|(_, &v)| to_bits(v))
                            .collect();
                        let got_bits: Vec<u64> = exact.iter().map(|&v| to_bits(v)).collect();
                        assert_eq!(got_bits, exp, "{label} zero-slack w={w:#x}");
                    }
                }
            }
        }

        let mut rng = StdRng::seed_from_u64(0xC099_1234);
        let count = or_miri(260usize, 70usize);
        let v_u8: Vec<u8> = (0..count).map(|_| rng.random()).collect();
        let v_u16: Vec<u16> = (0..count).map(|_| rng.random()).collect();
        let v_f32: Vec<f32> = (0..count)
            .map(|i| {
                if i % 9 == 0 {
                    f32::from_bits(0x7FC0_0000 | (i as u32))
                } else if i % 9 == 1 {
                    -0.0
                } else {
                    rng.random_range(-100.0..100.0)
                }
            })
            .collect();
        let v_f64: Vec<f64> = (0..count)
            .map(|i| {
                if i % 9 == 0 {
                    f64::from_bits(0x7FF8_0000_0000_0000 | (i as u64))
                } else if i % 9 == 1 {
                    -0.0
                } else {
                    rng.random_range(-100.0..100.0)
                }
            })
            .collect();

        check_compact(&v_u8, |v| v as u64, "u8");
        check_compact(&v_u16, |v| v as u64, "u16");
        check_compact(&v_f32, |v| v.to_bits() as u64, "f32");
        check_compact(&v_f64, |v| v.to_bits(), "f64");
        if !cfg!(miri) {
            let v_i8: Vec<i8> = (0..count).map(|_| rng.random()).collect();
            let v_i16: Vec<i16> = (0..count).map(|_| rng.random()).collect();
            let v_i32: Vec<i32> = (0..count).map(|_| rng.random()).collect();
            let v_u32: Vec<u32> = (0..count).map(|_| rng.random()).collect();
            let v_i64: Vec<i64> = (0..count).map(|_| rng.random()).collect();
            let v_u64: Vec<u64> = (0..count).map(|_| rng.random()).collect();
            check_compact(&v_i8, |v| v as u8 as u64, "i8");
            check_compact(&v_i16, |v| v as u16 as u64, "i16");
            check_compact(&v_i32, |v| v as u32 as u64, "i32");
            check_compact(&v_u32, |v| v as u64, "u32");
            check_compact(&v_i64, |v| v as u64, "i64");
            check_compact(&v_u64, |v| v, "u64");
        }
    }

    #[test]
    fn compact_chunk_with_matches_scalar() {
        struct Compact64<'a, 'b, 'c, T> {
            values: &'a [T; 64],
            mask: u64,
            out: &'b mut InitCursor<'c, T>,
        }
        impl<T: CompactPrimitive> crate::dispatch::KernelRunner for Compact64<'_, '_, '_, T> {
            type Output = usize;

            #[inline(always)]
            fn run<C: crate::dispatch::CpuToken>(self, token: C) -> usize {
                compact_word_cursor(self.values, self.mask, self.out, token)
            }
        }
        let values: [u32; 64] = std::array::from_fn(|i| (i as u32) * 13 + 7);
        for mask in [
            0u64,
            1,
            0x0101_0101_0101_0101,
            0xAAAA_5555_F0F0_0F0F,
            u64::MAX,
        ] {
            let pop = mask.count_ones() as usize;
            let mut out: Vec<u32> = Vec::with_capacity(pop);
            let wrote = extend_with(&mut out, pop, |cursor| {
                crate::dispatch_tiers!(
                    Compact64 {
                        values: &values,
                        mask,
                        out: cursor,
                    };
                    when cfg!(not(miri)) => Avx2Popcnt,
                    Baseline
                )
            });
            assert_eq!(wrote, pop);
            let expected: Vec<u32> = (0..64)
                .filter(|&i| (mask >> i) & 1 != 0)
                .map(|i| values[i])
                .collect();
            assert_eq!(out, expected, "mask={mask:#x}");
        }
    }
}
