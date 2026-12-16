//! Validity bitmap runs and branchless compaction kernels.

use par1_ir::Mask;
use par1_ir::bit::BitChunks;
pub use par1_ir::bit::Runs;
pub use par1_ir::mask::{prefix_with_values, valid_runs};

/// Appends `map(v)` for each valid value `v` of `values` to `out`, in order.
///
/// When `mask` is present, its row `i` selects `values[i]`; otherwise every
/// value is mapped.
///
/// # Panics
///
/// Panics if the mask length differs from the number of values or its valid
/// count does not match the bits.
#[inline]
pub fn compact_into<T: Copy, O: Copy>(
    values: &[T],
    mask: Option<Mask<'_>>,
    out: &mut Vec<O>,
    map: impl Fn(T) -> O,
) {
    match mask {
        Some(mask) => {
            assert_eq!(mask.len(), values.len(), "selection length mismatch");
            let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
            let valid = mask.valid_count();
            out.reserve(valid);
            let dst = out.spare_capacity_mut().as_mut_ptr().cast::<O>();
            // SAFETY: `chunks` covers `values`, and the reserve makes `dst`
            // writable for `valid` slots; `compact` panics if `valid` is smaller
            // than the set-bit count, and the assertion below catches the
            // reverse before `set_len`.
            let written = unsafe { compact::<T, O, false>(&chunks, valid, values, dst, map) };
            assert_eq!(written, valid, "valid count larger than set bits");
            // SAFETY: `compact` initialized the `valid` values after the length.
            unsafe { out.set_len(out.len() + valid) };
        }
        None => {
            out.reserve(values.len());
            let dst = out.spare_capacity_mut().as_mut_ptr().cast::<O>();
            for (i, &v) in values.iter().enumerate() {
                // SAFETY: the reserve makes `dst` writable for `values.len()` values
                unsafe { dst.add(i).write(map(v)) };
            }
            // SAFETY: the loop initialized `values.len()` values after the length
            unsafe { out.set_len(out.len() + values.len()) };
        }
    }
}

/// Compacts the 64 `u32` lanes of `src` selected by `w` into `dst` (which must
/// hold at least 64 writable `u32` slots to accommodate SIMD overshoot) and
/// returns the number of lanes written.
#[inline]
pub(crate) fn compact_u32_word(w: u64, src: &[u32; 64], dst: &mut [u32]) -> usize {
    debug_assert!(dst.len() >= 64);
    #[cfg(target_arch = "x86_64")]
    if allow_simd() && avx2::available() {
        // SAFETY: `dst` has at least 64 writable `u32` slots, `size_of::<u32>() == 4`,
        // and `avx2::available()` confirmed AVX2 + POPCNT.
        return unsafe { avx2::compact_word(w, src, dst.as_mut_ptr()) };
    }
    // SAFETY: `dst` has at least 64 writable `u32` slots, and the identity
    // mapping preserves the representation of `u32`.
    unsafe { compact_word::<u32, u32, true>(w, src, dst.as_mut_ptr(), &|v| v) }
}

/// Appends the values selected by `mask` in order, without converting them.
/// The mask must have one bit per value in `values`.
#[inline]
pub fn compact_copy_into<T: Copy + 'static>(values: &[T], mask: &BitChunks<'_>, out: &mut Vec<T>) {
    assert_eq!(values.len(), mask.chunk_len() * 64 + mask.remainder_len());
    let selected = count_set_bits(mask);
    out.reserve(selected);
    let spare = out.spare_capacity_mut();
    let writable = spare.len();
    let dst = spare.as_mut_ptr();
    let written = if crate::dict::gather::is_erased_pod::<T>()
        && align_of::<T>() == size_of::<T>()
        && matches!(size_of::<T>(), 1 | 2 | 4 | 8 | 16)
    {
        // SAFETY: `is_erased_pod::<T>()` guarantees padding-free layout,
        // `align == size` matches the target unsigned integer, and `dst` has
        // `writable >= selected` disjoint slots.
        unsafe {
            compact_copy_width(
                size_of::<T>(),
                values.as_ptr().cast::<u8>(),
                values.len(),
                mask,
                writable,
                dst.cast::<u8>(),
            )
        }
    } else {
        // SAFETY: `mask` covers `values` with `selected <= writable` set bits.
        unsafe { compact::<T, T, true>(mask, writable, values, dst.cast::<T>(), |v| v) }
    };
    debug_assert_eq!(written, selected);
    // SAFETY: `compact` initialized the `written` values after the length.
    unsafe { out.set_len(out.len() + written) };
}

/// Compacts `len` tightly packed elements of byte width `width` (`1`, `2`, `4`,
/// `8`, or `16`) selected by `mask` from `src` into `dst`, returning the number
/// of elements written.
///
/// # Safety
///
/// - `width` must be one of `1`, `2`, `4`, `8`, or `16`.
/// - `src` and `dst` must be non-overlapping and aligned to `width`.
/// - `src` must be valid for reads of `len * width` initialized bytes and match
///   the logical bit length of `mask`.
/// - `dst` must be valid for writes of `writable * width` bytes, where
///   `writable` is at least the number of set bits in `mask`.
#[inline(never)]
pub unsafe fn compact_copy_width(
    width: usize,
    src: *const u8,
    len: usize,
    mask: &BitChunks<'_>,
    writable: usize,
    dst: *mut u8,
) -> usize {
    // SAFETY: caller verified `src` and `dst` are aligned to `width`, disjoint,
    // cover `len` / `writable` initialized/writable slots, and `width` is in `{1,2,4,8,16}`.
    unsafe {
        match width {
            1 => compact::<u8, u8, true>(
                mask,
                writable,
                std::slice::from_raw_parts(src, len),
                dst,
                |v| v,
            ),
            2 => compact::<u16, u16, true>(
                mask,
                writable,
                std::slice::from_raw_parts(src.cast(), len),
                dst.cast(),
                |v| v,
            ),
            4 => compact::<u32, u32, true>(
                mask,
                writable,
                std::slice::from_raw_parts(src.cast(), len),
                dst.cast(),
                |v| v,
            ),
            8 => compact::<u64, u64, true>(
                mask,
                writable,
                std::slice::from_raw_parts(src.cast(), len),
                dst.cast(),
                |v| v,
            ),
            16 => compact::<u128, u128, true>(
                mask,
                writable,
                std::slice::from_raw_parts(src.cast(), len),
                dst.cast(),
                |v| v,
            ),
            _ => unreachable!("unsupported compact width {width}"),
        }
    }
}

/// Compresses the bits of `src` at positions where `mask` is `1` into the low
/// `mask.count_ones()` bits of the result using a portable three-way
/// smallest-loop algorithm: deletes `0`-bits of `mask` when near-full,
/// otherwise iterates whichever of `src & mask` or `mask & !src` has fewer set
/// bits.
#[inline(always)]
pub fn pext_u64_portable(src: u64, mask: u64) -> u64 {
    let sv = src & mask;
    if sv == 0 {
        return 0;
    }
    let ones = mask.count_ones();
    let all = if ones == 64 {
        u64::MAX
    } else {
        (1u64 << ones) - 1
    };
    if sv == mask {
        return all;
    }
    let zeros_in_mask = 64 - ones;
    let sv_ones = sv.count_ones();
    let sv_zeros = ones - sv_ones;
    if zeros_in_mask <= sv_ones && zeros_in_mask <= sv_zeros {
        pext_u64_delete_zeros(src, mask)
    } else if sv_ones <= sv_zeros {
        pext_u64_loop(sv, mask)
    } else {
        all & !pext_u64_loop(mask & !src, mask)
    }
}

/// Compresses the bits of `src` at positions where `mask` is `1` into the low
/// `mask.count_ones()` bits of the result, using BMI2 `_pext_u64` on `x86_64`
/// CPUs with fast BMI2 and [`pext_u64_portable`] elsewhere.
#[inline(always)]
pub fn pext_u64(src: u64, mask: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_fast_bmi2() {
        // SAFETY: `has_fast_bmi2()` verified BMI2 support.
        return unsafe { pext_u64_bmi2(src, mask) };
    }
    pext_u64_portable(src, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn pext_u64_bmi2(src: u64, mask: u64) -> u64 {
    std::arch::x86_64::_pext_u64(src, mask)
}

#[inline(always)]
fn pext_u64_delete_zeros(mut out: u64, mask: u64) -> u64 {
    let mut zeros = !mask;
    let mut removed = 0u32;
    while zeros != 0 {
        let k = zeros.trailing_zeros() - removed;
        zeros &= zeros - 1;
        let lo = (1u64 << k) - 1;
        out = (out & lo) | ((out >> 1) & !lo);
        removed += 1;
    }
    out
}

#[inline(always)]
fn pext_u64_loop(mut active: u64, mask: u64) -> u64 {
    let mut out = 0u64;
    while active != 0 {
        let tz = active.trailing_zeros();
        let dense_idx = (mask & ((1u64 << tz) - 1)).count_ones();
        out |= 1u64 << dense_idx;
        active &= active - 1;
    }
    out
}

pub(crate) fn count_set_bits(chunks: &BitChunks<'_>) -> usize {
    let words = chunks
        .iter()
        .map(|w| w.count_ones() as usize)
        .sum::<usize>();
    words + chunks.remainder_bits().count_ones() as usize
}
/// For each byte value, the positions of its set bits in ascending order,
/// one per byte from the low byte, and zero after them.
static SET_BITS: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut b = 0;
    while b < 256 {
        let (mut packed, mut k, mut bit) = (0u64, 0, 0);
        while bit < 8 {
            if b & (1 << bit) != 0 {
                packed |= bit << (8 * k);
                k += 1;
            }
            bit += 1;
        }
        table[b] = packed;
        b += 1;
    }
    table
};

/// Words with at most this many valid rows are compacted one valid row at a
/// time; denser ones one byte of the word at a time.
pub(crate) const SPARSE_WORD: u32 = 16;

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
thread_local! {
    /// Whether to use the portable kernels on this test thread.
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

/// Writes `f(v)` to `dst`, in order, for each value `v` of `src` whose bit in
/// `chunks` is set, and returns the number written. May also write values
/// beyond that count, but only within `writable` slots.
///
/// # Safety
///
/// `chunks` has one bit per value of `src`, and `dst` is writable, unaligned,
/// for `writable` values without overlapping `src`. With `COPY`, the bytes of
/// `f(v)` are those of `v`. If `writable` is smaller than the number of set
/// bits, this function panics before writing out of bounds.
#[inline]
pub(crate) unsafe fn compact<T: Copy, O: Copy, const COPY: bool>(
    chunks: &BitChunks<'_>,
    writable: usize,
    src: &[T],
    dst: *mut O,
    f: impl Fn(T) -> O,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if COPY
        && size_of::<T>() == size_of::<O>()
        && matches!(size_of::<T>(), 4 | 8)
        && allow_simd()
        && avx2::available()
    {
        // SAFETY: the CPU has the features, `size_of::<T>()` is 4 or 8, and
        // with `COPY` the bytes of `f(v)` match those of `v`; `compact4`/
        // `compact8` use unaligned byte-array loads/stores.
        return unsafe {
            match size_of::<T>() {
                4 => avx2::compact4(
                    chunks,
                    writable,
                    std::slice::from_raw_parts(src.as_ptr().cast::<[u8; 4]>(), src.len()),
                    dst.cast::<[u8; 4]>(),
                ),
                _ => avx2::compact8(
                    chunks,
                    writable,
                    std::slice::from_raw_parts(src.as_ptr().cast::<[u8; 8]>(), src.len()),
                    dst.cast::<[u8; 8]>(),
                ),
            }
        };
    }

    let (words, tail) = src.as_chunks::<64>();
    let mut k = 0;

    for (w, rows) in chunks.iter().zip(words) {
        k += if writable - k >= 64 {
            // SAFETY: `dst` has at least 64 writable values after `k`, and
            // `COPY` holds as the caller guarantees
            unsafe { compact_word::<T, O, COPY>(w, rows, dst.add(k), &f) }
        } else {
            // The `k + 64 <= writable` branch covers the bits of `w`; this one
            // checks the count, so that a `writable` smaller than the set bits
            // panics rather than writing past `dst`
            assert!(
                k + w.count_ones() as usize <= writable,
                "valid count smaller than set bits"
            );
            // SAFETY: `k` counts the set bits before `w`, and the check above
            // makes `k` plus those of `w` at most `writable`
            unsafe { compact_exact(w, rows, dst.add(k), &f) }
        };
    }

    let w = chunks.remainder_bits();
    assert!(
        k + w.count_ones() as usize <= writable,
        "valid count smaller than set bits"
    );
    // SAFETY: as above, for the last bits
    k + unsafe { compact_exact(w, tail, dst.add(k), &f) }
}

/// Writes `f(v)` to `dst`, in order, for each value `v` of `rows` whose bit
/// is set in `w`, and nothing else, and returns how many it wrote.
///
/// # Safety
///
/// `dst` is writable, unaligned, for `w.count_ones()` values.
#[inline(always)]
unsafe fn compact_exact<T: Copy, O: Copy>(
    w: u64,
    rows: &[T],
    dst: *mut O,
    f: &impl Fn(T) -> O,
) -> usize {
    let (mut m, mut k) = (w, 0);
    while m != 0 {
        let j = m.trailing_zeros() as usize;
        // SAFETY: `k` counts the set bits of `w` below `m`'s lowest
        unsafe { dst.add(k).write_unaligned(f(rows[j])) };
        k += 1;
        m &= m - 1;
    }
    k
}

/// Writes `f(v)` for each value `v` of `rows` whose bit is set in `w` to
/// `dst` in order, and returns how many it wrote. It may also write values
/// past those, but no more than 64 values in all.
///
/// # Safety
///
/// `dst` is writable, unaligned, for 64 values. With `COPY`, the bytes of
/// `f(v)` are those of `v`.
#[inline(always)]
unsafe fn compact_word<T: Copy, O: Copy, const COPY: bool>(
    w: u64,
    rows: &[T; 64],
    dst: *mut O,
    f: &impl Fn(T) -> O,
) -> usize {
    if w == u64::MAX {
        for (j, &v) in rows.iter().enumerate() {
            // SAFETY: `j < 64`
            unsafe { dst.add(j).write_unaligned(f(v)) };
        }
        return 64;
    }

    let n = w.count_ones();
    if n <= SPARSE_WORD {
        // SAFETY: `n <= 64`
        return unsafe { compact_exact(w, rows, dst, f) };
    }

    // For 16-byte descriptors (e.g. Utf8View) with few contiguous runs, copy
    // runs directly instead of 64 table-indexed moves.
    if COPY && size_of::<T>() == 16 && size_of::<O>() == 16 && (w & !(w << 1)).count_ones() <= 8 {
        let mut m = w;
        let mut k = 0;
        while m != 0 {
            let start = m.trailing_zeros() as usize;
            let shifted = m >> start;
            let run = shifted.trailing_ones() as usize;
            // SAFETY: `start + run <= 64`, `k + run <= 64`, `COPY` guarantees
            // `f(v)` has the same bytes as `v` and `rows`/`dst` do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rows.as_ptr().add(start).cast::<u8>(),
                    dst.add(k).cast::<u8>(),
                    run * 16,
                );
            }
            k += run;
            if start + run >= 64 {
                break;
            }
            m = (shifted >> run) << (start + run);
        }
        return k;
    }

    // A shuffle per 4 values beats the table below for 4-byte values, but
    // not for 8-byte ones
    #[cfg(target_arch = "aarch64")]
    if COPY && size_of::<T>() == 4 && size_of::<O>() == 4 && allow_simd() {
        // SAFETY: `rows` and the 64 values at `dst` are 256 bytes, and the
        // bytes of `f(v)` are those of `v`
        return unsafe { neon::compact_word_4(w, rows.as_ptr().cast(), dst.cast()) };
    }

    // Each byte writes 8 values, the selected ones first, which the next byte
    // overwrites from the end of the selected ones on.
    let mut k = 0;
    for (&b, eight) in w.to_le_bytes().iter().zip(rows.as_chunks::<8>().0) {
        let at = SET_BITS[b as usize];
        for j in 0..8 {
            let i = (at >> (8 * j)) as usize & 7;
            // SAFETY: `k` is at most the position of `eight[0]` in `rows`
            unsafe { dst.add(k + j).write_unaligned(f(eight[i])) };
        }
        k += b.count_ones() as usize;
    }

    n as usize
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};

    /// One `tbl` index vector per row of a table.
    #[repr(C, align(16))]
    struct Shuffles([[u8; 16]; 16]);

    /// For each 4-bit mask, the byte indices that move the 4-byte lanes it
    /// selects to the front of a vector, in order.
    static LANES: Shuffles = {
        let mut table = [[0u8; 16]; 16];
        let mut m = 0;
        while m < 16 {
            let (mut k, mut lane) = (0, 0);
            while lane < 4 {
                if m & (1 << lane) != 0 {
                    let mut b = 0;
                    while b < 4 {
                        table[m][4 * k + b] = (4 * lane + b) as u8;
                        b += 1;
                    }
                    k += 1;
                }
                lane += 1;
            }
            m += 1;
        }
        Shuffles(table)
    };

    /// The number of set bits of each 4-bit value, as 4-bit fields.
    const NIBBLE_ONES: u64 = 0x4332_3221_3221_2110;

    /// Copies the 4-byte values at `src` whose bit is set in `w` to `dst` in
    /// order, and returns how many it copied. It may also write bytes past
    /// those, but no more than 256 bytes in all.
    ///
    /// # Safety
    ///
    /// `src` is readable and `dst` writable for 256 bytes.
    #[inline(always)]
    pub(super) unsafe fn compact_word_4(w: u64, src: *const u8, dst: *mut u8) -> usize {
        let mut k = 0;
        for i in 0..16 {
            let m = (w >> (4 * i)) as usize & 15;
            // SAFETY: NEON is part of the aarch64 baseline; the 16 bytes read
            // are values `4 * i..4 * i + 4`, and the 16 written start at value
            // `k <= 4 * i`, so both lie within the 256 bytes
            unsafe {
                let v = vld1q_u8(src.add(16 * i));
                let lanes = vld1q_u8(LANES.0[m].as_ptr());
                vst1q_u8(dst.add(4 * k), vqtbl1q_u8(v, lanes));
            }
            k += (NIBBLE_ONES >> (4 * m)) as usize & 15;
        }
        k
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm_loadl_epi64, _mm256_cvtepu8_epi32, _mm256_permutevar8x32_epi32,
    };

    use par1_ir::bit::BitChunks;

    use super::{SET_BITS, SPARSE_WORD, compact_exact};

    /// A `vpermd` index vector.
    #[repr(C, align(32))]
    struct Lane([u32; 8]);

    /// One index vector per row of a table.
    struct Lanes<const N: usize>([Lane; N]);

    /// For each mask of `values` values of `4 * width` bytes, the 4-byte
    /// lanes that move the values it selects to the front, in order.
    const fn lanes<const N: usize>(width: usize) -> Lanes<N> {
        let mut table = [const { Lane([0; 8]) }; N];
        let mut m = 0;
        while m < N {
            let (mut k, mut value) = (0, 0);
            while value < 8 / width {
                if m & (1 << value) != 0 {
                    let mut j = 0;
                    while j < width {
                        table[m].0[width * k + j] = (width * value + j) as u32;
                        j += 1;
                    }
                    k += 1;
                }
                value += 1;
            }
            m += 1;
        }
        Lanes(table)
    }

    static LANES_8: Lanes<16> = lanes(2);

    /// Whether the CPU has the features of [`compact`].
    #[inline]
    pub(super) fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("popcnt")
    }

    #[target_feature(enable = "avx2,popcnt")]
    pub(super) unsafe fn compact4(
        chunks: &BitChunks<'_>,
        writable: usize,
        src: &[[u8; 4]],
        dst: *mut [u8; 4],
    ) -> usize {
        // SAFETY: forwarded from caller.
        unsafe { compact(chunks, writable, src, dst) }
    }

    #[target_feature(enable = "avx2,popcnt")]
    pub(super) unsafe fn compact8(
        chunks: &BitChunks<'_>,
        writable: usize,
        src: &[[u8; 8]],
        dst: *mut [u8; 8],
    ) -> usize {
        // SAFETY: forwarded from caller.
        unsafe { compact(chunks, writable, src, dst) }
    }

    /// [`super::compact`] of 4- or 8-byte values that are copied as they are,
    /// a shuffle per 32 bytes of a mixed word.
    ///
    /// # Safety
    ///
    /// As for [`super::compact`], `size_of::<T>()` is 4 or 8, and the CPU has
    /// the features [`available`] checks. A `valid` that is not the number of
    /// set bits panics before it writes out of bounds or leaves values
    /// unwritten.
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) unsafe fn compact<T: Copy>(
        chunks: &BitChunks<'_>,
        writable: usize,
        src: &[T],
        dst: *mut T,
    ) -> usize {
        let (words, tail) = src.as_chunks::<64>();
        let mut k = 0;

        for (w, rows) in chunks.iter().zip(words) {
            k += if writable - k >= 64 {
                // SAFETY: `dst` has at least 64 writable values after `k`
                unsafe { compact_word(w, rows, dst.add(k)) }
            } else {
                // The `k + 64 <= writable` branch covers the bits of `w`; this
                // one checks the count, so that a `writable` smaller than the
                // set bits panics rather than writing past `dst`
                assert!(
                    k + w.count_ones() as usize <= writable,
                    "valid count smaller than set bits"
                );
                // SAFETY: `k` counts the set bits before `w`, and the check
                // above makes `k` plus those of `w` at most `writable`
                unsafe { compact_exact(w, rows, dst.add(k), &|v| v) }
            };
        }

        let w = chunks.remainder_bits();
        assert!(
            k + w.count_ones() as usize <= writable,
            "valid count smaller than set bits"
        );
        // SAFETY: as above, for the last bits
        k + unsafe { compact_exact(w, tail, dst.add(k), &|v| v) }
    }

    /// Writes the values of `rows` whose bit is set in `w` to `dst` in order,
    /// and returns how many it wrote. It may also write values past those,
    /// but no more than 64 values in all.
    ///
    /// # Safety
    ///
    /// `dst` is writable, unaligned, for 64 values, `size_of::<T>()` is 4 or
    /// 8, and the CPU has the features [`available`] checks.
    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    pub(super) unsafe fn compact_word<T: Copy>(w: u64, rows: &[T; 64], dst: *mut T) -> usize {
        if w == u64::MAX {
            // SAFETY: `dst` is writable for the 64 values, which `rows` is
            // not part of, as it is borrowed. Copied as bytes, since `dst`
            // need not be aligned for `T`
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rows.as_ptr().cast::<u8>(),
                    dst.cast::<u8>(),
                    size_of::<[T; 64]>(),
                );
            }
            return 64;
        }

        let n = w.count_ones();
        if n <= SPARSE_WORD {
            // SAFETY: `n <= 64`
            return unsafe { compact_exact(w, rows, dst, &|v| v) };
        }

        let (src, dst) = (rows.as_ptr().cast::<u8>(), dst.cast::<u8>());
        let bits = if size_of::<T>() == 4 { 8 } else { 4 };

        // Each 32 bytes write their selected values first, which the next
        // 32 bytes overwrite from the end of the selected ones on.
        let mut at = 0;
        for i in 0..64 / bits {
            let m = (w >> (bits * i)) as usize & ((1 << bits) - 1);
            // SAFETY: the 32 bytes read are within the 64 values of `rows`;
            // the 32 written start at byte `at`, at most `32 * i`, so lie
            // within the 64 values at `dst`; `SET_BITS` has 256 entries and
            // `LANES_8` has 16 aligned rows.
            unsafe {
                let v = src.add(32 * i).cast::<__m256i>().read_unaligned();
                let lanes = if size_of::<T>() == 4 {
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(std::ptr::from_ref(&SET_BITS[m]).cast()))
                } else {
                    std::ptr::from_ref(&LANES_8.0[m]).cast::<__m256i>().read()
                };
                let packed = _mm256_permutevar8x32_epi32(v, lanes);
                dst.add(at).cast::<__m256i>().write_unaligned(packed);
            }
            at += m.count_ones() as usize * size_of::<T>();
        }

        n as usize
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;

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

    pub(crate) fn bitmap(values: &[bool]) -> par1_ir::bitmap::BitBufferBuilder {
        let mut bits = par1_ir::bitmap::BitBufferBuilder::new(values.len());
        bits.append_slice(values);
        bits
    }

    fn check_compaction<const N: usize>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(400, 2) {
            // Under Miri words enough to reach those compacted whole
            let n = rng.random_range(or_miri(0..400, 256..400));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<[u8; N]> = (0..n).map(|_| rng.random()).collect();
            let bits = bitmap(&valid);
            let nulls = Mask::try_new(bits.as_slice(), 0, n).unwrap();
            let offset = match rng.random_bool(0.5) {
                true => shift.min(n),
                false => rng.random_range(0..=n),
            };
            let len = rng.random_range(0..=n - offset);
            let expected: Vec<[u8; N]> = (offset..offset + len)
                .filter(|&i| valid[i])
                .map(|i| values[i])
                .collect();

            // Room for exactly the valid values, which must not grow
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
        let nulls = Mask::try_new(bits.as_slice(), 0, 200).unwrap();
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
        for _ in 0..or_miri(200, 12) {
            let n = rng.random_range(or_miri(0..400, 128..260));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<[u8; N]> = (0..n).map(|_| rng.random()).collect();
            let bits = bitmap(&valid);
            let offset = match rng.random_bool(0.5) {
                true => shift.min(n),
                false => rng.random_range(0..=n),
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

        // Long dense runs (including >= 64 elements with leading/trailing
        // gaps and unaligned bit offsets) exercise the 16-byte run-copy path.
        for offset in [0usize, 1, 7, 15, 31, 63] {
            let total = offset + 220;
            let mut valid = vec![false; total];
            for b in &mut valid[offset + 10..offset + 90] {
                *b = true;
            }
            for b in &mut valid[offset + 120..offset + 210] {
                *b = true;
            }
            valid[offset + 100] = true;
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
    fn pext_u64_matches_scalar_reference() {
        let scalar = |src: u64, mask: u64| -> u64 {
            let mut out = 0u64;
            let mut dst = 0u32;
            for bit in 0..64u32 {
                if (mask >> bit) & 1 != 0 {
                    if (src >> bit) & 1 != 0 {
                        out |= 1u64 << dst;
                    }
                    dst += 1;
                }
            }
            out
        };
        let edges = [
            0u64,
            u64::MAX,
            1,
            1u64 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            u64::MAX - 1,
            u64::MAX ^ (1u64 << 63),
        ];
        for &m in &edges {
            for &s in &edges {
                let want = scalar(s, m);
                assert_eq!(pext_u64_portable(s, m), want);
                assert_eq!(pext_u64(s, m), want);
            }
        }
        let mut rng = StdRng::seed_from_u64(42);
        for _ in 0..2000 {
            let s: u64 = rng.random();
            let m: u64 = match rng.random_range(0..5) {
                0 => rng.random::<u64>() & rng.random::<u64>() & rng.random::<u64>(),
                1 => rng.random::<u64>() | rng.random::<u64>() | rng.random::<u64>(),
                _ => rng.random(),
            };
            let want = scalar(s, m);
            assert_eq!(pext_u64_portable(s, m), want);
            assert_eq!(pext_u64(s, m), want);
        }
    }
}
