//! Branchless and SIMD compress-store compaction kernels for slices selected
//! by packed little-endian bitmasks.

use std::mem::MaybeUninit;

use par1_format::errors::Result;
use par1_ir::bit::BitChunks;
use par1_ir::{BitSlice, Pod};

use crate::bitpack::low_bits;
use crate::buffers::reserve;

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
#[expect(unsafe_code)]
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
            out.reserve(valid);
            let spare = out.spare_capacity_mut();
            let written = compact_map(&chunks, values, spare, map);
            assert_eq!(written, valid, "valid count larger than set bits");
            // SAFETY: [local] `compact_map` initialized the first `written` slots of `spare`.
            unsafe { out.set_len(out.len() + written) };
        }
        None => {
            out.extend(values.iter().copied().map(map));
        }
    }
}

/// Compacts the 64 `u32` lanes of `src` selected by `w` into `dst` (which must
/// hold at least 64 slots to accommodate SIMD overshoot writes) and returns the
/// number of lanes written.
#[expect(unsafe_code)]
#[inline]
pub(crate) fn compact_u32_word(w: u64, src: &[u32; 64], dst: &mut [u32]) -> usize {
    let dst: &mut [u32; 64] = (&mut dst[..64]).try_into().unwrap();
    // SAFETY: [local] `MaybeUninit<u32>` matches `u32` layout and every write stores an initialized `u32`.
    let out = unsafe { &mut *std::ptr::from_mut(dst).cast::<[MaybeUninit<u32>; 64]>() };
    #[cfg(target_arch = "x86_64")]
    if allow_simd() && crate::dispatch::has_avx2() {
        // SAFETY: [cpu-feature] `has_avx2()` confirmed AVX2 + POPCNT support.
        return unsafe { avx2::compact_word(w, src, out) };
    }
    compact_word::<u32, u32, true>(w, src, out, &|v| v)
}

/// Appends `selected` little-endian raw elements of width `size_of::<T>()`
/// (`1`, `2`, `4`, `8`, or `16`) selected by `mask` from `input` into `out`.
#[expect(unsafe_code)]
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
    reserve(out, selected)?;
    let spare = out.spare_capacity_mut();
    let len = spare.len();
    // SAFETY: [local] `spare` holds `len * size_of::<T>()` contiguous uninitialized bytes.
    let dst_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            spare.as_mut_ptr().cast::<MaybeUninit<u8>>(),
            len * size_of::<T>(),
        )
    };
    let written = compact_copy_bytes_width(size_of::<T>(), input, mask, dst_bytes);
    assert_eq!(written, selected, "valid count does not match set bits");
    // SAFETY: [local] `compact_copy_bytes_width` initialized the first `written` elements of `spare`.
    unsafe { out.set_len(out.len() + written) };
    Ok(())
}

/// Appends `selected` mapped elements `f(v)` selected by `mask` from `values`
/// into `out`.
#[expect(unsafe_code)]
#[inline]
pub(crate) fn compact_append_mapped<T: Copy, O: Copy>(
    values: &[T],
    mask: &BitChunks<'_>,
    selected: usize,
    out: &mut Vec<O>,
    f: impl Fn(T) -> O,
) -> Result<()> {
    reserve(out, selected)?;
    let written = compact_map(mask, values, out.spare_capacity_mut(), f);
    assert_eq!(written, selected, "valid count does not match set bits");
    // SAFETY: [local] `compact_map` initialized the first `written` elements of spare capacity.
    unsafe { out.set_len(out.len() + written) };
    Ok(())
}

/// Safe writer appending compacted chunks directly into reserved `Vec` spare
/// capacity while tracking the initialized prefix length.
pub(crate) struct CompactWriter<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    len: usize,
}

impl<T> CompactWriter<'_, T> {
    /// Number of initialized elements written so far.
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Appends a single initialized element.
    #[inline(always)]
    pub(crate) fn push(&mut self, value: T) {
        self.buf[self.len].write(value);
        self.len += 1;
    }

    /// Appends every element of `src` mapped through `f`.
    #[inline(always)]
    pub(crate) fn write_map<S: Copy>(&mut self, src: &[S], mut f: impl FnMut(S) -> T) {
        let end = self.len + src.len();
        for (d, &s) in self.buf[self.len..end].iter_mut().zip(src) {
            d.write(f(s));
        }
        self.len = end;
    }

    /// Compacts the elements of `src` (at most 64) whose bits are set in `mask`
    /// into the writer using SIMD dispatch certified by `token`.
    #[inline(always)]
    pub(crate) fn compact_word<C: crate::dispatch::CpuToken>(
        &mut self,
        src: &[T],
        mask: u64,
        token: C,
    ) where
        T: CompactPrimitive,
    {
        let ones = mask.count_ones() as usize;
        let wrote = T::compact_chunk_with(src, mask, &mut self.buf[self.len..], token);
        debug_assert_eq!(wrote, ones);
        self.len += wrote;
    }
}

/// Reserves `reserve_cap` spare slots in `out`, runs `f` against a
/// [`CompactWriter`] covering full spare capacity (including slack for SIMD
/// compress-store overshoot), and commits the written count.
#[expect(unsafe_code)]
#[inline(always)]
pub(crate) fn extend_compacted<T: Copy, R>(
    out: &mut Vec<T>,
    reserve_cap: usize,
    f: impl FnOnce(&mut CompactWriter<'_, T>) -> R,
) -> Result<R> {
    reserve(out, reserve_cap)?;
    let base = out.len();
    let mut writer = CompactWriter {
        buf: out.spare_capacity_mut(),
        len: 0,
    };
    let ret = f(&mut writer);
    let written = writer.len();
    // SAFETY: [invariant] `CompactWriter` only advances `len` after initializing slots `0..written`.
    unsafe { out.set_len(base + written) };
    Ok(ret)
}

#[expect(unsafe_code)]
#[inline]
fn compact_copy_with_count<T: Pod>(
    values: &[T],
    mask: &BitChunks<'_>,
    selected: usize,
    out: &mut Vec<T>,
) {
    out.reserve(selected);
    let spare = out.spare_capacity_mut();
    let written = if matches!(size_of::<T>(), 1 | 2 | 4 | 8 | 16) {
        let len = spare.len();
        // SAFETY: [local] `spare` holds `len * size_of::<T>()` contiguous uninitialized bytes.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                spare.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                len * size_of::<T>(),
            )
        };
        compact_copy_bytes_width(size_of::<T>(), T::as_pod_bytes(values), mask, dst_bytes)
    } else {
        compact_copy(mask, values, spare)
    };
    assert_eq!(written, selected, "valid count does not match set bits");
    // SAFETY: [local] compaction initialized the first `written` slots of `spare`.
    unsafe { out.set_len(out.len() + written) };
}

/// Compacts elements of byte width `width` (`1`, `2`, `4`, `8`, or `16`)
/// selected by `mask` from `src` into `dst`, returning how many were written.
#[inline(never)]
pub(crate) fn compact_copy_bytes_width(
    width: usize,
    src: &[u8],
    mask: &BitChunks<'_>,
    dst: &mut [MaybeUninit<u8>],
) -> usize {
    #[expect(unsafe_code)]
    #[inline(always)]
    fn go<const W: usize>(src: &[u8], mask: &BitChunks<'_>, dst: &mut [MaybeUninit<u8>]) -> usize {
        let (src_u, rem) = src.as_chunks::<W>();
        assert!(rem.is_empty());
        let len = dst.len() / W;
        // SAFETY: [local] `dst` holds `len * W` contiguous bytes (`align_of::<[u8; W]>() == 1`).
        let dst_u = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<[u8; W]>>(), len)
        };
        compact_copy(mask, src_u, dst_u)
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
#[expect(unsafe_code)]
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
    out.reserve(bytes);
    let start = out.len();
    let cap_elems = (out.capacity() - start) / width;
    let spare = out.spare_capacity_mut();
    let written = if align_of::<O>() == 1 {
        // SAFETY: [local] `align_of::<O>() == 1` and `spare` is writable for `cap_elems` slots.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(spare.as_mut_ptr().cast::<MaybeUninit<O>>(), cap_elems)
        };
        compact_map(chunks, values, dst, f)
    } else {
        let (words, tail) = values.as_chunks::<64>();
        let mut k = 0;
        let mut write_one = |k: usize, v: O| {
            let src = O::as_pod_bytes(std::slice::from_ref(&v));
            for (d, &b) in spare[k * width..(k + 1) * width].iter_mut().zip(src) {
                d.write(b);
            }
        };
        for (mut m, rows) in chunks.iter().zip(words) {
            assert!(
                k + m.count_ones() as usize <= cap_elems,
                "valid count smaller than set bits"
            );
            while m != 0 {
                write_one(k, f(rows[m.trailing_zeros() as usize]));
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
            write_one(k, f(tail[m.trailing_zeros() as usize]));
            k += 1;
            m &= m - 1;
        }
        k
    };
    assert_eq!(written, valid, "valid count larger than set bits");
    let written_bytes = written
        .checked_mul(width)
        .expect("the selected values fit a buffer");
    // SAFETY: [local] compaction initialized `written * width == written_bytes` bytes after `start`.
    unsafe { out.set_len(start + written_bytes) };
}

/// Appends the raw bytes of elements of width `width` (`1`, `2`, `4`, `8`, or
/// `16`) selected by `chunks` from `src` into `out`, verifying `valid` elements
/// are written.
#[expect(unsafe_code)]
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
    out.reserve(bytes);
    let written = compact_copy_bytes_width(width, src, chunks, out.spare_capacity_mut());
    assert_eq!(written, valid, "valid count larger than set bits");
    let written_bytes = written
        .checked_mul(width)
        .expect("the selected values fit a buffer");
    // SAFETY: [local] `compact_copy_bytes_width` initialized `written * width == written_bytes` spare bytes.
    unsafe { out.set_len(out.len() + written_bytes) };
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
#[expect(
    unsafe_code,
    reason = "compatibility wrapper for raw-pointer compaction caller"
)]
pub unsafe fn compact_copy_width(
    width: usize,
    src: *const u8,
    len: usize,
    mask: &BitChunks<'_>,
    writable: usize,
    dst: *mut u8,
) -> usize {
    // SAFETY: [caller] `src` holds `len * width` initialized bytes and `dst`
    // holds `writable * width` disjoint writable bytes.
    let (src_bytes, dst_bytes) = unsafe {
        (
            std::slice::from_raw_parts(src, len * width),
            std::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<u8>>(), writable * width),
        )
    };
    compact_copy_bytes_width(width, src_bytes, mask, dst_bytes)
}

pub(crate) fn count_set_bits(chunks: &BitChunks<'_>) -> usize {
    chunks.count_ones()
}

/// Copies each value of `src` whose bit in `chunks` is set into `dst` in order,
/// returning how many values were written. May write beyond that count within `dst`.
#[inline]
pub(crate) fn compact_copy<T: Pod>(
    chunks: &BitChunks<'_>,
    src: &[T],
    dst: &mut [MaybeUninit<T>],
) -> usize {
    compact_inner::<T, T, true>(chunks, src, dst, |v| v)
}

/// Writes `f(v)` to `dst`, in order, for each value `v` of `src` whose bit in
/// `chunks` is set, returning how many values were written. May write beyond
/// that count within `dst`.
#[inline]
pub(crate) fn compact_map<T: Copy, O: Copy>(
    chunks: &BitChunks<'_>,
    src: &[T],
    dst: &mut [MaybeUninit<O>],
    f: impl Fn(T) -> O,
) -> usize {
    compact_inner::<T, O, false>(chunks, src, dst, f)
}

#[expect(unsafe_code)]
#[inline(always)]
fn compact_inner<T: Copy, O: Copy, const COPY: bool>(
    chunks: &BitChunks<'_>,
    src: &[T],
    dst: &mut [MaybeUninit<O>],
    f: impl Fn(T) -> O,
) -> usize {
    assert_eq!(src.len(), chunks.chunk_len() * 64 + chunks.remainder_len());
    #[cfg(target_arch = "x86_64")]
    if COPY
        && size_of::<T>() == size_of::<O>()
        && matches!(size_of::<T>(), 4 | 8)
        && allow_simd()
        && crate::dispatch::has_avx2()
    {
        // SAFETY: [local] `COPY` is only set by `compact_copy` where `T == O: Pod` with size 4 or 8;
        // [cpu-feature] `has_avx2()` confirmed AVX2 + POPCNT support.
        return unsafe {
            match size_of::<T>() {
                4 => avx2::compact4(
                    chunks,
                    std::slice::from_raw_parts(src.as_ptr().cast::<[u8; 4]>(), src.len()),
                    std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()),
                ),
                _ => avx2::compact8(
                    chunks,
                    std::slice::from_raw_parts(src.as_ptr().cast::<[u8; 8]>(), src.len()),
                    std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()),
                ),
            }
        };
    }

    let (words, tail) = src.as_chunks::<64>();
    let writable = dst.len();
    let dst_ptr = dst.as_mut_ptr();
    let mut k = 0;

    for (w, rows) in chunks.iter().zip(words) {
        k += if writable - k >= 64 {
            // SAFETY: [local] `k <= writable` and `writable - k >= 64` leaves 64 writable slots at `k`.
            let out64 = unsafe { &mut *dst_ptr.add(k).cast::<[MaybeUninit<O>; 64]>() };
            compact_word::<T, O, COPY>(w, rows, out64, &f)
        } else {
            assert!(
                k + w.count_ones() as usize <= writable,
                "valid count smaller than set bits"
            );
            // SAFETY: [local] `k <= writable` and `k + w.count_ones() <= writable` is asserted above.
            let rem = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(k), writable - k) };
            compact_exact(w, rows, rem, &f)
        };
    }

    let w = chunks.remainder_bits();
    assert!(
        k + w.count_ones() as usize <= writable,
        "valid count smaller than set bits"
    );
    // SAFETY: [local] `k <= writable` and `k + w.count_ones() <= writable` is asserted above.
    let rem = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(k), writable - k) };
    k + compact_exact(w, tail, rem, &f)
}

/// Writes `f(v)` to `dst`, in order, for each value `v` of `rows` whose bit
/// is set in `w`, without overshoot, and returns how many it wrote.
#[expect(unsafe_code)]
#[inline(always)]
fn compact_exact<T: Copy, O: Copy>(
    w: u64,
    rows: &[T],
    dst: &mut [MaybeUninit<O>],
    f: &impl Fn(T) -> O,
) -> usize {
    let count = w.count_ones() as usize;
    assert!(count <= dst.len());
    if w != 0 {
        assert!((63 - w.leading_zeros() as usize) < rows.len());
    }
    let dst_ptr = dst.as_mut_ptr().cast::<O>();
    let (mut m, mut k) = (w, 0);
    while m != 0 {
        let j = m.trailing_zeros() as usize;
        // SAFETY: [local] entry asserts bound both `j < rows.len()` for every set bit
        // and `k < count <= dst.len()`.
        unsafe { dst_ptr.add(k).write(f(*rows.get_unchecked(j))) };
        k += 1;
        m &= m - 1;
    }
    k
}

/// Writes `f(v)` for each value `v` of `rows` whose bit is set in `w` to
/// `dst` in order, returning how many it wrote. May write up to 64 slots total.
#[expect(unsafe_code)]
#[inline(always)]
fn compact_word<T: Copy, O: Copy, const COPY: bool>(
    w: u64,
    rows: &[T; 64],
    dst: &mut [MaybeUninit<O>; 64],
    f: &impl Fn(T) -> O,
) -> usize {
    let dst_ptr = dst.as_mut_ptr().cast::<O>();
    if w == u64::MAX {
        for (j, &v) in rows.iter().enumerate() {
            // SAFETY: [local] `rows` and `dst` both have length 64.
            unsafe { dst_ptr.add(j).write_unaligned(f(v)) };
        }
        return 64;
    }

    let n = w.count_ones();
    if n <= SPARSE_WORD {
        return compact_exact(w, rows, dst, f);
    }

    // For 16-byte descriptors (such as `Utf8View`) with few contiguous runs,
    // copy runs directly instead of 64 table-indexed moves.
    if COPY && size_of::<T>() == 16 && size_of::<O>() == 16 && (w & !(w << 1)).count_ones() <= 8 {
        let mut m = w;
        let mut k = 0;
        let src_b = rows.as_ptr().cast::<u8>();
        let dst_b = dst.as_mut_ptr().cast::<u8>();
        while m != 0 {
            let start = m.trailing_zeros() as usize;
            let shifted = m >> start;
            let run = shifted.trailing_ones() as usize;
            // SAFETY: [local] `COPY` holds only for `T == O: Pod` of size 16; `start + run <= 64`
            // and `k + run <= 64` stay within the disjoint 64-element input and output arrays.
            unsafe {
                std::ptr::copy_nonoverlapping(src_b.add(start * 16), dst_b.add(k * 16), run * 16);
            }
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
    if COPY && size_of::<T>() == 4 && size_of::<O>() == 4 && allow_simd() {
        // SAFETY: [local] `COPY` is only set when `T == O: Pod` and size is 4 (256 bytes total).
        let (src_b, dst_b) = unsafe {
            (
                &*rows.as_ptr().cast::<[u8; 256]>(),
                &mut *dst.as_mut_ptr().cast::<[MaybeUninit<u8>; 256]>(),
            )
        };
        return neon::compact_word_4(w, src_b, dst_b);
    }

    let dst_ptr = dst.as_mut_ptr().cast::<O>();
    let mut k = 0;
    for (&b, eight) in w.to_le_bytes().iter().zip(rows.as_chunks::<8>().0) {
        let at = &SET_BITS[b as usize];
        // SAFETY: [local] every entry of `SET_BITS[b]` is in `0..8`, and before byte `byte_i`
        // (`0..8`) at most `8 * byte_i` prior bits were set, so `k + j < 64 == dst.len()`.
        unsafe {
            for (j, &idx) in at.iter().enumerate() {
                dst_ptr
                    .add(k + j)
                    .write(f(*eight.get_unchecked(idx as usize)));
            }
        }
        k += b.count_ones() as usize;
    }

    n as usize
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
    use std::mem::MaybeUninit;

    use super::COMPACT_LUT_4X32;

    const NIBBLE_ONES: u64 = 0x4332_3221_3221_2110;

    /// Copies the 4-byte values of `src` whose bit is set in `w` to `dst` in
    /// order, returning the count copied. May write up to 256 bytes total.
    #[expect(unsafe_code)]
    #[inline(always)]
    pub(super) fn compact_word_4(
        w: u64,
        src: &[u8; 256],
        dst: &mut [MaybeUninit<u8>; 256],
    ) -> usize {
        let dst_ptr = dst.as_mut_ptr().cast::<u8>();
        let mut k = 0;
        for (i, chunk) in src.as_chunks::<16>().0.iter().enumerate() {
            let m = (w >> (4 * i)) as usize & 15;
            // SAFETY: [cpu-feature] NEON is baseline on aarch64; [local] `chunk` is 16 bytes and `4 * k <= 16 * i <= 240`.
            unsafe {
                let v = vld1q_u8(chunk.as_ptr());
                let lanes = vld1q_u8(COMPACT_LUT_4X32.0[m].as_ptr());
                vst1q_u8(dst_ptr.add(4 * k), vqtbl1q_u8(v, lanes));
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
    use std::mem::MaybeUninit;

    use par1_ir::bit::BitChunks;

    use super::{COMPACT_LUT_4X64, SET_BITS, SPARSE_WORD, compact_exact};

    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn compact4(
        chunks: &BitChunks<'_>,
        src: &[[u8; 4]],
        dst: &mut [MaybeUninit<[u8; 4]>],
    ) -> usize {
        compact(chunks, src, dst)
    }

    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn compact8(
        chunks: &BitChunks<'_>,
        src: &[[u8; 8]],
        dst: &mut [MaybeUninit<[u8; 8]>],
    ) -> usize {
        compact(chunks, src, dst)
    }

    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    fn compact<T: Copy>(chunks: &BitChunks<'_>, src: &[T], dst: &mut [MaybeUninit<T>]) -> usize {
        let (words, tail) = src.as_chunks::<64>();
        let writable = dst.len();
        let mut k = 0;

        for (w, rows) in chunks.iter().zip(words) {
            k += if let Some(out64) = dst[k..].first_chunk_mut::<64>() {
                compact_word(w, rows, out64)
            } else {
                assert!(
                    k + w.count_ones() as usize <= writable,
                    "valid count smaller than set bits"
                );
                compact_exact(w, rows, &mut dst[k..], &|v| v)
            };
        }

        let w = chunks.remainder_bits();
        assert!(
            k + w.count_ones() as usize <= writable,
            "valid count smaller than set bits"
        );
        k + compact_exact(w, tail, &mut dst[k..], &|v| v)
    }

    #[expect(unsafe_code)]
    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    pub(super) fn compact_word<T: Copy>(
        w: u64,
        rows: &[T; 64],
        dst: &mut [MaybeUninit<T>; 64],
    ) -> usize {
        const { assert!(size_of::<T>() == 4 || size_of::<T>() == 8) };
        if w == u64::MAX {
            for (d, &v) in dst.iter_mut().zip(rows) {
                d.write(v);
            }
            return 64;
        }

        let n = w.count_ones();
        if n <= SPARSE_WORD {
            return compact_exact(w, rows, dst, &|v| v);
        }

        let (src, dst_ptr) = (rows.as_ptr().cast::<u8>(), dst.as_mut_ptr().cast::<u8>());
        let bits = if size_of::<T>() == 4 { 8 } else { 4 };
        let mut at = 0;
        for i in 0..64 / bits {
            let m = (w >> (bits * i)) as usize & ((1 << bits) - 1);
            // SAFETY: [local] reads stay within `rows` (`64 * size_of::<T>()` bytes) and
            // `at <= 32 * i`, leaving at least 32 writable bytes in `dst`.
            let (v, lanes) = unsafe {
                let v = src.add(32 * i).cast::<__m256i>().read_unaligned();
                let lanes = if size_of::<T>() == 4 {
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(SET_BITS[m].as_ptr().cast()))
                } else {
                    std::ptr::from_ref(&COMPACT_LUT_4X64[m])
                        .cast::<__m256i>()
                        .read()
                };
                (v, lanes)
            };
            let packed = _mm256_permutevar8x32_epi32(v, lanes);
            // SAFETY: [local] `at + 32 <= size_of::<[T; 64]>()`.
            unsafe { dst_ptr.add(at).cast::<__m256i>().write_unaligned(packed) };
            at += m.count_ones() as usize * size_of::<T>();
        }

        n as usize
    }
}

// ---------------------------------------------------------------------------
// SIMD compress-store compaction (values + packed u64 bitmask -> dense Vec<T>)
// ---------------------------------------------------------------------------

/// Portable scalar compaction of at most 64 elements selected by `mask_word`.
///
/// # Safety
///
/// - `mask_word` must have zero bits at positions `>= values.len()`.
/// - `dst` must be writable for at least `mask_word.count_ones() as usize`
///   elements and must not overlap `values`.
#[expect(unsafe_code)]
#[inline(always)]
unsafe fn compact_chunk_scalar<T: Copy>(values: &[T], mut mask_word: u64, dst: *mut T) -> usize {
    debug_assert!(values.len() <= 64);
    if mask_word == 0 {
        return 0;
    }
    if values.len() == 64 && mask_word == u64::MAX {
        // SAFETY: [caller] caller guarantees `dst` has room for 64 elements and does
        // not overlap `values`.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), dst, 64) };
        return 64;
    }
    let src = values.as_ptr();
    let mut written = 0usize;
    while mask_word != 0 {
        let bit = mask_word.trailing_zeros() as usize;
        mask_word &= mask_word - 1;
        // SAFETY: [caller] caller guarantees `bit < values.len()` and `written < popcount`.
        unsafe { dst.add(written).write(src.add(bit).read()) };
        written += 1;
    }
    written
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
macro_rules! define_compact_chunk64 {
    (
        $(#[$meta:meta])*
        fn_name: $fn_name:ident,
        unit: $u:ty,
        groups: $groups:literal,
        lanes: $lanes:literal,
        mask: $mask:literal,
        step: |$src:ident, $dst_u8:ident, $g:ident, $bits:ident, $written:ident| $step:block
    ) => {
        $(#[$meta])*
        #[expect(unsafe_code)]
        #[inline]
        unsafe fn $fn_name(
            values: &[$u; 64],
            mask_word: u64,
            dst: *mut $u,
            spare_cap: usize,
        ) -> usize {
            // SAFETY: [caller] target feature guaranteed by caller/attribute; `values`
            // holds 64 elements and wide SIMD stores are guarded by
            // `written + $lanes <= spare_cap`.
            unsafe {
                let $src = values.as_ptr().cast::<u8>();
                let $dst_u8 = dst.cast::<u8>();
                let mut $written = 0usize;
                let pop = mask_word.count_ones() as usize;
                if pop + $lanes <= spare_cap {
                    for $g in 0..$groups {
                        let $bits = ((mask_word >> ($g * $lanes)) & $mask) as usize;
                        $step
                        $written += $bits.count_ones() as usize;
                    }
                    debug_assert_eq!($written, pop);
                    return $written;
                }
                for $g in 0..$groups {
                    let $bits = ((mask_word >> ($g * $lanes)) & $mask) as usize;
                    if $bits == 0 {
                        continue;
                    }
                    if $written + $lanes <= spare_cap {
                        $step
                        $written += $bits.count_ones() as usize;
                    } else {
                        let mut m = $bits as u64;
                        while m != 0 {
                            let b = m.trailing_zeros() as usize;
                            m &= m - 1;
                            dst.add($written).write(values[$g * $lanes + b]);
                            $written += 1;
                        }
                    }
                }
                $written
            }
        }
    };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_8,
    unit: u8,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{_mm_loadl_epi64, _mm_shuffle_epi8, _mm_storel_epi64};
        let v = _mm_loadl_epi64(src.add(g * 8).cast());
        let idx = _mm_loadl_epi64(SET_BITS[bits].as_ptr().cast());
        let packed = _mm_shuffle_epi8(v, idx);
        _mm_storel_epi64(dst_u8.add(written).cast(), packed);
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_16,
    unit: u16,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{_mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128};
        let v = _mm_loadu_si128(src.add(g * 16).cast());
        let idx = _mm_loadu_si128(COMPACT_LUT_8X16[bits].as_ptr().cast());
        let packed = _mm_shuffle_epi8(v, idx);
        _mm_storeu_si128(dst_u8.add(written * 2).cast(), packed);
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_32,
    unit: u32,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{
            _mm_loadl_epi64, _mm256_cvtepu8_epi32, _mm256_loadu_si256,
            _mm256_permutevar8x32_epi32, _mm256_storeu_si256,
        };
        let v = _mm256_loadu_si256(src.add(g * 32).cast());
        let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(SET_BITS[bits].as_ptr().cast()));
        let packed = _mm256_permutevar8x32_epi32(v, idx);
        _mm256_storeu_si256(dst_u8.add(written * 4).cast(), packed);
    }
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_compact_chunk64!(
    #[target_feature(enable = "avx2")]
    fn_name: compact_chunk64_avx2_64,
    unit: u64,
    groups: 16,
    lanes: 4,
    mask: 0x0F,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::x86_64::{_mm256_loadu_si256, _mm256_permutevar8x32_epi32, _mm256_storeu_si256};
        let v = _mm256_loadu_si256(src.add(g * 32).cast());
        let idx = _mm256_loadu_si256(COMPACT_LUT_4X64[bits].0.as_ptr().cast());
        let packed = _mm256_permutevar8x32_epi32(v, idx);
        _mm256_storeu_si256(dst_u8.add(written * 8).cast(), packed);
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    fn_name: compact_chunk64_neon_8,
    unit: u8,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::aarch64::{vcombine_u8, vdup_n_u8, vld1_u8, vqtbl1_u8, vst1_u8};
        let v = vcombine_u8(vld1_u8(src.add(g * 8)), vdup_n_u8(0));
        let idx = vld1_u8(SET_BITS[bits].as_ptr());
        let packed = vqtbl1_u8(v, idx);
        vst1_u8(dst_u8.add(written), packed);
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    fn_name: compact_chunk64_neon_16,
    unit: u16,
    groups: 8,
    lanes: 8,
    mask: 0xFF,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
        let v = vld1q_u8(src.add(g * 16));
        let idx = vld1q_u8(COMPACT_LUT_8X16[bits].as_ptr());
        let packed = vqtbl1q_u8(v, idx);
        vst1q_u8(dst_u8.add(written * 2), packed);
    }
);

#[cfg(all(target_arch = "aarch64", not(miri)))]
define_compact_chunk64!(
    fn_name: compact_chunk64_neon_32,
    unit: u32,
    groups: 16,
    lanes: 4,
    mask: 0x0F,
    step: |src, dst_u8, g, bits, written| {
        use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
        let v = vld1q_u8(src.add(g * 16));
        let idx = vld1q_u8(COMPACT_LUT_4X32.0[bits].as_ptr());
        let packed = vqtbl1q_u8(v, idx);
        vst1q_u8(dst_u8.add(written * 4), packed);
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
    ($chunk_fn:ident, $blocks_fn:ident, $u:ty, $avx2:ident $(, $neon:ident)?) => {
        #[expect(unsafe_code)]
        #[inline(always)]
        unsafe fn $chunk_fn(
            values: &[$u],
            mask_word: u64,
            dst: *mut $u,
            spare_cap: usize,
            use_avx2: bool,
        ) -> usize {
            let _ = use_avx2;
            if mask_word == 0 {
                return 0;
            }
            if values.len() == 64 && mask_word == u64::MAX {
                // SAFETY: [caller] caller guarantees `spare_cap >= 64` and non-overlap.
                unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), dst, 64) };
                return 64;
            }
            if let Ok(block) = <&[$u; 64]>::try_from(values)
                && mask_word.count_ones() > 8
            {
                let _ = block;
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_avx2 {
                    // SAFETY: [caller] caller certified AVX2 before setting `use_avx2`.
                    return unsafe { $avx2(block, mask_word, dst, spare_cap) };
                }
                $(
                    #[cfg(all(target_arch = "aarch64", not(miri)))]
                    {
                        // SAFETY: [caller] baseline NEON on aarch64; caller upholds `dst`/`spare_cap`.
                        return unsafe { $neon(block, mask_word, dst, spare_cap) };
                    }
                )?
            }
            let _ = spare_cap;
            // SAFETY: [caller] caller guarantees `dst` room and mask bounds.
            unsafe { compact_chunk_scalar(values, mask_word, dst) }
        }

        #[expect(unsafe_code)]
        #[inline(never)]
        unsafe fn $blocks_fn(
            values: &[$u],
            mask_words: &[u64],
            last_word: u64,
            dst: &mut [MaybeUninit<$u>],
        ) -> usize {
            struct Runner<'a> {
                values: &'a [$u],
                mask_words: &'a [u64],
                last_word: u64,
                dst: &'a mut [MaybeUninit<$u>],
            }
            impl crate::dispatch::KernelRunner for Runner<'_> {
                type Output = usize;

                #[inline(always)]
                fn run<C: crate::dispatch::CpuToken>(self, _token: C) -> usize {
                    let spare_cap = self.dst.len();
                    let mut dst = self.dst.as_mut_ptr().cast::<$u>();
                    let mut written = 0usize;
                    let (blocks, tail) = self.values.as_chunks::<64>();
                    for (block, &w) in blocks.iter().zip(&self.mask_words[..blocks.len()]) {
                        if w == 0 {
                            continue;
                        }
                        // SAFETY: [local] `dst` holds `spare_cap - written >= remaining_selected`,
                        // `block` has 64 elements, and `C::HAS_AVX2` certifies AVX2.
                        let n = unsafe {
                            $chunk_fn(block, w, dst, spare_cap - written, C::HAS_AVX2)
                        };
                        // SAFETY: [local] `written + n <= spare_cap`.
                        dst = unsafe { dst.add(n) };
                        written += n;
                    }
                    if !tail.is_empty() && self.last_word != 0 {
                        // SAFETY: [local] `last_word` is masked to `tail.len()` bits.
                        written += unsafe { compact_chunk_scalar(tail, self.last_word, dst) };
                    }
                    written
                }
            }
            crate::dispatch_tiers!(
                Runner {
                    values,
                    mask_words,
                    last_word,
                    dst,
                };
                when cfg!(not(miri)) => Avx2Popcnt,
                Baseline
            )
        }
    };
}

define_compact_unit!(
    compact_chunk_u8,
    compact_blocks_u8,
    u8,
    compact_chunk64_avx2_8,
    compact_chunk64_neon_8
);
define_compact_unit!(
    compact_chunk_u16,
    compact_blocks_u16,
    u16,
    compact_chunk64_avx2_16,
    compact_chunk64_neon_16
);
define_compact_unit!(
    compact_chunk_u32,
    compact_blocks_u32,
    u32,
    compact_chunk64_avx2_32,
    compact_chunk64_neon_32
);
define_compact_unit!(
    compact_chunk_u64,
    compact_blocks_u64,
    u64,
    compact_chunk64_avx2_64
);

mod sealed {
    pub trait Sealed {}
}

/// Primitive types supporting register-resident SIMD compress-store compaction.
pub trait CompactPrimitive: Pod + sealed::Sealed {
    /// Compacts up to 64 elements selected by `mask_word` directly into `dst`
    /// using capability witness `token` without repeating runtime feature
    /// checks, returning `mask_word.count_ones() as usize`.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() > 64`, `mask_word` has set bits at positions
    /// `>= values.len()`, or `dst.len() < mask_word.count_ones() as usize`.
    fn compact_chunk_with<C: crate::dispatch::CpuToken>(
        values: &[Self],
        mask_word: u64,
        dst: &mut [MaybeUninit<Self>],
        token: C,
    ) -> usize;

    /// Appends every element of `values` whose bit in `mask_words` is set into
    /// `out`.
    ///
    /// # Panics
    ///
    /// Panics if `mask_words.len() < values.len().div_ceil(64)`.
    fn compact_by_mask(values: &[Self], mask_words: &[u64], out: &mut Vec<Self>);
}

macro_rules! impl_compact_primitive {
    ($t:ty, $u:ty, $chunk_fn:ident, $blocks_fn:ident) => {
        impl sealed::Sealed for $t {}

        #[expect(unsafe_code)]
        impl CompactPrimitive for $t {
            #[inline(always)]
            fn compact_chunk_with<C: crate::dispatch::CpuToken>(
                values: &[Self],
                mask_word: u64,
                dst: &mut [MaybeUninit<Self>],
                _token: C,
            ) -> usize {
                const {
                    assert!(size_of::<$t>() == size_of::<$u>());
                    assert!(align_of::<$t>() == align_of::<$u>());
                }
                let spare_cap = dst.len();
                let ones = mask_word.count_ones() as usize;
                assert!(
                    values.len() <= 64
                        && (values.len() == 64 || (mask_word >> values.len()) == 0)
                        && spare_cap >= ones
                );
                // SAFETY: [local] `$t` and `$u` are `Pod` with matching size and
                // alignment, `C::HAS_AVX2` certifies AVX2 (gated on `not(miri)`
                // inside `$chunk_fn`), `dst` is disjoint from `values`, and slice/dst
                // bounds were asserted above.
                unsafe {
                    let src =
                        std::slice::from_raw_parts(values.as_ptr().cast::<$u>(), values.len());
                    $chunk_fn(
                        src,
                        mask_word,
                        dst.as_mut_ptr().cast::<$u>(),
                        spare_cap,
                        C::HAS_AVX2,
                    )
                }
            }

            #[inline]
            fn compact_by_mask(values: &[Self], mask_words: &[u64], out: &mut Vec<Self>) {
                const {
                    assert!(size_of::<$t>() == size_of::<$u>());
                    assert!(align_of::<$t>() == align_of::<$u>());
                }
                let (total, last_word) = compact_count_and_last(values.len(), mask_words);
                if total == 0 {
                    return;
                }
                // Reserve 8 extra slack slots so wide SIMD stores run on every
                // group including the last without writing out of bounds.
                out.reserve(total + 8);
                let spare = out.spare_capacity_mut();
                let spare_cap = spare.len();
                // SAFETY: [local] `$t` and `$u` share size and alignment, `spare` is
                // disjoint from `values` with `spare_cap >= total + 8`, and
                // `$blocks_fn` initializes exactly `total` elements.
                unsafe {
                    let src =
                        std::slice::from_raw_parts(values.as_ptr().cast::<$u>(), values.len());
                    let dst = std::slice::from_raw_parts_mut(
                        spare.as_mut_ptr().cast::<MaybeUninit<$u>>(),
                        spare_cap,
                    );
                    let written = $blocks_fn(src, mask_words, last_word, dst);
                    debug_assert_eq!(written, total);
                    out.set_len(out.len() + written);
                }
            }
        }
    };
}

impl_compact_primitive!(i8, u8, compact_chunk_u8, compact_blocks_u8);
impl_compact_primitive!(u8, u8, compact_chunk_u8, compact_blocks_u8);
impl_compact_primitive!(i16, u16, compact_chunk_u16, compact_blocks_u16);
impl_compact_primitive!(u16, u16, compact_chunk_u16, compact_blocks_u16);
impl_compact_primitive!(i32, u32, compact_chunk_u32, compact_blocks_u32);
impl_compact_primitive!(u32, u32, compact_chunk_u32, compact_blocks_u32);
impl_compact_primitive!(f32, u32, compact_chunk_u32, compact_blocks_u32);
impl_compact_primitive!(i64, u64, compact_chunk_u64, compact_blocks_u64);
impl_compact_primitive!(u64, u64, compact_chunk_u64, compact_blocks_u64);
impl_compact_primitive!(f64, u64, compact_chunk_u64, compact_blocks_u64);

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
            let n = rng.random_range(or_miri(0..400, 256..400));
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
        for _ in 0..or_miri(200, 12) {
            let n = rng.random_range(or_miri(0..400, 128..260));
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

        for offset in [0usize, 1, 7, 15, 31, 63] {
            let total = offset + 220;
            let mut valid = vec![false; total];
            valid[offset + 10..offset + 90].fill(true);
            valid[offset + 120..offset + 210].fill(true);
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

    #[expect(unsafe_code)]
    #[test]
    fn simd_compact_by_mask_differential() {
        fn check_compact<T: CompactPrimitive + PartialEq + std::fmt::Debug>(
            values: &[T],
            to_bits: impl Fn(T) -> u64,
            label: &str,
        ) {
            let mut rng = StdRng::seed_from_u64(0xC099_AC70);
            for &len in &[0usize, 1, 7, 8, 15, 16, 63, 64, 65, 128, 129, 257] {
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
                        struct Runner<'a, U> {
                            values: &'a [U],
                            mask: u64,
                            dst: &'a mut [MaybeUninit<U>],
                        }
                        impl<U: CompactPrimitive> crate::dispatch::KernelRunner for Runner<'_, U> {
                            type Output = usize;
                            fn run<C: crate::dispatch::CpuToken>(self, token: C) -> usize {
                                U::compact_chunk_with(self.values, self.mask, self.dst, token)
                            }
                        }
                        let wrote = crate::dispatch_tiers!(
                            Runner {
                                values: blk,
                                mask: w,
                                dst: exact.spare_capacity_mut(),
                            };
                            when cfg!(not(miri)) => Avx2Popcnt,
                            Baseline
                        );
                        assert_eq!(wrote, pop);
                        // SAFETY: [local] `wrote` elements initialized.
                        unsafe { exact.set_len(wrote) };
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
        let v_i8: Vec<i8> = (0..260).map(|_| rng.random()).collect();
        let v_u8: Vec<u8> = (0..260).map(|_| rng.random()).collect();
        let v_i16: Vec<i16> = (0..260).map(|_| rng.random()).collect();
        let v_u16: Vec<u16> = (0..260).map(|_| rng.random()).collect();
        let v_i32: Vec<i32> = (0..260).map(|_| rng.random()).collect();
        let v_u32: Vec<u32> = (0..260).map(|_| rng.random()).collect();
        let v_i64: Vec<i64> = (0..260).map(|_| rng.random()).collect();
        let v_u64: Vec<u64> = (0..260).map(|_| rng.random()).collect();
        let v_f32: Vec<f32> = (0..260)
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
        let v_f64: Vec<f64> = (0..260)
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

        check_compact(&v_i8, |v| v as u8 as u64, "i8");
        check_compact(&v_u8, |v| v as u64, "u8");
        check_compact(&v_i16, |v| v as u16 as u64, "i16");
        check_compact(&v_u16, |v| v as u64, "u16");
        check_compact(&v_i32, |v| v as u32 as u64, "i32");
        check_compact(&v_u32, |v| v as u64, "u32");
        check_compact(&v_i64, |v| v as u64, "i64");
        check_compact(&v_u64, |v| v, "u64");
        check_compact(&v_f32, |v| v.to_bits() as u64, "f32");
        check_compact(&v_f64, |v| v.to_bits(), "f64");
    }

    #[expect(unsafe_code)]
    #[test]
    fn compact_chunk_with_matches_scalar() {
        struct Compact64<'a, T> {
            values: &'a [T; 64],
            mask: u64,
            dst: &'a mut [MaybeUninit<T>],
        }
        impl<T: CompactPrimitive> crate::dispatch::KernelRunner for Compact64<'_, T> {
            type Output = usize;

            #[inline(always)]
            fn run<C: crate::dispatch::CpuToken>(self, token: C) -> usize {
                T::compact_chunk_with(self.values, self.mask, self.dst, token)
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
            let wrote = crate::dispatch_tiers!(
                Compact64 {
                    values: &values,
                    mask,
                    dst: out.spare_capacity_mut(),
                };
                when cfg!(not(miri)) => Avx2Popcnt,
                Baseline
            );
            assert_eq!(wrote, pop);
            // SAFETY: [local] `compact_chunk_with` initialized `wrote` elements.
            unsafe { out.set_len(wrote) };
            let expected: Vec<u32> = (0..64)
                .filter(|&i| (mask >> i) & 1 != 0)
                .map(|i| values[i])
                .collect();
            assert_eq!(out, expected, "mask={mask:#x}");
        }
    }
}
