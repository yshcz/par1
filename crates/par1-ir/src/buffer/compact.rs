//! Entry-checked fixed-width bitmask compaction helpers.

use crate::bit::BitChunks;

/// # Safety
///
/// `src` must be readable for `total_bits * size_of::<U>()` bytes and `dst`
/// must be writable for `selected_bits * size_of::<U>()` bytes, where
/// `total_bits = chunks.chunk_len() * 64 + chunks.remainder_len()`. If `src`
/// and `dst` overlap, both must derive from the same mutable provenance with
/// `dst <= src` so ascending copies never clobber unread elements.
#[expect(
    unsafe_code,
    reason = "width-specialized unaligned bitmask compaction loop"
)]
unsafe fn compact_unaligned<U: Copy>(
    src: *const u8,
    chunks: &BitChunks<'_>,
    dst: *mut u8,
) -> usize {
    let w = size_of::<U>();
    let mut out = 0usize;
    let mut base = 0usize;
    for mut bits in chunks.iter_padded() {
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: [caller] caller verified `src` and `dst` bounds and
            // non-clobbering ascending order.
            unsafe {
                let v = src.add((base + tz) * w).cast::<U>().read_unaligned();
                dst.add(out * w).cast::<U>().write_unaligned(v);
            }
            out += 1;
        }
        base += 64;
    }
    out
}

/// # Safety
///
/// `width` must be one of `1, 2, 4, 8, 16, 32` and `src`/`dst` must satisfy
/// [`compact_unaligned`].
#[inline]
#[expect(
    unsafe_code,
    reason = "dispatches width-specialized unaligned bitmask compaction"
)]
unsafe fn dispatch_compact(
    width: usize,
    src: *const u8,
    chunks: &BitChunks<'_>,
    dst: *mut u8,
) -> usize {
    // SAFETY: [caller] forwarded from entry-checked safe wrapper.
    unsafe {
        match width {
            1 => compact_unaligned::<u8>(src, chunks, dst),
            2 => compact_unaligned::<u16>(src, chunks, dst),
            4 => compact_unaligned::<u32>(src, chunks, dst),
            8 => compact_unaligned::<u64>(src, chunks, dst),
            16 => compact_unaligned::<u128>(src, chunks, dst),
            32 => compact_unaligned::<[u128; 2]>(src, chunks, dst),
            _ => unreachable!(),
        }
    }
}

#[inline]
fn checked_chunk_bits(chunks: &BitChunks<'_>) -> usize {
    chunks
        .chunk_len()
        .checked_mul(64)
        .and_then(|n| n.checked_add(chunks.remainder_len()))
        .expect("bit chunk length overflow")
}

#[inline]
fn check_element_width(width: usize) {
    assert!(
        matches!(width, 1 | 2 | 4 | 8 | 16 | 32),
        "unsupported element width {width}"
    );
}

/// Compacts `chunks`'s selected `width`-byte elements (`width` in
/// `{1, 2, 4, 8, 16, 32}`) starting at index `start` in `bytes` down to index
/// `0` in place, returning the number of selected elements written.
///
/// # Panics
///
/// Panics if `width` is unsupported or `(start + bits) * width > bytes.len()`.
pub fn compact_bytes_in_place(
    bytes: &mut [u8],
    width: usize,
    start: usize,
    chunks: &BitChunks<'_>,
) -> usize {
    check_element_width(width);
    let end = start
        .checked_add(checked_chunk_bits(chunks))
        .expect("compaction range overflow");
    assert!(
        end.checked_mul(width).is_some_and(|n| n <= bytes.len()),
        "compaction range exceeds buffer"
    );
    let ptr = bytes.as_mut_ptr();
    // SAFETY: [local] both pointers derive from `ptr`, `(start + total) * width
    // <= bytes.len()`, and `out <= start + base + tz` holds at every step.
    #[expect(
        unsafe_code,
        reason = "entry-checked in-place fixed-width byte compaction"
    )]
    unsafe {
        dispatch_compact(width, ptr.add(start * width).cast_const(), chunks, ptr)
    }
}

/// Compacts `chunks`'s selected `width`-byte elements (`width` in
/// `{1, 2, 4, 8, 16, 32}`) from `src` into `dst`, returning the number of
/// selected elements written.
///
/// # Panics
///
/// Panics if `width` is unsupported, `bits * width > src.len()`, or
/// `chunks.count_ones() * width > dst.len()`.
pub fn compact_bytes_into(
    src: &[u8],
    width: usize,
    chunks: &BitChunks<'_>,
    dst: &mut [u8],
) -> usize {
    check_element_width(width);
    assert!(
        checked_chunk_bits(chunks)
            .checked_mul(width)
            .is_some_and(|n| n <= src.len()),
        "source compaction range exceeds buffer"
    );
    assert!(
        chunks
            .count_ones()
            .checked_mul(width)
            .is_some_and(|n| n <= dst.len()),
        "destination compaction range exceeds buffer"
    );
    // SAFETY: [local] `src` and `dst` are disjoint and verified for `total * width`
    // and `selected * width` bytes respectively.
    #[expect(
        unsafe_code,
        reason = "entry-checked out-of-place fixed-width byte compaction"
    )]
    unsafe {
        dispatch_compact(width, src.as_ptr(), chunks, dst.as_mut_ptr())
    }
}

/// Appends `chunks`'s selected elements from `src` directly into `out`'s
/// reserved spare capacity without pre-zeroing, returning the number written.
///
/// # Panics
///
/// Panics if `bits > src.len()` or `chunks.count_ones() > out.capacity() - out.len()`.
#[inline]
pub(crate) fn extend_compacted<T: Copy>(
    src: &[T],
    chunks: &BitChunks<'_>,
    out: &mut Vec<T>,
) -> usize {
    assert!(
        checked_chunk_bits(chunks) <= src.len(),
        "source range exceeds slice"
    );
    let selected = chunks.count_ones();
    let base = out.len();
    assert!(
        out.capacity() - base >= selected,
        "destination spare capacity insufficient"
    );
    // SAFETY: [local] `src` and `out` are disjoint, `src` holds at least `bits`
    // elements, `out` has `>= selected` spare slots, and `compact_unaligned`
    // initializes exactly `selected` contiguous `T` slots at `out.as_mut_ptr().add(base)`.
    #[expect(
        unsafe_code,
        reason = "entry-checked out-of-place bitmask compaction into Vec spare capacity"
    )]
    unsafe {
        let written = compact_unaligned::<T>(
            src.as_ptr().cast::<u8>(),
            chunks,
            out.as_mut_ptr().add(base).cast::<u8>(),
        );
        debug_assert_eq!(written, selected);
        out.set_len(base + written);
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_helpers_match_reference_across_widths() {
        let mask_bytes: [u8; 27] = [
            0xAA, 0x55, 0x0F, 0xF0, 0xFF, 0x00, 0x33, 0xCC, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFF, 0x11, 0x22, 0x44, 0x88, 0x01, 0x80, 0x7E, 0xE7, 0x5A, 0xA5, 0x03,
        ];
        let total = 210usize;
        let chunks = BitChunks::new(&mask_bytes, 3, total);
        let expected_idx: Vec<usize> = (0..total)
            .filter(|&i| (mask_bytes[(i + 3) / 8] >> ((i + 3) % 8)) & 1 != 0)
            .collect();
        assert_eq!(chunks.count_ones(), expected_idx.len());

        for width in [1usize, 2, 4, 8, 16, 32] {
            let src: Vec<u8> = (0..total * width)
                .map(|i| ((i * 29 + width * 13) & 0xFF) as u8)
                .collect();
            let expected: Vec<u8> = expected_idx
                .iter()
                .flat_map(|&i| src[i * width..(i + 1) * width].iter().copied())
                .collect();

            let mut dst = vec![0u8; expected.len()];
            let n = compact_bytes_into(&src, width, &chunks, &mut dst);
            assert_eq!(n, expected_idx.len());
            assert_eq!(dst, expected);

            let mut inplace = src.clone();
            let n2 = compact_bytes_in_place(&mut inplace, width, 0, &chunks);
            assert_eq!(n2, expected_idx.len());
            assert_eq!(&inplace[..expected.len()], expected.as_slice());

            let pad = 7usize;
            let mut padded = vec![0xEEu8; pad * width];
            padded.extend_from_slice(&src);
            let n3 = compact_bytes_in_place(&mut padded, width, pad, &chunks);
            assert_eq!(n3, expected_idx.len());
            assert_eq!(&padded[..expected.len()], expected.as_slice());
        }

        let src_u128: Vec<u128> = (0..total as u128).map(|i| i * 0x10001 + 7).collect();
        let expected_u128: Vec<u128> = expected_idx.iter().map(|&i| src_u128[i]).collect();
        let mut out_u128 = Vec::<u128>::with_capacity(1 + expected_u128.len());
        out_u128.push(0xDEAD_BEEF);
        let n_ext = extend_compacted(&src_u128, &chunks, &mut out_u128);
        assert_eq!(n_ext, expected_u128.len());
        assert_eq!(out_u128[0], 0xDEAD_BEEF);
        assert_eq!(&out_u128[1..], expected_u128.as_slice());

        let mut short_cap = Vec::<u128>::with_capacity(expected_u128.len() - 1);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                extend_compacted(&src_u128, &chunks, &mut short_cap);
            }))
            .is_err()
        );
        assert!(short_cap.is_empty());
        let mut ok_cap = Vec::<u128>::with_capacity(expected_u128.len());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                extend_compacted(&src_u128[..total - 1], &chunks, &mut ok_cap);
            }))
            .is_err()
        );
        assert!(ok_cap.is_empty());
    }
}
