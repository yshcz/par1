//! SIMD UTF-8 validation and fused substring anchor-pair search.
//!
//! Parquet `Utf8` / `Utf8View` readers validate UTF-8 strictly across two
//! distinct memory shapes:
//!
//! - **Contiguous byte runs** ([`validate_run`]): validates a packed string
//!   buffer with a fast ASCII short-circuit and 64-byte SIMD lookup tables
//!   (AVX2 / NEON).
//! - **In-place `PLAIN` pages** ([`validate_masked_u32`]): treats sorted 4-byte
//!   `u32` length-prefix spans as ASCII zeros on the fly so an entire `PLAIN`
//!   byte-array page validates in one SIMD pass without copying strings out.
//! - **Fused predicate scanning** (`validate_masked_u32_and_find_pair*`):
//!   piggybacks two-byte anchor-pair SIMD search onto the same memory load as
//!   UTF-8 validation so `Contains` / `Like` pushdown scans raw page bytes once.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
mod lookup;
#[cfg(target_arch = "x86_64")]
mod x86;

/// The bytes that keep a 64-byte block except a masked 4-byte `u32` span
/// starting at relative offset `r` (-3..=63) within the block: the 64 bytes
/// from `64 - r` are `0xff` except at the 4-byte span. From 68 on, all 64
/// bytes are `0xff`, keeping the whole block.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
static U32_KEEP_MASK: [u8; 132] = {
    let mut keep = [0xff; 132];
    keep[64] = 0;
    keep[65] = 0;
    keep[66] = 0;
    keep[67] = 0;
    keep
};

/// Returns whether the contiguous byte span is valid UTF-8.
///
/// This does not check internal value boundaries. To use the result for
/// several values, callers must guarantee each boundary is a character
/// boundary, for example by placing ASCII separators between the values.
#[inline]
pub fn validate_run(data: &[u8]) -> bool {
    // NEON can check ASCII and UTF-8 from the same load for a single block.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if data.len() == 64 {
        return aarch64::validate(data);
    }
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 64 {
        if let Ok(block) = <&[u8; 64]>::try_from(data) {
            return block.is_ascii() || x86::validate_64_non_ascii(block);
        }
        return x86::validate_large(data);
    }
    data.is_ascii() || validate(data)
}

/// Returns whether every unmasked span of `data` is valid UTF-8, treating each
/// 4-byte `u32` starting at an offset in `masked` as ASCII: [`validate_run`]
/// of the bytes before the first masked span, between each two, and after the
/// last. Overlapping masked spans merge. Returns `false` unless `masked` is
/// sorted.
///
/// Treating masked 4-byte spans as ASCII gives the same answer, as ASCII can
/// neither continue nor start a multi-byte character, so `masked` can hold the
/// offsets of PLAIN byte-array length prefixes whose bytes are not all ASCII,
/// letting a run of values be validated in one pass.
#[inline]
pub fn validate_masked_u32(data: &[u8], masked: &[usize]) -> bool {
    if masked.is_empty() {
        return validate_run(data);
    }
    if !masked.is_sorted() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
        return unsafe { x86::validate_masked_u32_avx2(data, masked) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if data.len() >= 64 {
        #[expect(unsafe_code, reason = "NEON target_feature dispatch")]
        // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
        return unsafe { aarch64::validate_masked_u32_neon(data, masked) };
    }
    validate_spans(data, masked)
}

/// Appends to `hits`, in strictly ascending order, every byte index `pos` such
/// that `pos + delta < data.len()`, `data[pos] == c0`, and
/// `data[pos + delta] == c1`.
#[inline]
pub fn find_pair(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    let limit = data.len() - delta;
    #[cfg(target_arch = "x86_64")]
    {
        if limit >= 64 && std::arch::is_x86_feature_detected!("avx2") {
            #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
            // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
            unsafe {
                x86::find_pair_avx2(data, c0, c1, delta, hits)
            };
            return;
        }
        if limit >= 16 {
            x86::find_pair_sse2(data, c0, c1, delta, hits);
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if limit >= 64 {
        #[expect(unsafe_code, reason = "NEON target_feature dispatch")]
        // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
        unsafe {
            aarch64::find_pair_neon(data, c0, c1, delta, hits)
        };
        return;
    }
    find_pair_scalar(data, 0, c0, c1, delta, hits);
}

/// Validates UTF-8 across the unmasked spans of `data` outside 4-byte `masked`
/// offsets (identical to [`validate_masked_u32`]) and appends to `hits`, in
/// strictly ascending order, every byte index `pos` such that
/// `pos + delta < data.len()`, `data[pos] == c0`, and `data[pos + delta] == c1`,
/// using a single SIMD load pass over `data` when hardware SIMD is available.
///
/// Pair matches are checked against the raw bytes of `data` (before masking),
/// so `hits` is identical to [`find_pair`] whenever this function returns
/// `true`. If it returns `false` (invalid UTF-8 or unsorted `masked`), `hits`
/// may contain partial results from earlier blocks and must be ignored.
#[inline]
pub fn validate_masked_u32_and_find_pair(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    if !masked.is_sorted() {
        return false;
    }
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return validate_masked_u32(data, masked);
    }
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
        return unsafe {
            x86::validate_masked_u32_and_find_pair_avx2(data, masked, c0, c1, delta, hits)
        };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if data.len() >= 64 {
        #[expect(unsafe_code, reason = "NEON target_feature dispatch")]
        // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
        return unsafe {
            aarch64::validate_masked_u32_and_find_pair_neon(data, masked, c0, c1, delta, hits)
        };
    }
    if !validate_masked_u32(data, masked) {
        return false;
    }
    find_pair(data, c0, c1, delta, hits);
    true
}

/// Copies a nonempty tail shorter than 64 bytes into a zero-padded 64-byte
/// block using at most two fixed-width moves so LLVM inlines the copy without
/// calling `libc` `memcpy` or spilling live SIMD state.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline]
fn pad_tail(tail: &[u8]) -> [u8; 64] {
    #[inline(always)]
    fn copy_ends<const WIDTH: usize>(dst: &mut [u8; 64], src: &[u8]) {
        let last = src.len() - WIDTH;
        dst[..WIDTH].copy_from_slice(&src[..WIDTH]);
        dst[last..src.len()].copy_from_slice(&src[last..]);
    }

    let mut padded = [0; 64];
    match tail.len() {
        32..=63 => copy_ends::<32>(&mut padded, tail),
        16..=31 => copy_ends::<16>(&mut padded, tail),
        8..=15 => copy_ends::<8>(&mut padded, tail),
        4..=7 => copy_ends::<4>(&mut padded, tail),
        2..=3 => copy_ends::<2>(&mut padded, tail),
        1 => padded[0] = tail[0],
        _ => debug_assert!(tail.is_empty()),
    }
    padded
}

/// Verifies candidate match positions marked in `mask` starting at `base`
/// against `needle`, returning the lowest matching index in `haystack`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline(always)]
fn verify_subslice_mask(
    haystack: &[u8],
    needle: &[u8],
    base: usize,
    mut mask: u32,
) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 1 {
        return (mask != 0).then(|| base + mask.trailing_zeros() as usize);
    }
    while mask != 0 {
        let tz = mask.trailing_zeros() as usize;
        let cand = base + tz;
        if haystack[cand..cand + nlen] == *needle {
            return Some(cand);
        }
        mask &= mask - 1;
    }
    None
}

/// Pre-dispatched SIMD two-byte substring finder.
///
/// Construct once per needle (e.g. when compiling a filter) so runtime CPU
/// feature detection runs once rather than on every row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubsliceMatcher {
    offset: usize,
    delta: usize,
    #[cfg(target_arch = "x86_64")]
    use_avx2: bool,
}

impl SubsliceMatcher {
    /// Creates a matcher for a needle with anchor pair `(offset, offset + delta)`.
    #[inline]
    pub fn new(offset: usize, delta: usize) -> Self {
        Self {
            offset,
            delta,
            #[cfg(target_arch = "x86_64")]
            use_avx2: std::arch::is_x86_feature_detected!("avx2"),
        }
    }

    /// Returns the first byte index where `needle` occurs in `haystack`, using
    /// SIMD pair prefiltering on `needle[offset]` and `needle[offset + delta]`
    /// with zero heap allocation.
    ///
    /// # Panics
    /// Panics if `needle` is non-empty and `offset + delta >= needle.len()`.
    #[inline]
    pub fn find(self, haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() {
            return Some(0);
        }
        assert!(
            self.offset
                .checked_add(self.delta)
                .is_some_and(|e| e < needle.len()),
            "anchor pair offset + delta out of needle bounds"
        );
        if haystack.len() < needle.len() {
            return None;
        }
        let count = haystack.len() - needle.len() + 1;
        #[cfg(target_arch = "x86_64")]
        {
            if count >= 32 && self.use_avx2 {
                #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
                // SAFETY: [cpu-feature] `self.use_avx2` confirmed AVX2 support at construction.
                return unsafe {
                    x86::find_subslice_pair_avx2(haystack, needle, self.offset, self.delta)
                };
            }
            if count >= 16 {
                return x86::find_subslice_pair_sse2(haystack, needle, self.offset, self.delta);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if count >= 16 {
            #[expect(unsafe_code, reason = "NEON target_feature dispatch")]
            // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
            return unsafe {
                aarch64::find_subslice_pair_neon(haystack, needle, self.offset, self.delta)
            };
        }
        find_subslice_pair_scalar(haystack, needle, self.offset, self.delta)
    }
}

/// Returns the first byte index where `needle` occurs in `haystack`, using
/// SIMD pair prefiltering on `needle[offset]` and `needle[offset + delta]`
/// with zero heap allocation.
///
/// For repeated searches across many rows, prefer [`SubsliceMatcher`] so
/// runtime feature detection is hoisted out of the per-row loop.
///
/// # Panics
/// Panics if `needle` is non-empty and `offset + delta >= needle.len()`.
#[inline]
pub fn find_subslice_pair(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    SubsliceMatcher::new(offset, delta).find(haystack, needle)
}

#[inline]
fn find_subslice_pair_scalar(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if haystack.len() < nlen {
        return None;
    }
    let c0 = needle[offset];
    if nlen == 1 {
        return haystack.iter().position(|&b| b == c0);
    }
    let c1 = needle[offset + delta];
    let count = haystack.len() - nlen + 1;
    let s0 = &haystack[offset..offset + count];
    let s1 = &haystack[offset + delta..offset + delta + count];
    for i in 0..count {
        if s0[i] == c0 && s1[i] == c1 && haystack[i..i + nlen] == *needle {
            return Some(i);
        }
    }
    None
}

/// Scalar fallback for [`find_pair`] starting at `start`.
#[inline]
fn find_pair_scalar(
    data: &[u8],
    start: usize,
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    let limit = data.len() - delta;
    if start >= limit {
        return;
    }
    if delta == 0 {
        for (i, &b) in data[start..limit].iter().enumerate() {
            if b == c0 {
                hits.push(start + i);
            }
        }
    } else {
        let s0 = &data[start..limit];
        let s1 = &data[start + delta..limit + delta];
        for i in 0..s0.len() {
            if s0[i] == c0 && s1[i] == c1 {
                hits.push(start + i);
            }
        }
    }
}

/// [`validate_masked_u32`], one [`validate_run`] per unmasked span.
fn validate_spans(data: &[u8], masked: &[usize]) -> bool {
    let mut start = 0;
    for &offset in masked {
        let end = offset.min(data.len());
        if start < end && !validate_run(&data[start..end]) {
            return false;
        }
        start = start.max(offset.saturating_add(4).min(data.len()));
    }
    validate_run(&data[start..])
}

/// Validates a bulk run after the caller's ASCII fast path.
///
/// This does not check that any internal value boundaries are character
/// boundaries. Callers validating concatenated values must check those too.
#[inline]
pub(crate) fn validate(data: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    return x86::validate(data);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    return aarch64::validate(data);
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    std::str::from_utf8(data).is_ok()
}

#[cfg(test)]
#[cfg_attr(
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ),
    expect(
        unsafe_code,
        reason = "tests invoke SIMD target_feature entry points directly"
    )
)]
mod tests {
    use super::*;
    use crate::test_sizes::{lengths, or_miri};

    fn compare(data: &[u8]) {
        let expected = std::str::from_utf8(data).is_ok();
        assert_eq!(validate(data), expected, "length {}: {data:?}", data.len());
        assert_eq!(
            validate_run(data),
            expected,
            "length {}: {data:?}",
            data.len()
        );
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
            let actual = unsafe { aarch64::validate_neon(data) };
            assert_eq!(actual, expected, "NEON, length {}: {data:?}", data.len());
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available, including for lengths that dispatch
            // normally leaves to the scalar validator.
            let actual = unsafe { x86::validate_avx2(data) };
            assert_eq!(actual, expected, "AVX2, length {}: {data:?}", data.len());
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 is available even when dispatch favors another backend.
            let actual = unsafe { x86::validate_sse42(data) };
            assert_eq!(actual, expected, "SSE4.2, length {}: {data:?}", data.len());
        }
    }

    #[test]
    fn lengths_and_unaligned_slices_match_std() {
        let mixed: Vec<_> = "Hello한글日本語🦀 café🍣\n"
            .bytes()
            .cycle()
            .take(4200)
            .collect();
        let offsets = or_miri(&[0, 1, 2, 3, 7, 15, 16, 31][..], &[0, 1, 15, 16, 31][..]);
        let long = or_miri(4095..=4100, 4096..=4096);
        for &offset in offsets {
            let ascii = [b'_'; 4200];
            for len in lengths(0..=130).into_iter().chain(long.clone()) {
                compare(&ascii[offset..offset + len]);
                // Unaligned starts and ends may cut a character.
                compare(&mixed[offset..offset + len]);
                let mut complete = Vec::from(&ascii[..offset]);
                for ch in "Hello한글日本語🦀 café🍣\n".chars().cycle() {
                    if complete.len() + ch.len_utf8() > offset + len {
                        break;
                    }
                    let mut b = [0; 4];
                    complete.extend_from_slice(ch.encode_utf8(&mut b).as_bytes());
                }
                complete.resize(offset + len, b'!');
                compare(&complete[offset..]);
            }
        }
    }

    #[test]
    fn invalid_classes_and_scalar_limits_match_std() {
        let cases: &[&[u8]] = &[
            &[0x80],
            &[0xBF],
            &[0xC0, 0x80],
            &[0xC1, 0xBF],
            &[0xE0, 0x9F, 0xBF],
            &[0xED, 0xA0, 0x80],
            &[0xED, 0xBF, 0xBF],
            &[0xF0, 0x8F, 0xBF, 0xBF],
            &[0xF4, 0x90, 0x80, 0x80],
            &[0xF5, 0x80, 0x80, 0x80],
            &[0xFF],
            &[0xC2],
            &[0xE1, 0x80],
            &[0xF1, 0x80, 0x80],
            &[0xC2, 0x80],
            &[0xDF, 0xBF],
            &[0xE0, 0xA0, 0x80],
            &[0xED, 0x9F, 0xBF],
            &[0xEE, 0x80, 0x80],
            &[0xF0, 0x90, 0x80, 0x80],
            &[0xF4, 0x8F, 0xBF, 0xBF],
        ];
        for value in cases {
            for offset in lengths(0..96) {
                let mut data = [b'x'; 100];
                let end = offset + value.len();
                data[offset..end].copy_from_slice(value);
                compare(&data);
                compare(&data[..end]);
            }
        }
    }

    #[test]
    fn all_adjacent_byte_pairs_match_std_across_vector_boundaries() {
        const MIRI_BYTES: [u8; 16] = [
            0x00, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xc2, 0xe0, 0xed, 0xf0, 0xf4,
            0xf5, 0xff,
        ];
        fn check_pair(data: &mut [u8; 128], cut: usize, first: u8, second: u8) {
            data[cut - 1..cut + 1].copy_from_slice(&[first, second]);
            data[cut + 1..cut + 3].fill(b'a');
            compare(data);
            // Also complete the scalar when testing a possible 3- or
            // 4-byte lead. This catches falsely rejected second bytes.
            let suffix = match first {
                0xe0..=0xef => [0x80, b'a'],
                0xf0..=0xff => [0x80; 2],
                _ => return,
            };
            data[cut + 1..cut + 3].copy_from_slice(&suffix);
            compare(data);
        }
        let mut data = [b'a'; 128];
        for &cut in or_miri(&[16, 32, 48, 64][..], &[16, 32, 64][..]) {
            if cfg!(miri) {
                for first in MIRI_BYTES {
                    for second in MIRI_BYTES {
                        check_pair(&mut data, cut, first, second);
                    }
                }
            } else {
                for pair in 0..=u16::MAX {
                    let [first, second] = pair.to_le_bytes();
                    check_pair(&mut data, cut, first, second);
                }
            }
            data[cut - 1..cut + 3].fill(b'a');
        }
    }

    #[test]
    fn carry_at_end_and_across_ascii_blocks() {
        // Incomplete suffixes with either one, two or three bytes pending.
        let cases: &[&[u8]] = &[
            &[0xc2, 0x80],
            &[0xe0, 0xa0, 0x80],
            &[0xed, 0x9f, 0x80],
            &[0xf0, 0x90, 0x80, 0x80],
            &[0xf4, 0x8f, 0x80, 0x80],
        ];
        for cut in [16, 32, 64, 128] {
            for scalar in cases {
                for prefix in 1..scalar.len() {
                    let mut data = [b'a'; 256];
                    let start = cut - prefix;
                    let end = start + scalar.len();
                    data[..2].copy_from_slice(&[0xc2, 0x80]);
                    data[start..end].copy_from_slice(scalar);
                    compare(&data[..cut]);
                    compare(&data[..end]);
                    compare(&data);
                    data[193..195].copy_from_slice(&[0xc2, 0x80]);
                    compare(&data);
                    data[cut..end].fill(b'a');
                    compare(&data[..cut + 1]);
                    compare(&data);
                }
            }
        }
    }

    #[test]
    fn every_alignment_and_tail_length() {
        #[repr(align(64))]
        struct Aligned([u8; 256]);

        for offset in lengths(0..64) {
            let mut data = Aligned([b'a'; 256]);
            let input = &mut data.0[offset..offset + 128];
            // These 4-byte scalars cross both 16- and 64-byte boundaries.
            for scalar in input[1..].as_chunks_mut::<4>().0 {
                scalar.copy_from_slice("🦀".as_bytes());
            }
            for len in lengths(0..128) {
                compare(&input[..len]);
            }
        }
    }

    /// The spans outside each masked 4-byte prefix, each checked by the standard library.
    fn masked_expected(data: &[u8], masked: &[usize]) -> bool {
        let mut start = 0;
        for &offset in masked {
            let end = offset.min(data.len());
            if start < end && std::str::from_utf8(&data[start..end]).is_err() {
                return false;
            }
            start = start.max((offset + 4).min(data.len()));
        }
        std::str::from_utf8(&data[start..]).is_ok()
    }

    fn compare_masked(data: &[u8], masked: &[usize]) {
        let expected = masked_expected(data, masked);
        let ctx = || format!("length {}, masked {masked:?}: {data:?}", data.len());
        assert_eq!(validate_masked_u32(data, masked), expected, "{}", ctx());
        assert_eq!(validate_spans(data, masked), expected, "spans, {}", ctx());
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available, also for lengths that dispatch
            // leaves to the spans
            let actual = unsafe { x86::validate_masked_u32_avx2(data, masked) };
            assert_eq!(actual, expected, "AVX2, {}", ctx());
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
            let actual = unsafe { aarch64::validate_masked_u32_neon(data, masked) };
            assert_eq!(actual, expected, "NEON, {}", ctx());
        }
    }

    /// A masked 4-byte prefix at every position across 64-byte blocks, the tail
    /// and the end, of length prefixes with a byte of 128 or more, between valid
    /// characters, an unfinished one before, a stray continuation after, and a
    /// character split across the masked prefix, which must fail.
    #[test]
    fn masked_u32_at_every_position() {
        let prefixes: [[u8; 4]; 4] = [
            [0xc8, 0, 0, 0],
            [0x80, 0x01, 0, 0],
            [0xff, 0xff, 0xff, 0x7f],
            [b'a', 0x80, 0, 0],
        ];
        for len in [64, 130, 200] {
            for p in 0..=len - 4 {
                for prefix in &prefixes {
                    let mut data = vec![b'a'; len];
                    data[p..p + 4].copy_from_slice(prefix);
                    compare_masked(&data, &[p]);
                    compare_masked(&data, &[]);
                    if p >= 2 {
                        // A whole character before, then an unfinished one
                        data[p - 2..p].copy_from_slice("é".as_bytes());
                        compare_masked(&data, &[p]);
                        data[p - 1] = b'a';
                        compare_masked(&data, &[p]);
                        data[p - 2..p].copy_from_slice(&[0xe2, 0x82]);
                        compare_masked(&data, &[p]);
                    }
                    if p + 7 <= len {
                        // A whole character after, then a stray continuation
                        data[p + 4..p + 7].copy_from_slice("한".as_bytes());
                        compare_masked(&data, &[p]);
                        compare_masked(&data[..p + 7], &[p]);
                        data[p + 4] = 0xac;
                        compare_masked(&data, &[p]);
                        compare_masked(&data[..p + 5], &[p]);
                    }
                    if p + 8 <= len {
                        compare_masked(&data, &[p, p + 4]);
                    }
                    if p + 150 <= len {
                        compare_masked(&data, &[p, p + 140]);
                    }
                }
            }
        }
        // A split character across a masked 4-byte prefix never heals
        let mut data = vec![b'a'; 100];
        data[60..62].copy_from_slice(&[0xe2, 0x82]);
        data[62..66].copy_from_slice(&[0xc8, 0, 0, 0]);
        data[66] = 0xac;
        compare_masked(&data, &[62]);
        assert!(!validate_masked_u32(&data, &[62]));
    }

    /// Random values with the length prefixes of those of 128 bytes or more
    /// masked, against the spans, around the AVX2 block, the tail and
    /// one-block sizes, valid or with random bytes.
    #[test]
    fn masked_u32_between_random_values() {
        use crate::test_sizes::{StdRng, or_miri, random_bytes};
        use rand::prelude::*;

        let mut rng = StdRng::seed_from_u64(9);
        let text = "Hello한글日本語🦀 café🍣\n".repeat(40);
        for _ in 0..or_miri(3000, 40) {
            let mut data = Vec::new();
            let mut masked = Vec::new();
            for _ in 0..rng.random_range(0..12) {
                let len = [0, 3, 13, 127, 128, 191, 192, 255, 256, 384][rng.random_range(0..10)];
                let prefix = (len as u32).to_le_bytes();
                if (len as u32) & 0x8080_8080 != 0 {
                    masked.push(data.len());
                }
                data.extend_from_slice(&prefix);
                let value = match rng.random_range(0..4) {
                    0 => random_bytes(&mut rng, len),
                    _ => {
                        let at = rng.random_range(0..text.len() - len);
                        text.as_bytes()[at..at + len].to_vec()
                    }
                };
                data.extend_from_slice(&value);
            }
            compare_masked(&data, &masked);
        }
        // Unsorted masked offsets are refused, even where the spans are valid
        assert!(!validate_masked_u32(&[b'a'; 100], &[50, 10]));
        assert!(validate_masked_u32(&[b'a'; 100], &[10, 50]));
        assert!(validate_masked_u32(&[], &[0]));
    }

    fn pair_expected(data: &[u8], c0: u8, c1: u8, delta: usize) -> Vec<usize> {
        let mut out = Vec::new();
        find_pair_scalar(data, 0, c0, c1, delta, &mut out);
        out
    }

    fn compare_fused(data: &[u8], masked: &[usize], c0: u8, c1: u8, delta: usize) {
        let want_utf8 = masked.is_sorted() && masked_expected(data, masked);
        let want_hits = pair_expected(data, c0, c1, delta);

        let mut got_hits = Vec::new();
        find_pair(data, c0, c1, delta, &mut got_hits);
        assert_eq!(
            got_hits,
            want_hits,
            "find_pair len={} delta={delta} c0={c0:#x} c1={c1:#x}",
            data.len()
        );

        let mut fused_hits = Vec::new();
        let ok = validate_masked_u32_and_find_pair(data, masked, c0, c1, delta, &mut fused_hits);
        assert_eq!(
            ok,
            want_utf8,
            "fused utf8 len={} delta={delta} masked={masked:?}",
            data.len()
        );
        if ok {
            assert_eq!(
                fused_hits,
                want_hits,
                "fused hits len={} delta={delta} c0={c0:#x} c1={c1:#x}",
                data.len()
            );
        }

        #[cfg(target_arch = "x86_64")]
        {
            let mut sse_hits = Vec::new();
            x86::find_pair_sse2(data, c0, c1, delta, &mut sse_hits);
            assert_eq!(sse_hits, want_hits, "SSE2 find_pair len={}", data.len());
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut avx_hits = Vec::new();
                // SAFETY: runtime detection confirmed AVX2 above.
                unsafe { x86::find_pair_avx2(data, c0, c1, delta, &mut avx_hits) };
                assert_eq!(avx_hits, want_hits, "AVX2 find_pair len={}", data.len());
                if masked.is_sorted() {
                    let mut avx_fused = Vec::new();
                    // SAFETY: runtime detection confirmed AVX2 above.
                    let avx_ok = unsafe {
                        x86::validate_masked_u32_and_find_pair_avx2(
                            data,
                            masked,
                            c0,
                            c1,
                            delta,
                            &mut avx_fused,
                        )
                    };
                    assert_eq!(avx_ok, want_utf8, "AVX2 fused utf8 len={}", data.len());
                    if avx_ok {
                        assert_eq!(avx_fused, want_hits, "AVX2 fused hits len={}", data.len());
                    }
                }
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            let mut neon_hits = Vec::new();
            // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
            unsafe { aarch64::find_pair_neon(data, c0, c1, delta, &mut neon_hits) };
            assert_eq!(neon_hits, want_hits, "NEON find_pair len={}", data.len());
            if masked.is_sorted() {
                let mut neon_fused = Vec::new();
                // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
                let neon_ok = unsafe {
                    aarch64::validate_masked_u32_and_find_pair_neon(
                        data,
                        masked,
                        c0,
                        c1,
                        delta,
                        &mut neon_fused,
                    )
                };
                assert_eq!(neon_ok, want_utf8, "NEON fused utf8 len={}", data.len());
                if neon_ok {
                    assert_eq!(neon_fused, want_hits, "NEON fused hits len={}", data.len());
                }
            }
        }
    }

    #[test]
    fn find_pair_and_fused_validate_match_scalar_across_boundaries() {
        let base = "https://www.google.com/search?q=Привет_Google_🦀_google_end\n".repeat(6);
        let bytes = base.as_bytes();
        for len in [
            0, 1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 67, 127, 128, 129, 191, 192, 193, 255,
            256, 260,
        ] {
            let slice = &bytes[..len];
            for delta in [0, 1, 2, 3, 5, 15, 16, 31, 32, 63, 64, 65, 100] {
                compare_fused(slice, &[], b'g', b'g', delta);
                compare_fused(slice, &[], b'G', b'g', delta);
            }
        }

        // Masked prefixes containing 0x00 and invalid UTF-8 bytes must not
        // synthesize false pair hits for `0x00` or fail UTF-8 validation.
        let mut with_masked = vec![b'x'; 220];
        with_masked[10..16].copy_from_slice(b"google");
        with_masked[62..66].copy_from_slice(&[0xc8, 0x00, 0x00, 0x00]); // straddles 64B boundary
        with_masked[66..78].copy_from_slice("Привет".as_bytes());
        with_masked[128..134].copy_from_slice(b"google");
        with_masked[190..194].copy_from_slice(&[0x80, 0x01, 0x00, 0x00]); // straddles 192B boundary
        with_masked[210..216].copy_from_slice(b"google");
        let masked = [62, 190];
        for (c0, c1, delta) in [
            (b'g', b'g', 3),
            (b'g', b'e', 5),
            (0x00, 0x00, 0),
            (0x00, 0x00, 1),
            (b'g', b'x', 0),
        ] {
            compare_fused(&with_masked, &masked, c0, c1, delta);
        }

        // Invalid UTF-8 after a matching block must still return `false`.
        let mut bad = with_masked.clone();
        bad[150] = 0xff;
        compare_fused(&bad, &masked, b'g', b'g', 3);

        // Unsorted masked offsets return `false`.
        compare_fused(&with_masked, &[190, 62], b'g', b'g', 3);
    }

    #[test]
    fn find_subslice_pair_matches_scalar_across_lengths_and_false_positives() {
        fn check(haystack: &[u8], needle: &[u8], offset: usize, delta: usize) {
            let expected = find_subslice_pair_scalar(haystack, needle, offset, delta);
            assert_eq!(
                find_subslice_pair(haystack, needle, offset, delta),
                expected,
                "dispatch hlen={} nlen={} off={offset} delta={delta}",
                haystack.len(),
                needle.len()
            );
            assert_eq!(
                SubsliceMatcher::new(offset, delta).find(haystack, needle),
                expected,
                "SubsliceMatcher hlen={} nlen={} off={offset} delta={delta}",
                haystack.len(),
                needle.len()
            );
            let count = haystack.len().saturating_sub(needle.len()) + 1;
            #[cfg(target_arch = "x86_64")]
            if !needle.is_empty() && haystack.len() >= needle.len() {
                if count >= 16 {
                    let actual = x86::find_subslice_pair_sse2(haystack, needle, offset, delta);
                    assert_eq!(
                        actual,
                        expected,
                        "SSE2 hlen={} nlen={}",
                        haystack.len(),
                        needle.len()
                    );
                }
                if count >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: runtime detection confirmed AVX2 above.
                    let actual =
                        unsafe { x86::find_subslice_pair_avx2(haystack, needle, offset, delta) };
                    assert_eq!(
                        actual,
                        expected,
                        "AVX2 hlen={} nlen={}",
                        haystack.len(),
                        needle.len()
                    );
                }
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if !needle.is_empty() && haystack.len() >= needle.len() && count >= 16 {
                // SAFETY: [cpu-feature] NEON is enabled by target_feature cfg.
                let actual =
                    unsafe { aarch64::find_subslice_pair_neon(haystack, needle, offset, delta) };
                assert_eq!(
                    actual,
                    expected,
                    "NEON hlen={} nlen={}",
                    haystack.len(),
                    needle.len()
                );
            }
        }

        // Empty needle & short haystacks.
        check(b"", b"", 0, 0);
        check(b"abc", b"", 0, 0);
        check(b"ab", b"abc", 0, 2);

        // False-positive pair ("g..g") before real match ("google") at every position
        // across 16B / 32B / 64B boundaries, plus 1-byte and nonzero-offset needles.
        for hlen in [
            1, 6, 15, 16, 17, 20, 21, 22, 31, 32, 33, 37, 38, 63, 64, 65, 80, 129,
        ] {
            let mut hay = vec![b'x'; hlen];
            // Seed false-positive pair hits near boundaries.
            for fp in [0usize, 14, 15, 30, 31, 45, 62] {
                if fp + 6 <= hlen {
                    hay[fp..fp + 6].copy_from_slice(b"g12g34");
                }
            }
            check(&hay, b"google", 0, 3);
            check(&hay, b"z", 0, 0);
            check(&hay, b"abg12g", 2, 3);
            if hlen >= 6 {
                for pos in [0, (hlen - 6) / 2, hlen - 6] {
                    let mut h = hay.clone();
                    h[pos..pos + 6].copy_from_slice(b"google");
                    check(&h, b"google", 0, 3);
                    check(&h, b"google", 0, 5);
                    check(&h, b"google", 3, 2);
                }
            }
            if hlen >= 1 {
                for pos in [0, hlen / 2, hlen - 1] {
                    let mut h = hay.clone();
                    h[pos] = b'Z';
                    check(&h, b"Z", 0, 0);
                }
            }
        }
    }

    #[test]
    fn fused_validate_and_find_pair_random_values() {
        use crate::test_sizes::{StdRng, or_miri, random_bytes};
        use rand::prelude::*;

        let mut rng = StdRng::seed_from_u64(42);
        let text = "Hello한글google日本語Google🦀 café🍣\n".repeat(40);
        for _ in 0..or_miri(2000, 30) {
            let mut data = Vec::new();
            let mut masked = Vec::new();
            for _ in 0..rng.random_range(0..12) {
                let len = [0, 3, 13, 127, 128, 191, 192, 255, 256, 384][rng.random_range(0..10)];
                let prefix = (len as u32).to_le_bytes();
                if (len as u32) & 0x8080_8080 != 0 {
                    masked.push(data.len());
                }
                data.extend_from_slice(&prefix);
                let value = match rng.random_range(0..4) {
                    0 => random_bytes(&mut rng, len),
                    _ => {
                        let at = rng.random_range(0..text.len() - len);
                        text.as_bytes()[at..at + len].to_vec()
                    }
                };
                data.extend_from_slice(&value);
            }
            let (c0, c1, delta) = [
                (b'g', b'g', 3),
                (b'G', b'g', 3),
                (b'e', b'l', 1),
                (0x00, 0x00, 0),
                (b'g', b'e', 5),
            ][rng.random_range(0..5)];
            compare_fused(&data, &masked, c0, c1, delta);
        }
    }

    #[test]
    fn masked_u32_near_usize_max_do_not_wrap_into_block() {
        for len in [64usize, 65, 128, 131] {
            for bad_pos in [0usize, 1, 2, 3, 63, 64] {
                if bad_pos >= len {
                    continue;
                }
                let mut data = vec![b'a'; len];
                data[bad_pos] = 0xff;
                for offset in [
                    usize::MAX,
                    usize::MAX - 1,
                    usize::MAX - 2,
                    usize::MAX - 3,
                    usize::MAX - 64,
                    usize::MAX - 128,
                ] {
                    assert!(!validate_spans(&data, &[offset]));
                    compare_masked(&data, &[offset]);
                    assert!(
                        !validate_masked_u32(&data, &[offset]),
                        "len={len} bad_pos={bad_pos} offset={offset:#x}"
                    );
                    compare_fused(&data, &[offset], b'a', b'a', 1);
                }
                compare_masked(&data, &[usize::MAX - 2, usize::MAX - 1, usize::MAX]);
                compare_fused(&data, &[usize::MAX - 2, usize::MAX], b'a', b'a', 1);
            }
        }
    }

    #[test]
    fn unaligned_starts_match_scalar_for_masked_u32_and_pair_search() {
        let mut backing = Vec::new();
        backing.extend_from_slice(&[b'p'; 32]);
        let payload =
            "https://www.google.com/search?q=Привет_google_🦀_end_1234567890_google\n".repeat(4);
        backing.extend_from_slice(payload.as_bytes());
        backing.extend_from_slice(&[b'q'; 32]);

        for start in 0..32usize {
            let slice = &backing[start..start + 195];
            let mut with_masked = slice.to_vec();
            with_masked[62..66].copy_from_slice(&[0xff, 0xfe, 0x80, 0x00]);
            // Verify on an unaligned view into a padded allocation too.
            let mut padded = vec![b'z'; start];
            padded.extend_from_slice(&with_masked);
            let unaligned = &padded[start..];

            compare_masked(unaligned, &[62]);
            compare_fused(unaligned, &[62], b'g', b'g', 3);
            compare_fused(unaligned, &[62], b'g', b'e', 5);
            compare_fused(unaligned, &[], b'g', b'g', 3);

            for (needle, offset, delta) in [
                (b"google".as_slice(), 0, 3),
                (b"google".as_slice(), 0, 5),
                (b"search?q=".as_slice(), 2, 4),
                (b"z".as_slice(), 0, 0),
                (b"q".as_slice(), 0, 0),
            ] {
                let expected = find_subslice_pair_scalar(slice, needle, offset, delta);
                assert_eq!(
                    find_subslice_pair(slice, needle, offset, delta),
                    expected,
                    "start={start} needle={needle:?}"
                );
            }
        }
    }
}
