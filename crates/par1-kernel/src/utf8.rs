//! Boolean UTF-8 validation (contiguous runs and 4-byte masked-u32 runs).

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
        // SAFETY: the feature check confirms AVX2 support
        return unsafe { x86::validate_masked_u32_avx2(data, masked) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if data.len() >= 64 {
        // SAFETY: NEON is enabled by target_feature cfg
        return unsafe { aarch64::validate_masked_u32_neon(data, masked) };
    }
    validate_spans(data, masked)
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
            // SAFETY: this build has NEON, so the backend can be called
            // directly even for lengths normally sent to the scalar path.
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
            // SAFETY: NEON is enabled by target_feature cfg.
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
                }
                compare_masked(&data, &[usize::MAX - 2, usize::MAX - 1, usize::MAX]);
            }
        }
    }
}
