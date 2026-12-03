//! Boolean UTF-8 validation of contiguous runs of bytes.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
mod lookup;
#[cfg(target_arch = "x86_64")]
mod x86;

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
}
