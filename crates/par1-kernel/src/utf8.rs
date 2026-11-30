//! Boolean UTF-8 validation of contiguous runs of bytes.

#[inline]
pub(crate) fn validate_run(data: &[u8]) -> bool {
    data.is_ascii() || validate(data)
}

/// Validates a bulk run after the caller's ASCII fast path.
///
/// This does not check that any internal value boundaries are character
/// boundaries. Callers validating concatenated values must check those too.
#[inline]
pub(crate) fn validate(data: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { validate_avx2(data) };
    }
    std::str::from_utf8(data).is_ok()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn validate_avx2(data: &[u8]) -> bool {
    use std::arch::x86_64::*;

    let mut pos = 0;
    let mut carry = 0;
    while data.len() - pos > 32 {
        // SAFETY: the loop guard proves both overlapping 32-byte loads
        // at `pos` and `pos + 1` stay in the slice. Neither requires alignment.
        let (bytes, next) = unsafe {
            let p = data.as_ptr().add(pos);
            (
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(1).cast()),
            )
        };
        let high = _mm256_movemask_epi8(bytes) as u32;
        if high == 0 && carry == 0 {
            pos += 32;
            continue;
        }
        let gt = |a, b| _mm256_cmpgt_epi8(a, b);
        let eq = |a, b| _mm256_cmpeq_epi8(a, b);
        let splat = |v: u8| _mm256_set1_epi8(v as i8);
        let mask = |v| _mm256_movemask_epi8(v) as u32;

        // Signed byte comparisons put 80..BF below C0, and ASCII above FF.
        // First verify the exact positions of all continuation bytes. Bits
        // shifted beyond this block describe required bytes in the next one.
        let cont = mask(gt(splat(0xC0), bytes));
        let lead = high ^ cont;
        let lead3 = lead & mask(gt(bytes, splat(0xDF)));
        let lead4 = lead3 & mask(gt(bytes, splat(0xEF)));
        let expected =
            carry | (u64::from(lead) << 1) | (u64::from(lead3) << 2) | (u64::from(lead4) << 3);
        if expected as u32 != cont {
            return false;
        }
        carry = expected >> 32;

        // C0/C1 always overencode; F5..FF cannot begin a Unicode scalar.
        let invalid_lead = eq(_mm256_and_si256(bytes, splat(0xFE)), splat(0xC0));
        let too_high = mask(gt(bytes, splat(0xF4))) & high;
        if mask(invalid_lead) | too_high != 0 {
            return false;
        }

        // The second byte must eliminate overlongs, surrogates and values
        // beyond U+10FFFF. `next` gives the second byte beside each lead,
        // including at the last position of this block.
        let e0 = _mm256_and_si256(eq(bytes, splat(0xE0)), gt(splat(0xA0), next));
        let ed = _mm256_and_si256(eq(bytes, splat(0xED)), gt(next, splat(0x9F)));
        let f0 = _mm256_and_si256(eq(bytes, splat(0xF0)), gt(splat(0x90), next));
        let f4 = _mm256_and_si256(eq(bytes, splat(0xF4)), gt(next, splat(0x8F)));
        let bad = _mm256_or_si256(_mm256_or_si256(e0, ed), _mm256_or_si256(f0, f4));
        if mask(bad) != 0 {
            return false;
        }
        pos += 32;
    }

    // Validate the remaining bytes from a character boundary. Any pending
    // continuation belongs to the last lead, at most three bytes behind.
    if carry != 0 {
        pos -= 1;
        while data[pos] & 0xC0 == 0x80 {
            pos -= 1;
        }
    }
    std::str::from_utf8(&data[pos..]).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(data: &[u8]) {
        let expected = std::str::from_utf8(data).is_ok();
        assert_eq!(
            validate_run(data),
            expected,
            "length {}: {data:?}",
            data.len()
        );
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available, including for lengths that dispatch
            // normally leaves to the scalar validator.
            let actual = unsafe { validate_avx2(data) };
            assert_eq!(actual, expected, "length {}: {data:?}", data.len());
        }
    }

    #[test]
    fn lengths_and_unaligned_slices_match_std() {
        let mixed: Vec<_> = "Hello한글日本語🦀 café🍣\n"
            .bytes()
            .cycle()
            .take(4200)
            .collect();
        for offset in [0, 1, 2, 3, 7, 15, 16, 31] {
            let ascii = [b'_'; 4200];
            for len in (0..=130).chain(4095..=4100) {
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
            for offset in 0..96 {
                let mut data = [b'x'; 100];
                let end = offset + value.len();
                data[offset..end].copy_from_slice(value);
                compare(&data);
                compare(&data[..end]);
            }
        }
    }

    #[test]
    fn all_adjacent_byte_pairs_match_std_across_a_block() {
        let mut data = [b'a'; 66];
        for pair in 0..=u16::MAX {
            data[31..33].copy_from_slice(&pair.to_le_bytes());
            compare(&data);
        }
    }
}
