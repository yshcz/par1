//! Register-resident bitset predicate matching for small (`<= 64`-entry)
//! dictionaries.

/// Evaluates whether each dictionary key in `keys` (`keys.len() <= 64`, every
/// key `< 64`) has its bit set in `mask`, returning a packed little-endian
/// 64-bit bitmap with bit `i` set iff `(mask >> keys[i]) & 1 != 0`.
///
/// Bits at positions `>= keys.len()` are zero. Callers must validate that
/// every key is `< 64`; output bits for keys `>= 64` are unspecified (and
/// checked by `debug_assert!` in debug builds).
///
/// # Panics
///
/// Panics if `keys.len() > 64`.
#[inline]
pub fn match_keys_bitset64(keys: &[u32], mask: u64) -> u64 {
    assert!(
        keys.len() <= 64,
        "match_keys_bitset64 accepts at most 64 keys, got {}",
        keys.len()
    );
    debug_assert!(keys.iter().all(|&k| k < 64));
    #[cfg(target_arch = "x86_64")]
    {
        if keys.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked immediately above.
            return unsafe { match_keys_bitset64_avx2(keys, mask) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if keys.len() >= 16 {
            return match_keys_bitset64_neon(keys, mask);
        }
    }
    match_keys_bitset64_scalar(keys, mask)
}

/// Evaluates `keys` (every key `< 64`) in 64-key blocks against `mask`,
/// writing `keys.len().div_ceil(64)` packed little-endian 64-bit result words
/// into `out`.
///
/// Checks CPU feature availability once per call instead of per block.
/// Callers must validate that every key is `< 64`; output bits for keys
/// `>= 64` are unspecified (and checked by `debug_assert!` in debug builds).
///
/// # Panics
///
/// Panics if `out.len() < keys.len().div_ceil(64)`.
pub fn match_keys_bitset64_words(keys: &[u32], mask: u64, out: &mut [u64]) {
    let need = keys.len().div_ceil(64);
    assert!(
        out.len() >= need,
        "output word slice of {} words is shorter than required {need}",
        out.len()
    );
    debug_assert!(keys.iter().all(|&k| k < 64));
    if keys.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if keys.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked once above; `out.len() >= need`.
            unsafe {
                match_keys_bitset64_words_avx2(keys, mask, &mut out[..need]);
            }
            return;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        for (dst, chunk) in out[..need].iter_mut().zip(keys.chunks(64)) {
            *dst = if chunk.len() >= 16 {
                match_keys_bitset64_neon(chunk, mask)
            } else {
                match_keys_bitset64_scalar(chunk, mask)
            };
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    for (dst, chunk) in out[..need].iter_mut().zip(keys.chunks(64)) {
        *dst = match_keys_bitset64_scalar(chunk, mask);
    }
}

/// Portable scalar fallback for up to 64 keys (`< 64`).
#[inline]
fn match_keys_bitset64_scalar(keys: &[u32], mask: u64) -> u64 {
    debug_assert!(keys.len() <= 64);
    debug_assert!(keys.iter().all(|&k| k < 64));
    let mut out = 0u64;
    for (i, &k) in keys.iter().enumerate() {
        debug_assert!(k < 64);
        out |= ((mask >> (k & 63)) & 1) << i;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn match_keys_bitset64_words_avx2(keys: &[u32], mask: u64, out: &mut [u64]) {
    use std::arch::x86_64::{
        _mm256_set1_epi8, _mm256_set1_epi64x, _mm256_setr_epi8, _mm256_setr_epi32,
    };

    debug_assert!(keys.iter().all(|&k| k < 64));
    let mask_lut = _mm256_set1_epi64x(mask as i64);
    let bit_lut = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0, //
        1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let low3 = _mm256_set1_epi8(0x07);
    let fix_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    let (full, tail) = keys.as_chunks::<64>();
    for (dst, block) in out.iter_mut().zip(full) {
        // SAFETY: AVX2 is active and `block` has 64 keys (`2 * 32`).
        let lo = unsafe { eval32_avx2(block.as_ptr(), mask_lut, bit_lut, low3, fix_order) as u64 };
        // SAFETY: `block[32..64]` has 32 keys.
        let hi = unsafe {
            eval32_avx2(block.as_ptr().add(32), mask_lut, bit_lut, low3, fix_order) as u64
        };
        *dst = lo | (hi << 32);
    }
    if !tail.is_empty() {
        let last = &mut out[full.len()];
        if tail.len() >= 32 {
            // SAFETY: `tail` has at least 32 keys.
            let lo =
                unsafe { eval32_avx2(tail.as_ptr(), mask_lut, bit_lut, low3, fix_order) as u64 };
            let hi = match_keys_bitset64_scalar(&tail[32..], mask);
            *last = lo | (hi << 32);
        } else {
            *last = match_keys_bitset64_scalar(tail, mask);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn match_keys_bitset64_avx2(keys: &[u32], mask: u64) -> u64 {
    let mut out = [0u64; 1];
    // SAFETY: AVX2 is active and `keys.len() <= 64`, so 1 output word suffices.
    unsafe { match_keys_bitset64_words_avx2(keys, mask, &mut out) };
    out[0]
}

/// Evaluates 32 `u32` keys (`< 64`) starting at `ptr` against the preloaded
/// 64-bit mask LUT, returning a 32-bit match mask.
///
/// # Safety
///
/// AVX2 must be enabled and `ptr` must be readable for 32 `u32` elements.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn eval32_avx2(
    ptr: *const u32,
    mask_lut: std::arch::x86_64::__m256i,
    bit_lut: std::arch::x86_64::__m256i,
    low3: std::arch::x86_64::__m256i,
    fix_order: std::arch::x86_64::__m256i,
) -> u32 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_packus_epi16, _mm256_packus_epi32, _mm256_permutevar8x32_epi32, _mm256_shuffle_epi8,
        _mm256_srli_epi16,
    };

    // SAFETY: `ptr` is readable for 32 `u32` values (128 bytes) per caller contract.
    let (k0, k1, k2, k3) = unsafe {
        (
            _mm256_loadu_si256(ptr.cast()),
            _mm256_loadu_si256(ptr.add(8).cast()),
            _mm256_loadu_si256(ptr.add(16).cast()),
            _mm256_loadu_si256(ptr.add(24).cast()),
        )
    };
    // Narrow 32 × u32 -> 32 × u8 in-lane, yielding 8 × 32-bit words ordered
    // `[0..4, 8..12, 16..20, 24..28, 4..8, 12..16, 20..24, 28..32]`.
    let p01 = _mm256_packus_epi32(k0, k1);
    let p23 = _mm256_packus_epi32(k2, k3);
    let bytes_permuted = _mm256_packus_epi16(p01, p23);

    // Each byte is `< 64`, so `(b >> 3) & 7` selects the mask byte and `b & 7`
    // selects the bit within that byte.
    let byte_idx = _mm256_and_si256(_mm256_srli_epi16(bytes_permuted, 3), low3);
    let bit_idx = _mm256_and_si256(bytes_permuted, low3);
    let mask_byte = _mm256_shuffle_epi8(mask_lut, byte_idx);
    let bit_mask = _mm256_shuffle_epi8(bit_lut, bit_idx);
    let eq = _mm256_cmpeq_epi8(_mm256_and_si256(mask_byte, bit_mask), bit_mask);
    let ordered = _mm256_permutevar8x32_epi32(eq, fix_order);
    _mm256_movemask_epi8(ordered) as u32
}

/// Evaluates up to 64 keys (`< 64`) using aarch64 NEON `vqtbl1q_u8`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn match_keys_bitset64_neon(keys: &[u32], mask: u64) -> u64 {
    use std::arch::aarch64::{
        vaddv_u8, vandq_u8, vcombine_u8, vcombine_u16, vdupq_n_u8, vdupq_n_u64, vget_high_u8,
        vget_low_u8, vld1q_u8, vld1q_u32, vmovn_u16, vmovn_u32, vqtbl1q_u8, vreinterpretq_u8_u64,
        vshrq_n_u8, vtstq_u8,
    };

    const BIT_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
    const POS_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    debug_assert!(keys.len() <= 64);
    debug_assert!(keys.iter().all(|&k| k < 64));

    // SAFETY: NEON is baseline on aarch64, static tables are 16 bytes, and each
    // 16-key chunk has 16 readable `u32` elements.
    unsafe {
        let mask_lut = vreinterpretq_u8_u64(vdupq_n_u64(mask));
        let bit_lut = vld1q_u8(BIT_LUT.as_ptr());
        let pos_weights = vld1q_u8(POS_WEIGHTS.as_ptr());
        let low3 = vdupq_n_u8(7);

        let (chunks, tail) = keys.as_chunks::<16>();
        let mut out = 0u64;
        for (c, chunk) in chunks.iter().enumerate() {
            let ptr = chunk.as_ptr();
            let k0 = vld1q_u32(ptr);
            let k1 = vld1q_u32(ptr.add(4));
            let k2 = vld1q_u32(ptr.add(8));
            let k3 = vld1q_u32(ptr.add(12));
            let p01 = vcombine_u16(vmovn_u32(k0), vmovn_u32(k1));
            let p23 = vcombine_u16(vmovn_u32(k2), vmovn_u32(k3));
            let b = vcombine_u8(vmovn_u16(p01), vmovn_u16(p23));
            let byte_idx = vshrq_n_u8::<3>(b);
            let bit_idx = vandq_u8(b, low3);
            let mask_byte = vqtbl1q_u8(mask_lut, byte_idx);
            let bit_mask = vqtbl1q_u8(bit_lut, bit_idx);
            let hit = vtstq_u8(mask_byte, bit_mask);
            let weighted = vandq_u8(hit, pos_weights);
            let lo = u64::from(vaddv_u8(vget_low_u8(weighted)));
            let hi = u64::from(vaddv_u8(vget_high_u8(weighted)));
            out |= (lo | (hi << 8)) << (16 * c);
        }
        if !tail.is_empty() {
            let tail_bits = match_keys_bitset64_scalar(tail, mask);
            out |= tail_bits << (16 * chunks.len());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::StdRng;
    use rand::RngExt;
    use rand::SeedableRng;

    #[test]
    fn match_keys_bitset64_matches_scalar_across_lengths_and_bits() {
        let mut rng = StdRng::seed_from_u64(0x64b1_75e7);
        let masks: Vec<u64> = [
            0u64,
            u64::MAX,
            1,
            1u64 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_0F0F_0F0F_0F0F,
            0x00FF_00FF_00FF_00FF,
        ]
        .into_iter()
        .chain((0..64).map(|bit| 1u64 << bit))
        .chain((0..32).map(|_| rng.random::<u64>()))
        .collect();

        // Single-word check across every length 0..=64.
        for len in 0..=64 {
            let keys: Vec<u32> = (0..len).map(|i| ((i * 13 + 7) % 64) as u32).collect();
            for &mask in &masks[..16] {
                let expected = match_keys_bitset64_scalar(&keys, mask);
                assert_eq!(
                    match_keys_bitset64(&keys, mask),
                    expected,
                    "len={len} mask={mask:#x}"
                );
            }
        }

        // Verify every single bit position 0..64 in exact lane order 0..64.
        let ordered: Vec<u32> = (0..64).collect();
        for &mask in &masks {
            assert_eq!(match_keys_bitset64(&ordered, mask), mask);
        }

        // Multi-word check across lengths 0..=260.
        for len in [
            0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 255, 256, 260,
        ] {
            let keys: Vec<u32> = (0..len).map(|_| rng.random_range(0..64)).collect();
            for &mask in &masks[..12] {
                let mut words = vec![0xDEAD_BEEF_u64; len.div_ceil(64)];
                match_keys_bitset64_words(&keys, mask, &mut words);
                for (w_idx, chunk) in keys.chunks(64).enumerate() {
                    let expected = match_keys_bitset64_scalar(chunk, mask);
                    assert_eq!(
                        words[w_idx], expected,
                        "len={len} word={w_idx} mask={mask:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn match_keys_bitset64_unaligned_and_direct_simd_match_scalar() {
        let mut rng = StdRng::seed_from_u64(0x9a11_64ed);
        let backing: Vec<u32> = (0..300).map(|_| rng.random_range(0..64)).collect();
        let masks = [
            0u64,
            u64::MAX,
            1,
            1u64 << 63,
            0x0123_4567_89AB_CDEF,
            0xF0F0_0F0F_AAAA_5555,
        ];

        for start in 0..16usize {
            for len in [
                0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 128, 131, 256,
            ] {
                let keys = &backing[start..start + len];
                for &mask in &masks {
                    let mut words = vec![0xCAFE_BABEu64; len.div_ceil(64)];
                    match_keys_bitset64_words(keys, mask, &mut words);
                    for (w_idx, chunk) in keys.chunks(64).enumerate() {
                        let expected = match_keys_bitset64_scalar(chunk, mask);
                        assert_eq!(
                            words[w_idx], expected,
                            "dispatch words start={start} len={len} word={w_idx}"
                        );
                    }
                    if len <= 64 {
                        let expected = match_keys_bitset64_scalar(keys, mask);
                        assert_eq!(
                            match_keys_bitset64(keys, mask),
                            expected,
                            "dispatch single start={start} len={len}"
                        );
                    }

                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        let mut avx_words = vec![0x1111_2222u64; len.div_ceil(64)];
                        // SAFETY: runtime detection confirmed AVX2 above.
                        unsafe { match_keys_bitset64_words_avx2(keys, mask, &mut avx_words) };
                        assert_eq!(
                            avx_words, words,
                            "AVX2 words start={start} len={len} mask={mask:#x}"
                        );
                        if len <= 64 {
                            // SAFETY: runtime detection confirmed AVX2 above.
                            let avx = unsafe { match_keys_bitset64_avx2(keys, mask) };
                            assert_eq!(
                                avx,
                                match_keys_bitset64_scalar(keys, mask),
                                "AVX2 single start={start} len={len}"
                            );
                        }
                    }

                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    if len <= 64 {
                        assert_eq!(
                            match_keys_bitset64_neon(keys, mask),
                            match_keys_bitset64_scalar(keys, mask),
                            "NEON single start={start} len={len}"
                        );
                    }
                }
            }
        }
    }
}
