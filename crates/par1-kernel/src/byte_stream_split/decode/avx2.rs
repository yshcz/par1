//! AVX2 `BYTE_STREAM_SPLIT` gather kernels for 4-byte and 8-byte values.

use crate::buffers::InitCursor;
use crate::simd::x86::{load_m256i, store_m256i};

#[target_feature(enable = "avx2")]
fn gather4_avx2(s: [&[u8]; 4], dst: &mut InitCursor<'_, u8>) -> usize {
    super::gather4_lanes::<32, 128>(s, dst)
}

/// Runs the AVX2 4-byte gather loop when `n >= 32` and the host supports AVX2,
/// returning the number of values written into `dst`.
#[inline]
pub(super) fn try_gather4_avx2(s: [&[u8]; 4], n: usize, dst: &mut InitCursor<'_, u8>) -> usize {
    if n >= 32 && crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 support.
        unsafe {
            gather4_avx2(s, dst)
        }
    } else {
        0
    }
}

#[target_feature(enable = "avx2")]
fn interleave_values8_avx2(
    p: [std::arch::x86_64::__m256i; 4],
) -> (
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::{
        _mm256_permute2x128_si256, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32,
        _mm256_unpacklo_epi16, _mm256_unpacklo_epi32,
    };
    let q0 = _mm256_unpacklo_epi16(p[0], p[1]);
    let q1 = _mm256_unpackhi_epi16(p[0], p[1]);
    let r0 = _mm256_unpacklo_epi16(p[2], p[3]);
    let r1 = _mm256_unpackhi_epi16(p[2], p[3]);
    let w0 = _mm256_unpacklo_epi32(q0, r0);
    let w1 = _mm256_unpackhi_epi32(q0, r0);
    let w2 = _mm256_unpacklo_epi32(q1, r1);
    let w3 = _mm256_unpackhi_epi32(q1, r1);
    (
        _mm256_permute2x128_si256::<0x20>(w0, w1),
        _mm256_permute2x128_si256::<0x20>(w2, w3),
        _mm256_permute2x128_si256::<0x31>(w0, w1),
        _mm256_permute2x128_si256::<0x31>(w2, w3),
    )
}

/// Single-pass in-register AVX2 interleave of `32 * (n / 32)` 8-byte values
/// from 8 streams using safe fixed-array vector loads and stores.
#[target_feature(enable = "avx2")]
fn gather8_avx2(s: [&[u8]; 8], dst: &mut InitCursor<'_, u8>) -> usize {
    use std::arch::x86_64::{_mm256_unpackhi_epi8, _mm256_unpacklo_epi8};
    let (c0, _) = s[0].as_chunks::<32>();
    let (c1, _) = s[1].as_chunks::<32>();
    let (c2, _) = s[2].as_chunks::<32>();
    let (c3, _) = s[3].as_chunks::<32>();
    let (c4, _) = s[4].as_chunks::<32>();
    let (c5, _) = s[5].as_chunks::<32>();
    let (c6, _) = s[6].as_chunks::<32>();
    let (c7, _) = s[7].as_chunks::<32>();
    let groups = c0.len();
    assert!(
        c1.len() == groups
            && c2.len() == groups
            && c3.len() == groups
            && c4.len() == groups
            && c5.len() == groups
            && c6.len() == groups
            && c7.len() == groups
    );
    dst.write_arrays_with::<256>(groups, |g| {
        let (v0, v1, v2, v3, v4, v5, v6, v7) = (
            load_m256i(&c0[g]),
            load_m256i(&c1[g]),
            load_m256i(&c2[g]),
            load_m256i(&c3[g]),
            load_m256i(&c4[g]),
            load_m256i(&c5[g]),
            load_m256i(&c6[g]),
            load_m256i(&c7[g]),
        );
        let lo = [
            _mm256_unpacklo_epi8(v0, v1),
            _mm256_unpacklo_epi8(v2, v3),
            _mm256_unpacklo_epi8(v4, v5),
            _mm256_unpacklo_epi8(v6, v7),
        ];
        let hi = [
            _mm256_unpackhi_epi8(v0, v1),
            _mm256_unpackhi_epi8(v2, v3),
            _mm256_unpackhi_epi8(v4, v5),
            _mm256_unpackhi_epi8(v6, v7),
        ];
        let (a0, a1, a4, a5) = interleave_values8_avx2(lo);
        let (a2, a3, a6, a7) = interleave_values8_avx2(hi);
        let mut out = [0u8; 256];
        let (blocks, _) = out.as_chunks_mut::<32>();
        store_m256i(&mut blocks[0], a0);
        store_m256i(&mut blocks[1], a1);
        store_m256i(&mut blocks[2], a2);
        store_m256i(&mut blocks[3], a3);
        store_m256i(&mut blocks[4], a4);
        store_m256i(&mut blocks[5], a5);
        store_m256i(&mut blocks[6], a6);
        store_m256i(&mut blocks[7], a7);
        out
    });
    32 * groups
}

/// Runs the AVX2 8-byte gather loop when `n >= 32` and the host supports AVX2,
/// returning the number of values written into `dst`.
#[inline]
pub(super) fn try_gather8_avx2(s: [&[u8]; 8], n: usize, dst: &mut InitCursor<'_, u8>) -> usize {
    if n >= 32 && crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 support.
        unsafe {
            gather8_avx2(s, dst)
        }
    } else {
        0
    }
}
