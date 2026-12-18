//! AVX2 `BYTE_STREAM_SPLIT` gather kernels for 4-byte and 8-byte values.

use std::mem::MaybeUninit;

use crate::buffers::InitCursor;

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
        // SAFETY: [cpu-feature] `has_avx2()` confirmed AVX2 support.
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
/// from 8 streams, keeping all shuffle intrinsics safe and isolating raw
/// unaligned vector loads and stores to fixed-width chunk references.
#[target_feature(enable = "avx2")]
fn gather8_avx2(s: [&[u8]; 8], dst: &mut InitCursor<'_, u8>) -> usize {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };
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
        #[expect(unsafe_code, reason = "unaligned 32-byte AVX2 stream loads")]
        // SAFETY: [local] each `c*[g]` is an initialized 32-byte array.
        let (v0, v1, v2, v3, v4, v5, v6, v7) = unsafe {
            (
                _mm256_loadu_si256(c0[g].as_ptr().cast()),
                _mm256_loadu_si256(c1[g].as_ptr().cast()),
                _mm256_loadu_si256(c2[g].as_ptr().cast()),
                _mm256_loadu_si256(c3[g].as_ptr().cast()),
                _mm256_loadu_si256(c4[g].as_ptr().cast()),
                _mm256_loadu_si256(c5[g].as_ptr().cast()),
                _mm256_loadu_si256(c6[g].as_ptr().cast()),
                _mm256_loadu_si256(c7[g].as_ptr().cast()),
            )
        };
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
        let mut out = MaybeUninit::<[u8; 256]>::uninit();
        let o = out.as_mut_ptr().cast::<u8>();
        #[expect(
            unsafe_code,
            reason = "unaligned 32-byte AVX2 stores covering 256-byte block"
        )]
        // SAFETY: [local] the eight disjoint 32-byte stores initialize every byte of `out`.
        unsafe {
            _mm256_storeu_si256(o.cast(), a0);
            _mm256_storeu_si256(o.add(32).cast(), a1);
            _mm256_storeu_si256(o.add(64).cast(), a2);
            _mm256_storeu_si256(o.add(96).cast(), a3);
            _mm256_storeu_si256(o.add(128).cast(), a4);
            _mm256_storeu_si256(o.add(160).cast(), a5);
            _mm256_storeu_si256(o.add(192).cast(), a6);
            _mm256_storeu_si256(o.add(224).cast(), a7);
            out.assume_init()
        }
    });
    32 * groups
}

/// Runs the AVX2 8-byte gather loop when `n >= 32` and the host supports AVX2,
/// returning the number of values written into `dst`.
#[inline]
pub(super) fn try_gather8_avx2(s: [&[u8]; 8], n: usize, dst: &mut InitCursor<'_, u8>) -> usize {
    if n >= 32 && crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2()` confirmed AVX2 support.
        unsafe {
            gather8_avx2(s, dst)
        }
    } else {
        0
    }
}
