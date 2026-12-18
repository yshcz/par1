//! Shared safe SIMD vector load/store helpers and 64-lane compare-to-`u64`
//! bitmask tiles reused across [`crate::compare`], [`crate::levels::mask`],
//! [`crate::bitops`], and vectorized kernels.

/// Returns a 64-bit mask with bit `i` set where `data[i] == v`.
#[inline(always)]
pub(crate) fn eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        x86::sse2_eq_u8_64(data, v)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    {
        neon::eq_u8_64(data, v)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
            not(miri)
        )
    )))]
    {
        fold_u8_64(data, |b| b == v)
    }
}

/// Returns a 64-bit mask with bit `i` set where `data[i] >= v`.
#[inline(always)]
pub(crate) fn ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        x86::sse2_ge_u8_64(data, v)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    {
        neon::ge_u8_64(data, v)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
            not(miri)
        )
    )))]
    {
        fold_u8_64(data, |b| b >= v)
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    )
)))]
#[inline(always)]
fn fold_u8_64(data: &[u8; 64], f: impl Fn(u8) -> bool) -> u64 {
    data.iter()
        .enumerate()
        .fold(0u64, |w, (i, &b)| w | (u64::from(f(b)) << i))
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_cmpeq_epi8, _mm_cvtsi64_si128, _mm_cvtsi128_si64, _mm_max_epu8,
        _mm_movemask_epi8, _mm_set1_epi8, _mm_setr_epi32, _mm_unpackhi_epi64, _mm256_cmpeq_epi8,
        _mm256_extract_epi32, _mm256_extract_epi64, _mm256_max_epu8, _mm256_movemask_epi8,
        _mm256_set1_epi8, _mm256_setr_epi64x,
    };

    /// Loads 8 bytes into the low half of an SSE2 register without raw pointer casts.
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn load_m128i_u64(bytes: &[u8; 8]) -> __m128i {
        _mm_cvtsi64_si128(i64::from_ne_bytes(*bytes))
    }

    /// Extracts the low 8 bytes of an SSE2 register without raw pointer casts.
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn m128i_to_u8x8(value: __m128i) -> [u8; 8] {
        _mm_cvtsi128_si64(value).to_ne_bytes()
    }

    /// Extracts all 16 bytes of an SSE2 register in ascending memory order
    /// without raw pointer casts; LLVM lowers stores of the array to `movdqu`.
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn m128i_to_u8x16(value: __m128i) -> [u8; 16] {
        let mut out = [0u8; 16];
        let lo = _mm_cvtsi128_si64(value).to_ne_bytes();
        let hi = _mm_cvtsi128_si64(_mm_unpackhi_epi64(value, value)).to_ne_bytes();
        out[..8].copy_from_slice(&lo);
        out[8..].copy_from_slice(&hi);
        out
    }

    /// Loads 16 bytes in ascending memory order into an SSE2 register without
    /// raw pointer casts; LLVM lowers this to a single unaligned `movdqu`.
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn load_m128i(bytes: &[u8; 16]) -> __m128i {
        let (lanes, _) = bytes.as_chunks::<4>();
        _mm_setr_epi32(
            i32::from_ne_bytes(lanes[0]),
            i32::from_ne_bytes(lanes[1]),
            i32::from_ne_bytes(lanes[2]),
            i32::from_ne_bytes(lanes[3]),
        )
    }

    /// Loads 32 bytes in ascending memory order into an AVX2 register without
    /// raw pointer casts; LLVM lowers this to an unaligned `vmovdqu` or folded
    /// memory operand.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn load_m256i(bytes: &[u8; 32]) -> __m256i {
        let (lanes, _) = bytes.as_chunks::<8>();
        _mm256_setr_epi64x(
            i64::from_ne_bytes(lanes[0]),
            i64::from_ne_bytes(lanes[1]),
            i64::from_ne_bytes(lanes[2]),
            i64::from_ne_bytes(lanes[3]),
        )
    }

    /// Loads 8 `u32` lanes in ascending memory order into an AVX2 register;
    /// packing pairs into 64-bit lanes lets LLVM lower aligned tables to a
    /// single `vmovdqa`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn load_m256i_u32(lanes: &[u32; 8]) -> __m256i {
        let q = |a: u32, b: u32| (u64::from(a) | (u64::from(b) << 32)) as i64;
        _mm256_setr_epi64x(
            q(lanes[0], lanes[1]),
            q(lanes[2], lanes[3]),
            q(lanes[4], lanes[5]),
            q(lanes[6], lanes[7]),
        )
    }

    /// Stores an AVX2 register into 32 bytes in ascending memory order without
    /// raw pointer casts; LLVM lowers this to a single unaligned `vmovdqu`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn store_m256i(bytes: &mut [u8; 32], value: __m256i) {
        let (lanes, _) = bytes.as_chunks_mut::<8>();
        lanes[0] = _mm256_extract_epi64::<0>(value).to_ne_bytes();
        lanes[1] = _mm256_extract_epi64::<1>(value).to_ne_bytes();
        lanes[2] = _mm256_extract_epi64::<2>(value).to_ne_bytes();
        lanes[3] = _mm256_extract_epi64::<3>(value).to_ne_bytes();
    }

    /// Extracts an AVX2 register as 32 bytes in ascending memory order without
    /// raw pointer casts; LLVM lowers stores of the array to `vmovdqu`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn m256i_to_u8x32(value: __m256i) -> [u8; 32] {
        let mut out = [0u8; 32];
        store_m256i(&mut out, value);
        out
    }

    /// Extracts an AVX2 register as eight `u32` lanes without raw pointer casts.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn m256i_to_u32x8(value: __m256i) -> [u32; 8] {
        [
            _mm256_extract_epi32::<0>(value).cast_unsigned(),
            _mm256_extract_epi32::<1>(value).cast_unsigned(),
            _mm256_extract_epi32::<2>(value).cast_unsigned(),
            _mm256_extract_epi32::<3>(value).cast_unsigned(),
            _mm256_extract_epi32::<4>(value).cast_unsigned(),
            _mm256_extract_epi32::<5>(value).cast_unsigned(),
            _mm256_extract_epi32::<6>(value).cast_unsigned(),
            _mm256_extract_epi32::<7>(value).cast_unsigned(),
        ]
    }

    /// Extracts an AVX2 register as four `u64` lanes without raw pointer casts.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn m256i_to_u64x4(value: __m256i) -> [u64; 4] {
        [
            _mm256_extract_epi64::<0>(value).cast_unsigned(),
            _mm256_extract_epi64::<1>(value).cast_unsigned(),
            _mm256_extract_epi64::<2>(value).cast_unsigned(),
            _mm256_extract_epi64::<3>(value).cast_unsigned(),
        ]
    }

    /// Extracts the low 8 bytes of an SSE2 register as eight 1-byte arrays
    /// without invoking `core::array::map` inside `#[target_feature]` code.
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn m128i_to_u8x1_8(value: __m128i) -> [[u8; 1]; 8] {
        let b = m128i_to_u8x8(value);
        [
            [b[0]],
            [b[1]],
            [b[2]],
            [b[3]],
            [b[4]],
            [b[5]],
            [b[6]],
            [b[7]],
        ]
    }

    /// Extracts an AVX2 register as eight 4-byte native-endian arrays without
    /// invoking `core::array::map` inside `#[target_feature]` code.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn m256i_to_u8x4_8(value: __m256i) -> [[u8; 4]; 8] {
        [
            _mm256_extract_epi32::<0>(value).to_ne_bytes(),
            _mm256_extract_epi32::<1>(value).to_ne_bytes(),
            _mm256_extract_epi32::<2>(value).to_ne_bytes(),
            _mm256_extract_epi32::<3>(value).to_ne_bytes(),
            _mm256_extract_epi32::<4>(value).to_ne_bytes(),
            _mm256_extract_epi32::<5>(value).to_ne_bytes(),
            _mm256_extract_epi32::<6>(value).to_ne_bytes(),
            _mm256_extract_epi32::<7>(value).to_ne_bytes(),
        ]
    }

    /// Extracts an AVX2 register as four 8-byte native-endian arrays without
    /// invoking `core::array::map` inside `#[target_feature]` code.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn m256i_to_u8x8_4(value: __m256i) -> [[u8; 8]; 4] {
        [
            _mm256_extract_epi64::<0>(value).to_ne_bytes(),
            _mm256_extract_epi64::<1>(value).to_ne_bytes(),
            _mm256_extract_epi64::<2>(value).to_ne_bytes(),
            _mm256_extract_epi64::<3>(value).to_ne_bytes(),
        ]
    }

    /// Baseline SSE2 64-bit integer lane equality comparison.
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn sse2_cmpeq_epi64(a: __m128i, b: __m128i) -> __m128i {
        use std::arch::x86_64::{_mm_and_si128, _mm_cmpeq_epi32, _mm_shuffle_epi32};
        let eq32 = _mm_cmpeq_epi32(a, b);
        _mm_and_si128(eq32, _mm_shuffle_epi32::<0xB1>(eq32))
    }

    /// Baseline SSE2 signed 64-bit `a > b`; result is valid in 32-bit lanes 1
    /// and 3 (matching `_mm_movemask_pd`).
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn sse2_cmpgt_epi64(a: __m128i, b: __m128i) -> __m128i {
        use std::arch::x86_64::{
            _mm_and_si128, _mm_cmpeq_epi32, _mm_cmpgt_epi32, _mm_or_si128, _mm_set1_epi32,
            _mm_shuffle_epi32, _mm_xor_si128,
        };
        let sign32 = _mm_set1_epi32(i32::MIN);
        let gt_hi = _mm_cmpgt_epi32(a, b);
        let eq_hi = _mm_cmpeq_epi32(a, b);
        let gt_lo = _mm_cmpgt_epi32(_mm_xor_si128(a, sign32), _mm_xor_si128(b, sign32));
        let gt_lo_in_hi = _mm_shuffle_epi32::<0xA0>(gt_lo);
        _mm_or_si128(gt_hi, _mm_and_si128(eq_hi, gt_lo_in_hi))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn sse2_movemask_u8_64_inner(data: &[u8; 64], f: impl Fn(__m128i) -> __m128i) -> u64 {
        let (chunks, _) = data.as_chunks::<16>();
        let m0 = u64::from(_mm_movemask_epi8(f(load_m128i(&chunks[0]))) as u32);
        let m1 = u64::from(_mm_movemask_epi8(f(load_m128i(&chunks[1]))) as u32);
        let m2 = u64::from(_mm_movemask_epi8(f(load_m128i(&chunks[2]))) as u32);
        let m3 = u64::from(_mm_movemask_epi8(f(load_m128i(&chunks[3]))) as u32);
        m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
    }

    /// Evaluates `f` across four unaligned 16-byte SSE2 loads from `data` and
    /// packs each byte lane's sign bit into a `u64`.
    #[inline(always)]
    #[expect(unsafe_code, reason = "baseline SSE2 target_feature dispatch")]
    pub(crate) fn sse2_movemask_u8_64(data: &[u8; 64], f: impl Fn(__m128i) -> __m128i) -> u64 {
        // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
        unsafe { sse2_movemask_u8_64_inner(data, f) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn sse2_eq_u8_64_inner(data: &[u8; 64], v: u8) -> u64 {
        let (chunks, _) = data.as_chunks::<16>();
        let needle = _mm_set1_epi8(v as i8);
        let m0 =
            u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(load_m128i(&chunks[0]), needle)) as u32);
        let m1 =
            u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(load_m128i(&chunks[1]), needle)) as u32);
        let m2 =
            u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(load_m128i(&chunks[2]), needle)) as u32);
        let m3 =
            u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(load_m128i(&chunks[3]), needle)) as u32);
        m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
    }

    #[inline(always)]
    #[expect(unsafe_code, reason = "baseline SSE2 target_feature dispatch")]
    pub(super) fn sse2_eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
        unsafe { sse2_eq_u8_64_inner(data, v) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn sse2_ge_u8_64_inner(data: &[u8; 64], v: u8) -> u64 {
        let (chunks, _) = data.as_chunks::<16>();
        let needle = _mm_set1_epi8(v as i8);
        let [a, b, c, d] = [
            load_m128i(&chunks[0]),
            load_m128i(&chunks[1]),
            load_m128i(&chunks[2]),
            load_m128i(&chunks[3]),
        ];
        // `max(x, v) == x` iff `x >= v`, unsigned.
        let m0 = u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(a, needle), a)) as u32);
        let m1 = u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(b, needle), b)) as u32);
        let m2 = u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(c, needle), c)) as u32);
        let m3 = u64::from(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(d, needle), d)) as u32);
        m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
    }

    #[inline(always)]
    #[expect(unsafe_code, reason = "baseline SSE2 target_feature dispatch")]
    pub(super) fn sse2_ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
        unsafe { sse2_ge_u8_64_inner(data, v) }
    }

    /// Returns a 64-bit mask where `data[i] == v` using 32-byte AVX2 loads.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) fn avx2_eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
        let (chunks, _) = data.as_chunks::<32>();
        let needle = _mm256_set1_epi8(v as i8);
        let (a, b) = (load_m256i(&chunks[0]), load_m256i(&chunks[1]));
        let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, needle)) as u32;
        let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, needle)) as u32;
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// Returns a 64-bit mask where `data[i] >= v` using 32-byte AVX2 loads.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) fn avx2_ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
        let (chunks, _) = data.as_chunks::<32>();
        let needle = _mm256_set1_epi8(v as i8);
        let (a, b) = (load_m256i(&chunks[0]), load_m256i(&chunks[1]));
        let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a, needle), a)) as u32;
        let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(b, needle), b)) as u32;
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// Evaluates a vector lane predicate expression `$op` across a 64-element
    /// array reference `$blk` and packs the 64 lane masks into a little-endian
    /// `u64`.
    #[cfg(not(miri))]
    macro_rules! x86_int_block {
        (sse2_8, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = $blk.as_chunks::<16>();
            let $x = $crate::simd::x86::load_m128i(&chunks[0]);
            let m0 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            let $x = $crate::simd::x86::load_m128i(&chunks[1]);
            let m1 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            let $x = $crate::simd::x86::load_m128i(&chunks[2]);
            let m2 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            let $x = $crate::simd::x86::load_m128i(&chunks[3]);
            let m3 = std::arch::x86_64::_mm_movemask_epi8($op) as u32 as u64;
            m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)
        }};
        (avx2_8, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = $blk.as_chunks::<32>();
            let $x = $crate::simd::x86::load_m256i(&chunks[0]);
            let m0 = std::arch::x86_64::_mm256_movemask_epi8($op) as u32 as u64;
            let $x = $crate::simd::x86::load_m256i(&chunks[1]);
            let m1 = std::arch::x86_64::_mm256_movemask_epi8($op) as u32 as u64;
            m0 | (m1 << 32)
        }};
        (sse2_16, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = par1_ir::Pod::as_pod_bytes($blk).as_chunks::<16>();
            let mut word = 0u64;
            for j in 0..4 {
                let $x = $crate::simd::x86::load_m128i(&chunks[2 * j]);
                let a = $op;
                let $x = $crate::simd::x86::load_m128i(&chunks[2 * j + 1]);
                let b = $op;
                let packed = std::arch::x86_64::_mm_packs_epi16(a, b);
                word |= (std::arch::x86_64::_mm_movemask_epi8(packed) as u32 as u64) << (j * 16);
            }
            word
        }};
        (avx2_16, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = par1_ir::Pod::as_pod_bytes($blk).as_chunks::<32>();
            let $x = $crate::simd::x86::load_m256i(&chunks[0]);
            let a0 = $op;
            let $x = $crate::simd::x86::load_m256i(&chunks[1]);
            let a1 = $op;
            let p0 = std::arch::x86_64::_mm256_permute4x64_epi64::<0xD8>(
                std::arch::x86_64::_mm256_packs_epi16(a0, a1),
            );
            let m0 = std::arch::x86_64::_mm256_movemask_epi8(p0) as u32 as u64;
            let $x = $crate::simd::x86::load_m256i(&chunks[2]);
            let b0 = $op;
            let $x = $crate::simd::x86::load_m256i(&chunks[3]);
            let b1 = $op;
            let p1 = std::arch::x86_64::_mm256_permute4x64_epi64::<0xD8>(
                std::arch::x86_64::_mm256_packs_epi16(b0, b1),
            );
            let m1 = std::arch::x86_64::_mm256_movemask_epi8(p1) as u32 as u64;
            m0 | (m1 << 32)
        }};
        (sse2_32, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = par1_ir::Pod::as_pod_bytes($blk).as_chunks::<16>();
            let mut word = 0u64;
            for (j, chunk) in chunks.iter().enumerate() {
                let $x = $crate::simd::x86::load_m128i(chunk);
                let bits =
                    std::arch::x86_64::_mm_movemask_ps(std::arch::x86_64::_mm_castsi128_ps($op))
                        as u32 as u64;
                word |= bits << (j * 4);
            }
            word
        }};
        (avx2_32, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = par1_ir::Pod::as_pod_bytes($blk).as_chunks::<32>();
            let mut word = 0u64;
            for (j, chunk) in chunks.iter().enumerate() {
                let $x = $crate::simd::x86::load_m256i(chunk);
                let bits = std::arch::x86_64::_mm256_movemask_ps(
                    std::arch::x86_64::_mm256_castsi256_ps($op),
                ) as u32 as u64;
                word |= bits << (j * 8);
            }
            word
        }};
        (sse2_64, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = par1_ir::Pod::as_pod_bytes($blk).as_chunks::<16>();
            let mut word = 0u64;
            for (j, chunk) in chunks.iter().enumerate() {
                let $x = $crate::simd::x86::load_m128i(chunk);
                let bits =
                    std::arch::x86_64::_mm_movemask_pd(std::arch::x86_64::_mm_castsi128_pd($op))
                        as u32 as u64;
                word |= bits << (j * 2);
            }
            word
        }};
        (avx2_64, $blk:expr, $x:ident, $op:expr) => {{
            let (chunks, _) = par1_ir::Pod::as_pod_bytes($blk).as_chunks::<32>();
            let mut word = 0u64;
            for (j, chunk) in chunks.iter().enumerate() {
                let $x = $crate::simd::x86::load_m256i(chunk);
                let bits = std::arch::x86_64::_mm256_movemask_pd(
                    std::arch::x86_64::_mm256_castsi256_pd($op),
                ) as u32 as u64;
                word |= bits << (j * 4);
            }
            word
        }};
    }

    #[cfg(not(miri))]
    pub(crate) use x86_int_block;
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon {
    #[cfg(not(miri))]
    use std::arch::aarch64::{
        uint8x8_t, vandq_u8, vceqq_u8, vcgeq_u8, vdupq_n_u8, vdupq_n_u64, vget_lane_u64, vpaddq_u8,
        vreinterpret_u8_u64, vreinterpret_u64_u8,
    };
    use std::arch::aarch64::{
        uint8x16_t, uint64x2_t, vcombine_u64, vcreate_u64, vgetq_lane_u64, vreinterpretq_u8_u64,
        vreinterpretq_u64_u8,
    };

    /// Loads 8 bytes into a NEON `uint8x8_t` register without raw pointer loads.
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn load_u8x8(bytes: &[u8; 8]) -> uint8x8_t {
        vreinterpret_u8_u64(vcreate_u64(u64::from_ne_bytes(*bytes)))
    }

    /// Extracts 8 bytes from a NEON `uint8x8_t` register without raw pointer stores.
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn u8x8_to_array(value: uint8x8_t) -> [u8; 8] {
        vget_lane_u64::<0>(vreinterpret_u64_u8(value)).to_ne_bytes()
    }

    /// Extracts 16 bytes from a NEON `uint8x16_t` register in ascending memory
    /// order without raw pointer stores.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn u8x16_to_array(value: uint8x16_t) -> [u8; 16] {
        let q = vreinterpretq_u64_u8(value);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&vgetq_lane_u64::<0>(q).to_ne_bytes());
        out[8..].copy_from_slice(&vgetq_lane_u64::<1>(q).to_ne_bytes());
        out
    }

    /// Loads 16 bytes in native lane order into a 128-bit NEON integer register
    /// without raw pointer loads.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn load_u64x2(bytes: &[u8; 16]) -> uint64x2_t {
        let (lanes, _) = bytes.as_chunks::<8>();
        vcombine_u64(
            vcreate_u64(u64::from_ne_bytes(lanes[0])),
            vcreate_u64(u64::from_ne_bytes(lanes[1])),
        )
    }

    /// Loads 16 bytes into a NEON `uint8x16_t` register without raw pointer loads.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn load_u8x16(bytes: &[u8; 16]) -> uint8x16_t {
        vreinterpretq_u8_u64(load_u64x2(bytes))
    }

    /// Extracts 8 bytes from a NEON `uint8x8_t` register as eight 1-byte arrays
    /// without invoking `core::array::map` inside `#[target_feature]` code.
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn u8x8_to_u8x1_8(value: uint8x8_t) -> [[u8; 1]; 8] {
        let b = u8x8_to_array(value);
        [
            [b[0]],
            [b[1]],
            [b[2]],
            [b[3]],
            [b[4]],
            [b[5]],
            [b[6]],
            [b[7]],
        ]
    }

    /// Packs four NEON byte-mask vectors (`0x00`/`0xFF` per lane, 64 lanes
    /// total) into a little-endian `u64` bitmask.
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn pack4_u8_to_u64(
        m0: uint8x16_t,
        m1: uint8x16_t,
        m2: uint8x16_t,
        m3: uint8x16_t,
    ) -> u64 {
        #[cfg(target_endian = "little")]
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        #[cfg(not(target_endian = "little"))]
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x0102_0408_1020_4080));
        let p0 = vandq_u8(m0, bits);
        let p1 = vandq_u8(m1, bits);
        let p2 = vandq_u8(m2, bits);
        let p3 = vandq_u8(m3, bits);
        let s01 = vpaddq_u8(p0, p1);
        let s23 = vpaddq_u8(p2, p3);
        let s0123 = vpaddq_u8(s01, s23);
        let packed = vpaddq_u8(s0123, s0123);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(packed))
    }

    #[cfg(all(target_endian = "little", not(miri)))]
    #[inline]
    #[target_feature(enable = "neon")]
    fn eq_u8_64_inner(data: &[u8; 64], v: u8) -> u64 {
        let (chunks, _) = data.as_chunks::<16>();
        let needle = vdupq_n_u8(v);
        pack4_u8_to_u64(
            vceqq_u8(load_u8x16(&chunks[0]), needle),
            vceqq_u8(load_u8x16(&chunks[1]), needle),
            vceqq_u8(load_u8x16(&chunks[2]), needle),
            vceqq_u8(load_u8x16(&chunks[3]), needle),
        )
    }

    #[cfg(all(target_endian = "little", not(miri)))]
    #[inline]
    #[target_feature(enable = "neon")]
    fn ge_u8_64_inner(data: &[u8; 64], v: u8) -> u64 {
        let (chunks, _) = data.as_chunks::<16>();
        let needle = vdupq_n_u8(v);
        pack4_u8_to_u64(
            vcgeq_u8(load_u8x16(&chunks[0]), needle),
            vcgeq_u8(load_u8x16(&chunks[1]), needle),
            vcgeq_u8(load_u8x16(&chunks[2]), needle),
            vcgeq_u8(load_u8x16(&chunks[3]), needle),
        )
    }

    #[cfg(all(target_endian = "little", not(miri)))]
    #[inline(always)]
    #[expect(unsafe_code, reason = "NEON target_feature dispatch")]
    pub(super) fn eq_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: [cpu-feature] NEON is enabled by cfg.
        unsafe { eq_u8_64_inner(data, v) }
    }

    #[cfg(all(target_endian = "little", not(miri)))]
    #[inline(always)]
    #[expect(unsafe_code, reason = "NEON target_feature dispatch")]
    pub(super) fn ge_u8_64(data: &[u8; 64], v: u8) -> u64 {
        // SAFETY: [cpu-feature] NEON is enabled by cfg.
        unsafe { ge_u8_64_inner(data, v) }
    }
}
