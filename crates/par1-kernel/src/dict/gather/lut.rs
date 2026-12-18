//! In-register small-dictionary SIMD LUT gather kernels (`AVX2` on `x86_64`,
//! `NEON` on `aarch64`) for small primitive dictionaries.
//!
//! Uses only register-resident shuffles (`vpshufb` / `vpermd` on AVX2;
//! `vqtbl1q_u8` / `vqtbl2q_u8` / `vqtbl4q_u8` on NEON) — never `vpgather*` —
//! and is gated on padding-free [`par1_ir::Pod`] values of width 1, 2, 4, or 8
//! bytes so copying elements bitwise through SIMD registers is always sound.
//!
//! Tables and CPU feature checks are prepared once per decode call in
//! [`PreparedLut`] so block-level gathers never rebuild LUTs per 256 rows.

use std::mem::MaybeUninit;

/// Stack-resident pre-deinterleaved LUT tables built once per dictionary
/// decode/select call.
pub(super) struct PreparedLut {
    kind: PreparedKind,
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
enum PreparedKind {
    None,
    U8x16([u8; 16]),
    U8x32([u8; 16], [u8; 16]),
    U16x16 {
        lo: [u8; 16],
        hi: [u8; 16],
    },
    U16x32 {
        lo0: [u8; 16],
        hi0: [u8; 16],
        lo1: [u8; 16],
        hi1: [u8; 16],
    },
    U32x8([u8; 32]),
    U32x16([u8; 32], [u8; 32]),
    U64x4([u8; 32]),
    U64x8([u8; 32], [u8; 32]),
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
enum PreparedKind {
    None,
    U8x16([u8; 16]),
    U8x32([u8; 32]),
    U8x64([u8; 64]),
    U16x16 { lo: [u8; 16], hi: [u8; 16] },
    U16x32 { lo: [u8; 32], hi: [u8; 32] },
    U16x64 { lo: [u8; 64], hi: [u8; 64] },
    U32x4([u8; 16]),
    U32x8([u8; 32]),
    U32x16([u8; 64]),
}

#[cfg(not(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", not(miri))
)))]
enum PreparedKind {
    None,
}

impl PreparedLut {
    /// Returns an inactive LUT.
    #[inline(always)]
    pub(super) const fn none() -> Self {
        Self {
            kind: PreparedKind::None,
        }
    }

    /// Prepares LUT tables once for initialized, padding-free dictionary bytes
    /// of `dlen` elements of `width` bytes each.
    #[inline]
    pub(super) fn prepare_bytes(bytes: &[u8], width: usize, dlen: usize) -> Self {
        if dlen == 0 {
            return Self::none();
        }
        debug_assert_eq!(bytes.len(), dlen * width);

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            let eligible = matches!((width, dlen), (1 | 2, 1..=32) | (4, 1..=16) | (8, 1..=8));
            if eligible && crate::dispatch::has_avx2_popcnt() {
                return Self {
                    kind: prepare_avx2(bytes, width, dlen),
                };
            }
        }

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // Restrict NEON LUTs to widths 1, 2, and 4: 8-byte `vqtbl` takes
            // 7 NEON uops per 2 elements, where unrolled scalar loads are faster.
            let eligible = matches!((width, dlen), (1 | 2, 1..=64) | (4, 1..=16));
            if eligible {
                return Self {
                    kind: prepare_neon(bytes, width, dlen),
                };
            }
        }

        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        let _ = (bytes, width);

        Self::none()
    }

    /// Whether an in-register SIMD LUT was built for the dictionary.
    #[inline(always)]
    pub(super) fn is_active(&self) -> bool {
        !matches!(self.kind, PreparedKind::None)
    }

    #[inline(always)]
    fn min_indices(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            match self.kind {
                PreparedKind::None => usize::MAX,
                PreparedKind::U8x16(_)
                | PreparedKind::U8x32(_, _)
                | PreparedKind::U16x16 { .. }
                | PreparedKind::U16x32 { .. } => 32,
                PreparedKind::U32x8(_) | PreparedKind::U32x16(_, _) => 8,
                PreparedKind::U64x4(_) | PreparedKind::U64x8(_, _) => 4,
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            match self.kind {
                PreparedKind::None => usize::MAX,
                PreparedKind::U8x16(_)
                | PreparedKind::U8x32(_)
                | PreparedKind::U8x64(_)
                | PreparedKind::U16x16 { .. }
                | PreparedKind::U16x32 { .. }
                | PreparedKind::U16x64 { .. } => 16,
                PreparedKind::U32x4(_) | PreparedKind::U32x8(_) | PreparedKind::U32x16(_) => 4,
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            let _ = &self.kind;
            usize::MAX
        }
    }
}

#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", not(miri))
))]
#[inline]
fn copy_padded<const N: usize>(src: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    out[..src.len()].copy_from_slice(src);
    out
}

#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", not(miri))
))]
#[inline]
fn deinterleave_u16<const N: usize>(src: &[u8]) -> ([u8; N], [u8; N]) {
    let (pairs, rem) = src.as_chunks::<2>();
    debug_assert!(rem.is_empty());
    let mut lo = [0u8; N];
    let mut hi = [0u8; N];
    for (k, &[l, h]) in pairs.iter().enumerate() {
        lo[k] = l;
        hi[k] = h;
    }
    (lo, hi)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(never)]
fn prepare_avx2(dict: &[u8], width: usize, dlen: usize) -> PreparedKind {
    match width {
        1 if dlen <= 16 => PreparedKind::U8x16(copy_padded(&dict[..dlen])),
        1 => PreparedKind::U8x32(copy_padded(&dict[..16]), copy_padded(&dict[16..dlen])),
        2 if dlen <= 16 => {
            let (lo, hi) = deinterleave_u16(&dict[..dlen * 2]);
            PreparedKind::U16x16 { lo, hi }
        }
        2 => {
            let (lo0, hi0) = deinterleave_u16(&dict[..32]);
            let (lo1, hi1) = deinterleave_u16(&dict[32..dlen * 2]);
            PreparedKind::U16x32 { lo0, hi0, lo1, hi1 }
        }
        4 if dlen <= 8 => PreparedKind::U32x8(copy_padded(&dict[..dlen * 4])),
        4 => PreparedKind::U32x16(copy_padded(&dict[..32]), copy_padded(&dict[32..dlen * 4])),
        8 if dlen <= 4 => PreparedKind::U64x4(copy_padded(&dict[..dlen * 8])),
        8 => PreparedKind::U64x8(copy_padded(&dict[..32]), copy_padded(&dict[32..dlen * 8])),
        _ => PreparedKind::None,
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(never)]
fn prepare_neon(dict: &[u8], width: usize, dlen: usize) -> PreparedKind {
    match width {
        1 if dlen <= 16 => PreparedKind::U8x16(copy_padded(&dict[..dlen])),
        1 if dlen <= 32 => PreparedKind::U8x32(copy_padded(&dict[..dlen])),
        1 => PreparedKind::U8x64(copy_padded(&dict[..dlen])),
        2 if dlen <= 16 => {
            let (lo, hi) = deinterleave_u16(&dict[..dlen * 2]);
            PreparedKind::U16x16 { lo, hi }
        }
        2 if dlen <= 32 => {
            let (lo, hi) = deinterleave_u16(&dict[..dlen * 2]);
            PreparedKind::U16x32 { lo, hi }
        }
        2 => {
            let (lo, hi) = deinterleave_u16(&dict[..dlen * 2]);
            PreparedKind::U16x64 { lo, hi }
        }
        4 if dlen <= 4 => PreparedKind::U32x4(copy_padded(&dict[..dlen * 4])),
        4 if dlen <= 8 => PreparedKind::U32x8(copy_padded(&dict[..dlen * 4])),
        4 => PreparedKind::U32x16(copy_padded(&dict[..dlen * 4])),
        _ => PreparedKind::None,
    }
}

/// Gathers a SIMD-aligned prefix of `indices` into raw byte slots `dst` using
/// the pre-built `prepared` register LUT, returning the number of elements
/// initialized (`0` when `prepared` is inactive or `indices` is shorter than
/// the SIMD threshold).
///
/// Callers must ensure `dst.len() >= indices.len() * width` and that `width`
/// matches the element byte width used to build `prepared`; out-of-range
/// indices yield unspecified initialized bytes without reading out of bounds.
#[inline(always)]
pub(super) fn gather_prepared_bytes(
    prepared: &PreparedLut,
    width: usize,
    indices: &[u32],
    dst: &mut [MaybeUninit<u8>],
) -> usize {
    if !matches!(width, 1 | 2 | 4 | 8) || indices.len() < prepared.min_indices() {
        return 0;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        // SAFETY: [cpu-feature] non-empty `PreparedKind` is only constructed after AVX2 detection.
        #[expect(unsafe_code)]
        unsafe {
            avx2::gather_prepared(&prepared.kind, indices, dst)
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
        #[expect(unsafe_code)]
        unsafe {
            neon::gather_prepared(&prepared.kind, indices, dst)
        }
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", target_feature = "neon", not(miri))
    )))]
    {
        let _ = (prepared, indices, dst);
        0
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_setr_epi32, _mm256_blendv_epi8, _mm256_blendv_ps,
        _mm256_broadcastsi128_si256, _mm256_castps_si256, _mm256_castsi256_ps,
        _mm256_cvtepu32_epi64, _mm256_or_si256, _mm256_packus_epi16, _mm256_packus_epi32,
        _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32, _mm256_setr_epi32,
        _mm256_setr_epi64x, _mm256_shuffle_epi8, _mm256_shuffle_epi32, _mm256_slli_epi16,
        _mm256_slli_epi32, _mm256_storeu_si256, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };

    use std::mem::MaybeUninit;

    use super::PreparedKind;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_bcast(lut: &[u8; 16]) -> __m256i {
        let (w, _) = lut.as_chunks::<4>();
        let v = _mm_setr_epi32(
            i32::from_le_bytes(w[0]),
            i32::from_le_bytes(w[1]),
            i32::from_le_bytes(w[2]),
            i32::from_le_bytes(w[3]),
        );
        _mm256_broadcastsi128_si256(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_256(lut: &[u8; 32]) -> __m256i {
        let (q, _) = lut.as_chunks::<8>();
        _mm256_setr_epi64x(
            i64::from_le_bytes(q[0]),
            i64::from_le_bytes(q[1]),
            i64::from_le_bytes(q[2]),
            i64::from_le_bytes(q[3]),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_u32x4(src: &[u32; 4]) -> __m128i {
        _mm_setr_epi32(src[0] as i32, src[1] as i32, src[2] as i32, src[3] as i32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_u32x8(src: &[u32; 8]) -> __m256i {
        _mm256_setr_epi32(
            src[0] as i32,
            src[1] as i32,
            src[2] as i32,
            src[3] as i32,
            src[4] as i32,
            src[5] as i32,
            src[6] as i32,
            src[7] as i32,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[expect(unsafe_code)]
    fn store_256(dst: &mut [MaybeUninit<u8>; 32], v: __m256i) {
        // SAFETY: [local] `dst` is 32 contiguous `MaybeUninit<u8>` slots.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), v) };
    }

    #[derive(Clone, Copy)]
    struct ByteTbl<const WIDE: bool>(__m256i, __m256i);

    impl<const WIDE: bool> ByteTbl<WIDE> {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn lookup(self, idx: __m256i, sel: __m256i) -> __m256i {
            let a = _mm256_shuffle_epi8(self.0, idx);
            if WIDE {
                let b = _mm256_shuffle_epi8(self.1, idx);
                _mm256_blendv_epi8(a, b, sel)
            } else {
                a
            }
        }
    }

    #[derive(Clone, Copy)]
    struct DwordTbl<const WIDE: bool>(__m256i, __m256i);

    impl<const WIDE: bool> DwordTbl<WIDE> {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn lookup(self, perm: __m256i, sel: __m256i) -> __m256i {
            let a = _mm256_permutevar8x32_epi32(self.0, perm);
            if WIDE {
                let b = _mm256_permutevar8x32_epi32(self.1, perm);
                _mm256_castps_si256(_mm256_blendv_ps(
                    _mm256_castsi256_ps(a),
                    _mm256_castsi256_ps(b),
                    _mm256_castsi256_ps(sel),
                ))
            } else {
                a
            }
        }
    }

    /// Packs 32 `u32` indices into `u8x32` in the layout
    /// `[0..8, 16..24 | 8..16, 24..32]` so `unpacklo_epi8` / `unpackhi_epi8`
    /// directly produce `[0..16]` and `[16..32]` without cross-lane permutes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pack_32_u32_to_u8_interleaved(src: &[u32; 32]) -> __m256i {
        let (chunks, _) = src.as_chunks::<8>();
        let v0 = load_u32x8(&chunks[0]);
        let v1 = load_u32x8(&chunks[1]);
        let v2 = load_u32x8(&chunks[2]);
        let v3 = load_u32x8(&chunks[3]);
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(v0, v1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(v2, v3));
        _mm256_packus_epi16(p01, p23)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn gather_u8<const WIDE: bool>(
        table: ByteTbl<WIDE>,
        indices: &[u32],
        dst: &mut [MaybeUninit<u8>],
    ) -> usize {
        let (idx_chunks, _) = indices.as_chunks::<32>();
        let (dst_chunks, _) = dst.as_chunks_mut::<32>();
        assert!(dst_chunks.len() >= idx_chunks.len());
        for (idx_blk, dst_blk) in idx_chunks.iter().zip(dst_chunks) {
            let raw = pack_32_u32_to_u8_interleaved(idx_blk);
            let idx32 = _mm256_permute4x64_epi64::<0xD8>(raw);
            let sel = _mm256_slli_epi16::<3>(idx32);
            let out = table.lookup(idx32, sel);
            store_256(dst_blk, out);
        }
        idx_chunks.len() * 32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn gather_u16<const WIDE: bool>(
        t_lo: ByteTbl<WIDE>,
        t_hi: ByteTbl<WIDE>,
        indices: &[u32],
        dst: &mut [MaybeUninit<u8>],
    ) -> usize {
        let (idx_chunks, _) = indices.as_chunks::<32>();
        let (dst_chunks, _) = dst.as_chunks_mut::<64>();
        assert!(dst_chunks.len() >= idx_chunks.len());
        for (idx_blk, dst_blk) in idx_chunks.iter().zip(dst_chunks) {
            let idx_raw = pack_32_u32_to_u8_interleaved(idx_blk);
            let sel = _mm256_slli_epi16::<3>(idx_raw);
            let b_lo = t_lo.lookup(idx_raw, sel);
            let b_hi = t_hi.lookup(idx_raw, sel);
            let out0 = _mm256_unpacklo_epi8(b_lo, b_hi);
            let out1 = _mm256_unpackhi_epi8(b_lo, b_hi);
            let (halves, _) = dst_blk.as_chunks_mut::<32>();
            store_256(&mut halves[0], out0);
            store_256(&mut halves[1], out1);
        }
        idx_chunks.len() * 32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn gather_u32<const WIDE: bool>(
        table: DwordTbl<WIDE>,
        indices: &[u32],
        dst: &mut [MaybeUninit<u8>],
    ) -> usize {
        let (idx_chunks, _) = indices.as_chunks::<8>();
        let (dst_chunks, _) = dst.as_chunks_mut::<32>();
        assert!(dst_chunks.len() >= idx_chunks.len());
        for (idx_blk, dst_blk) in idx_chunks.iter().zip(dst_chunks) {
            let idx = load_u32x8(idx_blk);
            let sel = _mm256_slli_epi32::<28>(idx);
            let out = table.lookup(idx, sel);
            store_256(dst_blk, out);
        }
        idx_chunks.len() * 8
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn gather_u64<const WIDE: bool>(
        table: DwordTbl<WIDE>,
        indices: &[u32],
        dst: &mut [MaybeUninit<u8>],
    ) -> usize {
        let (idx_chunks, _) = indices.as_chunks::<4>();
        let (dst_chunks, _) = dst.as_chunks_mut::<32>();
        assert!(dst_chunks.len() >= idx_chunks.len());
        let hi_one = _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1);
        for (idx_blk, dst_blk) in idx_chunks.iter().zip(dst_chunks) {
            let idx4 = load_u32x4(idx_blk);
            let wide = _mm256_cvtepu32_epi64(idx4);
            let dup = _mm256_shuffle_epi32::<0xA0>(wide);
            let perm = _mm256_or_si256(_mm256_slli_epi32::<1>(dup), hi_one);
            let sel = _mm256_slli_epi32::<29>(dup);
            let out = table.lookup(perm, sel);
            store_256(dst_blk, out);
        }
        idx_chunks.len() * 4
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn byte16(lut: &[u8; 16]) -> ByteTbl<false> {
        let v = load_bcast(lut);
        ByteTbl(v, v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn byte32(l0: &[u8; 16], l1: &[u8; 16]) -> ByteTbl<true> {
        ByteTbl(load_bcast(l0), load_bcast(l1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dword8(lut: &[u8; 32]) -> DwordTbl<false> {
        let v = load_256(lut);
        DwordTbl(v, v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dword16(l0: &[u8; 32], l1: &[u8; 32]) -> DwordTbl<true> {
        DwordTbl(load_256(l0), load_256(l1))
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) fn gather_prepared(
        kind: &PreparedKind,
        indices: &[u32],
        dst: &mut [MaybeUninit<u8>],
    ) -> usize {
        match kind {
            PreparedKind::None => 0,
            PreparedKind::U8x16(lut) => gather_u8(byte16(lut), indices, dst),
            PreparedKind::U8x32(lut0, lut1) => gather_u8(byte32(lut0, lut1), indices, dst),
            PreparedKind::U16x16 { lo, hi } => gather_u16(byte16(lo), byte16(hi), indices, dst),
            PreparedKind::U16x32 { lo0, hi0, lo1, hi1 } => {
                gather_u16(byte32(lo0, lo1), byte32(hi0, hi1), indices, dst)
            }
            PreparedKind::U32x8(lut) => gather_u32(dword8(lut), indices, dst),
            PreparedKind::U32x16(lut0, lut1) => gather_u32(dword16(lut0, lut1), indices, dst),
            PreparedKind::U64x4(lut) => gather_u64(dword8(lut), indices, dst),
            PreparedKind::U64x8(lut0, lut1) => gather_u64(dword16(lut0, lut1), indices, dst),
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
pub(in crate::dict) use neon::pack_16_u32_to_u8;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon {
    use std::arch::aarch64::{
        uint8x16_t, uint8x16x2_t, uint8x16x4_t, uint32x4_t, vcombine_u64, vcreate_u64,
        vmovn_high_u16, vmovn_high_u32, vmovn_u16, vmovn_u32, vorrq_u8, vqtbl1q_u8, vqtbl2q_u8,
        vqtbl4q_u8, vreinterpretq_u8_u32, vreinterpretq_u8_u64, vreinterpretq_u32_u64, vshlq_n_u32,
        vst1q_u8, vzip1q_u8, vzip2q_u8,
    };

    use super::{MaybeUninit, PreparedKind};

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u8x16(src: &[u8; 16]) -> uint8x16_t {
        let (q, _) = src.as_chunks::<8>();
        vreinterpretq_u8_u64(vcombine_u64(
            vcreate_u64(u64::from_ne_bytes(q[0])),
            vcreate_u64(u64::from_ne_bytes(q[1])),
        ))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u32x4(src: &[u32; 4]) -> uint32x4_t {
        let lo = u64::from(src[0]) | (u64::from(src[1]) << 32);
        let hi = u64::from(src[2]) | (u64::from(src[3]) << 32);
        vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[expect(unsafe_code)]
    fn store_u8x16(dst: &mut [MaybeUninit<u8>; 16], v: uint8x16_t) {
        // SAFETY: [local] `dst` is 16 contiguous `MaybeUninit<u8>` slots.
        unsafe { vst1q_u8(dst.as_mut_ptr().cast(), v) };
    }

    #[derive(Clone, Copy)]
    enum NeonTbl {
        T16(uint8x16_t),
        T32(uint8x16x2_t),
        T64(uint8x16x4_t),
    }

    impl NeonTbl {
        #[inline]
        #[target_feature(enable = "neon")]
        fn from_16(lut: &[u8; 16]) -> Self {
            Self::T16(load_u8x16(lut))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        fn from_32(lut: &[u8; 32]) -> Self {
            let (p, _) = lut.as_chunks::<16>();
            Self::T32(uint8x16x2_t(load_u8x16(&p[0]), load_u8x16(&p[1])))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        fn from_64(lut: &[u8; 64]) -> Self {
            let (p, _) = lut.as_chunks::<16>();
            Self::T64(uint8x16x4_t(
                load_u8x16(&p[0]),
                load_u8x16(&p[1]),
                load_u8x16(&p[2]),
                load_u8x16(&p[3]),
            ))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        fn lookup(self, idx: uint8x16_t) -> uint8x16_t {
            match self {
                Self::T16(t) => vqtbl1q_u8(t, idx),
                Self::T32(t) => vqtbl2q_u8(t, idx),
                Self::T64(t) => vqtbl4q_u8(t, idx),
            }
        }
    }

    /// Loads and narrows 16 `u32` indices into `uint8x16_t` via `xtn` / `xtn2`.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(in crate::dict) fn pack_16_u32_to_u8(src: &[u32; 16]) -> uint8x16_t {
        let (q, _) = src.as_chunks::<4>();
        let v0 = load_u32x4(&q[0]);
        let v1 = load_u32x4(&q[1]);
        let v2 = load_u32x4(&q[2]);
        let v3 = load_u32x4(&q[3]);
        let u01 = vmovn_high_u32(vmovn_u32(v0), v1);
        let u23 = vmovn_high_u32(vmovn_u32(v2), v3);
        vmovn_high_u16(vmovn_u16(u01), u23)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn gather_u8(t: NeonTbl, indices: &[u32], dst: &mut [MaybeUninit<u8>]) -> usize {
        let (idx_chunks, _) = indices.as_chunks::<16>();
        let (dst_chunks, _) = dst.as_chunks_mut::<16>();
        assert!(dst_chunks.len() >= idx_chunks.len());
        for (idx_blk, dst_blk) in idx_chunks.iter().zip(dst_chunks) {
            let idx = pack_16_u32_to_u8(idx_blk);
            store_u8x16(dst_blk, t.lookup(idx));
        }
        idx_chunks.len() * 16
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn gather_u16(
        t_lo: NeonTbl,
        t_hi: NeonTbl,
        indices: &[u32],
        dst: &mut [MaybeUninit<u8>],
    ) -> usize {
        let (idx_chunks, _) = indices.as_chunks::<16>();
        let (dst_chunks, _) = dst.as_chunks_mut::<32>();
        assert!(dst_chunks.len() >= idx_chunks.len());
        for (idx_blk, dst_blk) in idx_chunks.iter().zip(dst_chunks) {
            let idx = pack_16_u32_to_u8(idx_blk);
            let b_lo = t_lo.lookup(idx);
            let b_hi = t_hi.lookup(idx);
            let (halves, _) = dst_blk.as_chunks_mut::<16>();
            store_u8x16(&mut halves[0], vzip1q_u8(b_lo, b_hi));
            store_u8x16(&mut halves[1], vzip2q_u8(b_lo, b_hi));
        }
        idx_chunks.len() * 16
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn gather_u32(t: NeonTbl, indices: &[u32], dst: &mut [MaybeUninit<u8>]) -> usize {
        const BCAST4: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        const OFF4: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let (idx_chunks, _) = indices.as_chunks::<4>();
        let (dst_chunks, _) = dst.as_chunks_mut::<16>();
        assert!(dst_chunks.len() >= idx_chunks.len());
        let bcast = load_u8x16(&BCAST4);
        let off = load_u8x16(&OFF4);
        for (idx_blk, dst_blk) in idx_chunks.iter().zip(dst_chunks) {
            let shl = vreinterpretq_u8_u32(vshlq_n_u32::<2>(load_u32x4(idx_blk)));
            let b_idx = vorrq_u8(vqtbl1q_u8(shl, bcast), off);
            store_u8x16(dst_blk, t.lookup(b_idx));
        }
        idx_chunks.len() * 4
    }

    #[inline(never)]
    #[target_feature(enable = "neon")]
    pub(super) fn gather_prepared(
        kind: &PreparedKind,
        indices: &[u32],
        dst: &mut [MaybeUninit<u8>],
    ) -> usize {
        match kind {
            PreparedKind::None => 0,
            PreparedKind::U8x16(lut) => gather_u8(NeonTbl::from_16(lut), indices, dst),
            PreparedKind::U8x32(lut) => gather_u8(NeonTbl::from_32(lut), indices, dst),
            PreparedKind::U8x64(lut) => gather_u8(NeonTbl::from_64(lut), indices, dst),
            PreparedKind::U16x16 { lo, hi } => {
                gather_u16(NeonTbl::from_16(lo), NeonTbl::from_16(hi), indices, dst)
            }
            PreparedKind::U16x32 { lo, hi } => {
                gather_u16(NeonTbl::from_32(lo), NeonTbl::from_32(hi), indices, dst)
            }
            PreparedKind::U16x64 { lo, hi } => {
                gather_u16(NeonTbl::from_64(lo), NeonTbl::from_64(hi), indices, dst)
            }
            PreparedKind::U32x4(lut) => gather_u32(NeonTbl::from_16(lut), indices, dst),
            PreparedKind::U32x8(lut) => gather_u32(NeonTbl::from_32(lut), indices, dst),
            PreparedKind::U32x16(lut) => gather_u32(NeonTbl::from_64(lut), indices, dst),
        }
    }
}
