//! In-register small-dictionary SIMD LUT gather kernels (`AVX2` on `x86_64`,
//! `NEON` on `aarch64`) for small primitive dictionaries.
//!
//! Uses only register-resident shuffles (`vpshufb` / `vpermd` on AVX2;
//! `vqtbl1q_u8` / `vqtbl2q_u8` / `vqtbl4q_u8` on NEON) — never `vpgather*` —
//! and is gated on padding-free primitive types via [`is_lut_primitive`] so
//! copying elements bitwise through SIMD registers is always sound.
//!
//! Tables and CPU feature checks are prepared once per decode call in
//! [`PreparedLut`] so block-level gathers never rebuild LUTs per 256 rows.

use std::any::TypeId;

/// Returns `true` for padding-free 1-, 2-, 4-, and 8-byte primitive types
/// eligible for bitwise SIMD LUT gather. Constant-folded per monomorphized `T`.
#[inline(always)]
pub(super) fn is_lut_primitive<T: 'static>() -> bool {
    let id = TypeId::of::<T>();
    id == TypeId::of::<u8>()
        || id == TypeId::of::<i8>()
        || id == TypeId::of::<u16>()
        || id == TypeId::of::<i16>()
        || id == TypeId::of::<u32>()
        || id == TypeId::of::<i32>()
        || id == TypeId::of::<f32>()
        || id == TypeId::of::<u64>()
        || id == TypeId::of::<i64>()
        || id == TypeId::of::<f64>()
        || id == TypeId::of::<[u8; 1]>()
        || id == TypeId::of::<[u8; 2]>()
        || id == TypeId::of::<[u8; 4]>()
        || id == TypeId::of::<[u8; 8]>()
}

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
            if eligible && std::is_x86_feature_detected!("avx2") {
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

/// Attempts an in-register SIMD LUT gather of `indices` from raw `U`
/// dictionary entries into `dst` using the pre-built `prepared` tables.
///
/// Returns `true` if the gather was completed via SIMD LUT, or `false` if the
/// caller should fall back to general scalar/prefetched gather.
///
/// # Safety
///
/// `prepared` must have been created from `dict` (length `dict_len`), every
/// index in `indices` must be strictly less than `dict_len`, and `dst` must be
/// writable for `indices.len()` unaligned `U` elements.
#[inline(always)]
pub(super) unsafe fn try_gather_small_lut_unit<U: Copy>(
    dict: *const U,
    prepared: &PreparedLut,
    indices: &[u32],
    dst: *mut U,
) -> bool {
    if !matches!(size_of::<U>(), 1 | 2 | 4 | 8) || indices.len() < prepared.min_indices() {
        return false;
    }

    #[cfg(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    ))]
    {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `prepared` was only populated after AVX2 detection; every
        // index is `< dict_len` and `dst` has `indices.len() * size_of::<U>()`
        // writable bytes.
        let done = unsafe { avx2::gather_prepared(&prepared.kind, indices, dst.cast::<u8>()) };

        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64; every index is `< dict_len` and
        // `dst` has `indices.len() * size_of::<U>()` writable bytes.
        let done = unsafe { neon::gather_prepared(&prepared.kind, indices, dst.cast::<u8>()) };

        for i in done..indices.len() {
            // SAFETY: `i < indices.len()`, the index is `< dict_len`, and `dst`
            // is writable for `indices.len()` unaligned `U` elements.
            unsafe {
                let v = dict
                    .add(*indices.get_unchecked(i) as usize)
                    .read_unaligned();
                dst.add(i).write_unaligned(v);
            }
        }
        true
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    {
        let _ = (dict, prepared, indices, dst);
        false
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm_loadu_si128, _mm256_blendv_epi8, _mm256_blendv_ps,
        _mm256_broadcastsi128_si256, _mm256_castps_si256, _mm256_castsi256_ps,
        _mm256_cvtepu32_epi64, _mm256_loadu_si256, _mm256_or_si256, _mm256_packus_epi16,
        _mm256_packus_epi32, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32,
        _mm256_setr_epi32, _mm256_shuffle_epi8, _mm256_shuffle_epi32, _mm256_slli_epi16,
        _mm256_slli_epi32, _mm256_storeu_si256, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };

    use super::PreparedKind;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_bcast(lut: &[u8; 16]) -> __m256i {
        // SAFETY: `lut` has 16 readable bytes; unaligned 128-bit load is valid.
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.as_ptr().cast())) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_256(lut: &[u8; 32]) -> __m256i {
        // SAFETY: `lut` has 32 readable bytes; unaligned 256-bit load is valid.
        unsafe { _mm256_loadu_si256(lut.as_ptr().cast()) }
    }

    trait Avx2ByteTbl: Copy {
        /// Looks up 32 byte lanes using `idx` and selector `sel = idx << 3`
        /// (ignored by single-register 16-entry tables).
        ///
        /// # Safety
        ///
        /// Caller must run with AVX2 enabled.
        unsafe fn lookup(self, idx: __m256i, sel: __m256i) -> __m256i;
    }

    #[derive(Clone, Copy)]
    struct ByteTbl16(__m256i);

    #[derive(Clone, Copy)]
    struct ByteTbl32(__m256i, __m256i);

    impl Avx2ByteTbl for ByteTbl16 {
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn lookup(self, idx: __m256i, _sel: __m256i) -> __m256i {
            _mm256_shuffle_epi8(self.0, idx)
        }
    }

    impl Avx2ByteTbl for ByteTbl32 {
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn lookup(self, idx: __m256i, sel: __m256i) -> __m256i {
            let a = _mm256_shuffle_epi8(self.0, idx);
            let b = _mm256_shuffle_epi8(self.1, idx);
            _mm256_blendv_epi8(a, b, sel)
        }
    }

    trait Avx2DwordTbl: Copy {
        /// Permutes 8 `u32` lanes using `perm` and blends halves using the sign
        /// bits of `sel` (ignored by single-register 8-dword tables).
        ///
        /// # Safety
        ///
        /// Caller must run with AVX2 enabled.
        unsafe fn lookup(self, perm: __m256i, sel: __m256i) -> __m256i;
    }

    #[derive(Clone, Copy)]
    struct DwordTbl8(__m256i);

    #[derive(Clone, Copy)]
    struct DwordTbl16(__m256i, __m256i);

    impl Avx2DwordTbl for DwordTbl8 {
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn lookup(self, perm: __m256i, _sel: __m256i) -> __m256i {
            _mm256_permutevar8x32_epi32(self.0, perm)
        }
    }

    impl Avx2DwordTbl for DwordTbl16 {
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn lookup(self, perm: __m256i, sel: __m256i) -> __m256i {
            let a = _mm256_permutevar8x32_epi32(self.0, perm);
            let b = _mm256_permutevar8x32_epi32(self.1, perm);
            _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(a),
                _mm256_castsi256_ps(b),
                _mm256_castsi256_ps(sel),
            ))
        }
    }

    /// Packs 32 `u32` indices into `u8x32` in the layout
    /// `[0..8, 16..24 | 8..16, 24..32]` so `unpacklo_epi8` / `unpackhi_epi8`
    /// directly produce `[0..16]` and `[16..32]` without cross-lane permutes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pack_32_u32_to_u8_interleaved(src: *const u32) -> __m256i {
        // SAFETY: caller guarantees `src` is readable for 32 `u32`s.
        unsafe {
            let v0 = _mm256_loadu_si256(src.cast());
            let v1 = _mm256_loadu_si256(src.add(8).cast());
            let v2 = _mm256_loadu_si256(src.add(16).cast());
            let v3 = _mm256_loadu_si256(src.add(24).cast());
            let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(v0, v1));
            let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(v2, v3));
            _mm256_packus_epi16(p01, p23)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_u8<T: Avx2ByteTbl>(table: T, indices: &[u32], dst: *mut u8) -> usize {
        let chunks = indices.len() / 32;
        let idx_ptr = indices.as_ptr();
        for c in 0..chunks {
            // SAFETY: AVX2 is active; `idx_ptr` covers `chunks * 32` readable
            // `u32`s and `dst` covers `chunks * 32` writable bytes.
            unsafe {
                let raw = pack_32_u32_to_u8_interleaved(idx_ptr.add(c * 32));
                let idx32 = _mm256_permute4x64_epi64::<0xD8>(raw);
                let sel = _mm256_slli_epi16::<3>(idx32);
                let out = table.lookup(idx32, sel);
                _mm256_storeu_si256(dst.add(c * 32).cast(), out);
            }
        }
        chunks * 32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_u16<T: Avx2ByteTbl>(t_lo: T, t_hi: T, indices: &[u32], dst: *mut u8) -> usize {
        let chunks = indices.len() / 32;
        let idx_ptr = indices.as_ptr();
        for c in 0..chunks {
            // SAFETY: AVX2 is active; `idx_ptr` covers `chunks * 32` readable
            // `u32`s and `dst` covers `chunks * 64` writable bytes.
            unsafe {
                let idx_raw = pack_32_u32_to_u8_interleaved(idx_ptr.add(c * 32));
                let sel = _mm256_slli_epi16::<3>(idx_raw);
                let b_lo = t_lo.lookup(idx_raw, sel);
                let b_hi = t_hi.lookup(idx_raw, sel);
                let out0 = _mm256_unpacklo_epi8(b_lo, b_hi);
                let out1 = _mm256_unpackhi_epi8(b_lo, b_hi);
                _mm256_storeu_si256(dst.add(c * 64).cast(), out0);
                _mm256_storeu_si256(dst.add(c * 64 + 32).cast(), out1);
            }
        }
        chunks * 32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_u32<T: Avx2DwordTbl>(table: T, indices: &[u32], dst: *mut u8) -> usize {
        let chunks = indices.len() / 8;
        let idx_ptr = indices.as_ptr();
        for c in 0..chunks {
            // SAFETY: AVX2 is active; `idx_ptr` covers `chunks * 8` readable
            // `u32`s and `dst` covers `chunks * 32` writable bytes.
            unsafe {
                let idx = _mm256_loadu_si256(idx_ptr.add(c * 8).cast());
                let sel = _mm256_slli_epi32::<28>(idx);
                let out = table.lookup(idx, sel);
                _mm256_storeu_si256(dst.add(c * 32).cast(), out);
            }
        }
        chunks * 8
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_u64<T: Avx2DwordTbl>(table: T, indices: &[u32], dst: *mut u8) -> usize {
        let chunks = indices.len() / 4;
        let idx_ptr = indices.as_ptr();
        let hi_one = _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1);
        for c in 0..chunks {
            // SAFETY: AVX2 is active; `idx_ptr` covers `chunks * 4` readable
            // `u32`s and `dst` covers `chunks * 32` writable bytes.
            unsafe {
                let idx4 = _mm_loadu_si128(idx_ptr.add(c * 4).cast());
                let wide = _mm256_cvtepu32_epi64(idx4);
                let dup = _mm256_shuffle_epi32::<0xA0>(wide);
                let perm = _mm256_or_si256(_mm256_slli_epi32::<1>(dup), hi_one);
                let sel = _mm256_slli_epi32::<29>(dup);
                let out = table.lookup(perm, sel);
                _mm256_storeu_si256(dst.add(c * 32).cast(), out);
            }
        }
        chunks * 4
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gather_prepared(
        kind: &PreparedKind,
        indices: &[u32],
        dst: *mut u8,
    ) -> usize {
        // SAFETY: AVX2 is active; caller guarantees every index is `< dict_len`
        // and `dst` holds `indices.len() * width` writable bytes for `kind`.
        unsafe {
            match kind {
                PreparedKind::None => 0,
                PreparedKind::U8x16(lut) => gather_u8(ByteTbl16(load_bcast(lut)), indices, dst),
                PreparedKind::U8x32(lut0, lut1) => {
                    gather_u8(ByteTbl32(load_bcast(lut0), load_bcast(lut1)), indices, dst)
                }
                PreparedKind::U16x16 { lo, hi } => gather_u16(
                    ByteTbl16(load_bcast(lo)),
                    ByteTbl16(load_bcast(hi)),
                    indices,
                    dst,
                ),
                PreparedKind::U16x32 { lo0, hi0, lo1, hi1 } => gather_u16(
                    ByteTbl32(load_bcast(lo0), load_bcast(lo1)),
                    ByteTbl32(load_bcast(hi0), load_bcast(hi1)),
                    indices,
                    dst,
                ),
                PreparedKind::U32x8(lut) => gather_u32(DwordTbl8(load_256(lut)), indices, dst),
                PreparedKind::U32x16(lut0, lut1) => {
                    gather_u32(DwordTbl16(load_256(lut0), load_256(lut1)), indices, dst)
                }
                PreparedKind::U64x4(lut) => gather_u64(DwordTbl8(load_256(lut)), indices, dst),
                PreparedKind::U64x8(lut0, lut1) => {
                    gather_u64(DwordTbl16(load_256(lut0), load_256(lut1)), indices, dst)
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
pub(in crate::dict) use neon::pack_16_u32_to_u8;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon {
    use std::arch::aarch64::{
        uint8x16_t, uint8x16x2_t, uint8x16x4_t, vld1q_u8, vld1q_u32, vmovn_high_u16,
        vmovn_high_u32, vmovn_u16, vmovn_u32, vorrq_u8, vqtbl1q_u8, vqtbl2q_u8, vqtbl4q_u8,
        vreinterpretq_u8_u32, vshlq_n_u32, vst1q_u8, vzip1q_u8, vzip2q_u8,
    };

    use super::PreparedKind;

    trait NeonTbl: Copy {
        type Bytes;

        fn load(lut: &Self::Bytes) -> Self;

        fn lookup(self, idx: uint8x16_t) -> uint8x16_t;
    }

    impl NeonTbl for uint8x16_t {
        type Bytes = [u8; 16];

        #[inline(always)]
        fn load(lut: &[u8; 16]) -> Self {
            // SAFETY: NEON is baseline on aarch64 and `lut` has 16 readable bytes.
            unsafe { vld1q_u8(lut.as_ptr()) }
        }

        #[inline(always)]
        fn lookup(self, idx: uint8x16_t) -> uint8x16_t {
            // SAFETY: NEON is baseline on aarch64.
            unsafe { vqtbl1q_u8(self, idx) }
        }
    }

    impl NeonTbl for uint8x16x2_t {
        type Bytes = [u8; 32];

        #[inline(always)]
        fn load(lut: &[u8; 32]) -> Self {
            // SAFETY: NEON is baseline on aarch64 and `lut` has 32 readable bytes.
            unsafe { uint8x16x2_t(vld1q_u8(lut.as_ptr()), vld1q_u8(lut.as_ptr().add(16))) }
        }

        #[inline(always)]
        fn lookup(self, idx: uint8x16_t) -> uint8x16_t {
            // SAFETY: NEON is baseline on aarch64.
            unsafe { vqtbl2q_u8(self, idx) }
        }
    }

    impl NeonTbl for uint8x16x4_t {
        type Bytes = [u8; 64];

        #[inline(always)]
        fn load(lut: &[u8; 64]) -> Self {
            // SAFETY: NEON is baseline on aarch64 and `lut` has 64 readable bytes.
            unsafe {
                uint8x16x4_t(
                    vld1q_u8(lut.as_ptr()),
                    vld1q_u8(lut.as_ptr().add(16)),
                    vld1q_u8(lut.as_ptr().add(32)),
                    vld1q_u8(lut.as_ptr().add(48)),
                )
            }
        }

        #[inline(always)]
        fn lookup(self, idx: uint8x16_t) -> uint8x16_t {
            // SAFETY: NEON is baseline on aarch64.
            unsafe { vqtbl4q_u8(self, idx) }
        }
    }

    /// Loads and narrows 16 `u32` indices into `uint8x16_t` via `xtn` / `xtn2`.
    ///
    /// # Safety
    ///
    /// `src` must be readable for 16 `u32` elements (unaligned reads are valid).
    #[inline(always)]
    pub(in crate::dict) unsafe fn pack_16_u32_to_u8(src: *const u32) -> uint8x16_t {
        // SAFETY: caller guarantees `src` is readable for 16 `u32`s.
        unsafe {
            let v0 = vld1q_u32(src);
            let v1 = vld1q_u32(src.add(4));
            let v2 = vld1q_u32(src.add(8));
            let v3 = vld1q_u32(src.add(12));
            let u01 = vmovn_high_u32(vmovn_u32(v0), v1);
            let u23 = vmovn_high_u32(vmovn_u32(v2), v3);
            vmovn_high_u16(vmovn_u16(u01), u23)
        }
    }

    #[inline(always)]
    unsafe fn gather_u8<T: NeonTbl>(lut: &T::Bytes, indices: &[u32], dst: *mut u8) -> usize {
        let chunks = indices.len() / 16;
        let idx_ptr = indices.as_ptr();
        let t = T::load(lut);
        // SAFETY: `idx_ptr` covers `chunks * 16` readable `u32`s and `dst`
        // covers `chunks * 16` writable bytes.
        unsafe {
            for c in 0..chunks {
                let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                vst1q_u8(dst.add(c * 16), t.lookup(idx));
            }
        }
        chunks * 16
    }

    #[inline(always)]
    unsafe fn gather_u16<T: NeonTbl>(
        lo: &T::Bytes,
        hi: &T::Bytes,
        indices: &[u32],
        dst: *mut u8,
    ) -> usize {
        let chunks = indices.len() / 16;
        let idx_ptr = indices.as_ptr();
        let t_lo = T::load(lo);
        let t_hi = T::load(hi);
        // SAFETY: `idx_ptr` covers `chunks * 16` readable `u32`s and `dst`
        // covers `chunks * 32` writable bytes.
        unsafe {
            for c in 0..chunks {
                let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                let b_lo = t_lo.lookup(idx);
                let b_hi = t_hi.lookup(idx);
                vst1q_u8(dst.add(c * 32), vzip1q_u8(b_lo, b_hi));
                vst1q_u8(dst.add(c * 32 + 16), vzip2q_u8(b_lo, b_hi));
            }
        }
        chunks * 16
    }

    #[inline(always)]
    unsafe fn gather_u32<T: NeonTbl>(lut: &T::Bytes, indices: &[u32], dst: *mut u8) -> usize {
        const BCAST4: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        const OFF4: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let chunks = indices.len() / 4;
        let idx_ptr = indices.as_ptr();
        let t = T::load(lut);
        // SAFETY: `BCAST4` and `OFF4` have 16 readable bytes; `idx_ptr` covers
        // `chunks * 4` readable `u32`s and `dst` covers `chunks * 16` writable bytes.
        unsafe {
            let bcast = vld1q_u8(BCAST4.as_ptr());
            let off = vld1q_u8(OFF4.as_ptr());
            for c in 0..chunks {
                let shl = vreinterpretq_u8_u32(vshlq_n_u32::<2>(vld1q_u32(idx_ptr.add(c * 4))));
                let b_idx = vorrq_u8(vqtbl1q_u8(shl, bcast), off);
                vst1q_u8(dst.add(c * 16), t.lookup(b_idx));
            }
        }
        chunks * 4
    }

    #[inline(never)]
    pub(super) unsafe fn gather_prepared(
        kind: &PreparedKind,
        indices: &[u32],
        dst: *mut u8,
    ) -> usize {
        // SAFETY: caller guarantees every index is `< dict_len` and `dst` holds
        // `indices.len() * width` writable bytes for `kind`.
        unsafe {
            match kind {
                PreparedKind::None => 0,
                PreparedKind::U8x16(lut) => gather_u8::<uint8x16_t>(lut, indices, dst),
                PreparedKind::U8x32(lut) => gather_u8::<uint8x16x2_t>(lut, indices, dst),
                PreparedKind::U8x64(lut) => gather_u8::<uint8x16x4_t>(lut, indices, dst),
                PreparedKind::U16x16 { lo, hi } => gather_u16::<uint8x16_t>(lo, hi, indices, dst),
                PreparedKind::U16x32 { lo, hi } => gather_u16::<uint8x16x2_t>(lo, hi, indices, dst),
                PreparedKind::U16x64 { lo, hi } => gather_u16::<uint8x16x4_t>(lo, hi, indices, dst),
                PreparedKind::U32x4(lut) => gather_u32::<uint8x16_t>(lut, indices, dst),
                PreparedKind::U32x8(lut) => gather_u32::<uint8x16x2_t>(lut, indices, dst),
                PreparedKind::U32x16(lut) => gather_u32::<uint8x16x4_t>(lut, indices, dst),
            }
        }
    }
}
