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
use std::mem::MaybeUninit;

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
    /// Prepares LUT tables once for `dict` when `T` and `dict.len()` qualify
    /// for in-register SIMD LUT gather on the current CPU.
    #[inline]
    pub(super) fn prepare<T: Copy + 'static>(dict: &[T]) -> Self {
        if !is_lut_primitive::<T>() || dict.is_empty() {
            return Self {
                kind: PreparedKind::None,
            };
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            let width = size_of::<T>();
            let dlen = dict.len();
            let eligible = matches!((width, dlen), (1 | 2, 1..=32) | (4, 1..=16) | (8, 1..=8));
            if eligible && std::is_x86_feature_detected!("avx2") {
                // SAFETY: `T` is a padding-free primitive (`is_lut_primitive::<T>()`),
                // so viewing `dict` as initialized bytes is sound.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        dict.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(dict),
                    )
                };
                return Self {
                    kind: prepare_avx2(bytes, width, dlen),
                };
            }
        }

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // Restrict NEON LUTs to widths 1, 2, and 4: 8-byte `vqtbl` takes
            // 7 NEON uops per 2 elements, where unrolled scalar loads are faster.
            let width = size_of::<T>();
            let dlen = dict.len();
            let eligible = matches!((width, dlen), (1 | 2, 1..=64) | (4, 1..=16));
            if eligible {
                // SAFETY: `T` is a padding-free primitive (`is_lut_primitive::<T>()`),
                // so viewing `dict` as initialized bytes is sound.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        dict.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(dict),
                    )
                };
                return Self {
                    kind: prepare_neon(bytes, width, dlen),
                };
            }
        }

        Self {
            kind: PreparedKind::None,
        }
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

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(never)]
fn prepare_avx2(dict: &[u8], width: usize, dlen: usize) -> PreparedKind {
    match width {
        1 if dlen <= 16 => {
            let mut lut = [0u8; 16];
            lut[..dlen].copy_from_slice(&dict[..dlen]);
            PreparedKind::U8x16(lut)
        }
        1 => {
            let mut lut0 = [0u8; 16];
            let mut lut1 = [0u8; 16];
            lut0.copy_from_slice(&dict[..16]);
            lut1[..dlen - 16].copy_from_slice(&dict[16..dlen]);
            PreparedKind::U8x32(lut0, lut1)
        }
        2 if dlen <= 16 => {
            let mut lo = [0u8; 16];
            let mut hi = [0u8; 16];
            for k in 0..dlen {
                lo[k] = dict[2 * k];
                hi[k] = dict[2 * k + 1];
            }
            PreparedKind::U16x16 { lo, hi }
        }
        2 => {
            let mut lo0 = [0u8; 16];
            let mut hi0 = [0u8; 16];
            let mut lo1 = [0u8; 16];
            let mut hi1 = [0u8; 16];
            for k in 0..16 {
                lo0[k] = dict[2 * k];
                hi0[k] = dict[2 * k + 1];
            }
            for k in 16..dlen {
                lo1[k - 16] = dict[2 * k];
                hi1[k - 16] = dict[2 * k + 1];
            }
            PreparedKind::U16x32 { lo0, hi0, lo1, hi1 }
        }
        4 if dlen <= 8 => {
            let mut lut = [0u8; 32];
            lut[..dlen * 4].copy_from_slice(&dict[..dlen * 4]);
            PreparedKind::U32x8(lut)
        }
        4 => {
            let mut lut0 = [0u8; 32];
            let mut lut1 = [0u8; 32];
            lut0.copy_from_slice(&dict[..32]);
            lut1[..(dlen - 8) * 4].copy_from_slice(&dict[32..dlen * 4]);
            PreparedKind::U32x16(lut0, lut1)
        }
        8 if dlen <= 4 => {
            let mut lut = [0u8; 32];
            lut[..dlen * 8].copy_from_slice(&dict[..dlen * 8]);
            PreparedKind::U64x4(lut)
        }
        8 => {
            let mut lut0 = [0u8; 32];
            let mut lut1 = [0u8; 32];
            lut0.copy_from_slice(&dict[..32]);
            lut1[..(dlen - 4) * 8].copy_from_slice(&dict[32..dlen * 8]);
            PreparedKind::U64x8(lut0, lut1)
        }
        _ => PreparedKind::None,
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(never)]
fn prepare_neon(dict: &[u8], width: usize, dlen: usize) -> PreparedKind {
    match width {
        1 if dlen <= 16 => {
            let mut lut = [0u8; 16];
            lut[..dlen].copy_from_slice(&dict[..dlen]);
            PreparedKind::U8x16(lut)
        }
        1 if dlen <= 32 => {
            let mut lut = [0u8; 32];
            lut[..dlen].copy_from_slice(&dict[..dlen]);
            PreparedKind::U8x32(lut)
        }
        1 => {
            let mut lut = [0u8; 64];
            lut[..dlen].copy_from_slice(&dict[..dlen]);
            PreparedKind::U8x64(lut)
        }
        2 if dlen <= 16 => {
            let mut lo = [0u8; 16];
            let mut hi = [0u8; 16];
            for k in 0..dlen {
                lo[k] = dict[2 * k];
                hi[k] = dict[2 * k + 1];
            }
            PreparedKind::U16x16 { lo, hi }
        }
        2 if dlen <= 32 => {
            let mut lo = [0u8; 32];
            let mut hi = [0u8; 32];
            for k in 0..dlen {
                lo[k] = dict[2 * k];
                hi[k] = dict[2 * k + 1];
            }
            PreparedKind::U16x32 { lo, hi }
        }
        2 => {
            let mut lo = [0u8; 64];
            let mut hi = [0u8; 64];
            for k in 0..dlen {
                lo[k] = dict[2 * k];
                hi[k] = dict[2 * k + 1];
            }
            PreparedKind::U16x64 { lo, hi }
        }
        4 if dlen <= 4 => {
            let mut lut = [0u8; 16];
            lut[..dlen * 4].copy_from_slice(&dict[..dlen * 4]);
            PreparedKind::U32x4(lut)
        }
        4 if dlen <= 8 => {
            let mut lut = [0u8; 32];
            lut[..dlen * 4].copy_from_slice(&dict[..dlen * 4]);
            PreparedKind::U32x8(lut)
        }
        4 => {
            let mut lut = [0u8; 64];
            lut[..dlen * 4].copy_from_slice(&dict[..dlen * 4]);
            PreparedKind::U32x16(lut)
        }
        _ => PreparedKind::None,
    }
}

/// Attempts an in-register SIMD LUT gather of `indices` from `dict` into `dst`
/// using the pre-built `prepared` tables.
///
/// Returns `true` if the gather was completed via SIMD LUT, or `false` if the
/// caller should fall back to general scalar/prefetched gather.
///
/// # Safety
///
/// `prepared` must have been created from `dict`, every index in `indices`
/// must be strictly less than `dict.len()`, and `dst.len() == indices.len()`.
#[inline(always)]
pub(super) unsafe fn try_gather_small_lut<T: Copy + 'static>(
    dict: &[T],
    prepared: &PreparedLut,
    indices: &[u32],
    dst: &mut [MaybeUninit<T>],
) -> bool {
    debug_assert_eq!(indices.len(), dst.len());
    if !is_lut_primitive::<T>() || indices.len() < prepared.min_indices() {
        return false;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let dst_bytes = dst.as_mut_ptr().cast::<u8>();
        // SAFETY: `prepared` was only populated after AVX2 detection; every
        // index is `< dict.len()` and `dst_bytes` has `indices.len() * size_of::<T>()`
        // writable bytes.
        let done = unsafe { avx2::gather_prepared(&prepared.kind, indices, dst_bytes) };
        // SAFETY: `done..indices.len()` indices are `< dict.len()`.
        for i in done..indices.len() {
            unsafe {
                dst.get_unchecked_mut(i)
                    .write(*dict.get_unchecked(*indices.get_unchecked(i) as usize));
            }
        }
        true
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        let dst_bytes = dst.as_mut_ptr().cast::<u8>();
        // SAFETY: NEON is baseline on aarch64; every index is `< dict.len()`
        // and `dst_bytes` has `indices.len() * size_of::<T>()` writable bytes.
        let done = unsafe { neon::gather_prepared(&prepared.kind, indices, dst_bytes) };
        // SAFETY: `done..indices.len()` indices are `< dict.len()`.
        for i in done..indices.len() {
            unsafe {
                dst.get_unchecked_mut(i)
                    .write(*dict.get_unchecked(*indices.get_unchecked(i) as usize));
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

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gather_prepared(
        kind: &PreparedKind,
        indices: &[u32],
        dst: *mut u8,
    ) -> usize {
        let idx_ptr = indices.as_ptr();
        match kind {
            PreparedKind::None => 0,
            PreparedKind::U8x16(lut) => {
                let chunks = indices.len() / 32;
                // SAFETY: `lut` has 16 bytes; `idx_ptr` and `dst` cover `chunks * 32` items.
                unsafe {
                    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.as_ptr().cast()));
                    for c in 0..chunks {
                        let raw = pack_32_u32_to_u8_interleaved(idx_ptr.add(c * 32));
                        let idx32 = _mm256_permute4x64_epi64::<0xD8>(raw);
                        let out = _mm256_shuffle_epi8(table, idx32);
                        _mm256_storeu_si256(dst.add(c * 32).cast(), out);
                    }
                }
                chunks * 32
            }
            PreparedKind::U8x32(lut0, lut1) => {
                let chunks = indices.len() / 32;
                // SAFETY: `lut0`/`lut1` have 16 bytes; `idx_ptr` and `dst` cover `chunks * 32` items.
                unsafe {
                    let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut0.as_ptr().cast()));
                    let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut1.as_ptr().cast()));
                    for c in 0..chunks {
                        let raw = pack_32_u32_to_u8_interleaved(idx_ptr.add(c * 32));
                        let idx32 = _mm256_permute4x64_epi64::<0xD8>(raw);
                        let sel = _mm256_slli_epi16::<3>(idx32);
                        let a = _mm256_shuffle_epi8(t0, idx32);
                        let b = _mm256_shuffle_epi8(t1, idx32);
                        let out = _mm256_blendv_epi8(a, b, sel);
                        _mm256_storeu_si256(dst.add(c * 32).cast(), out);
                    }
                }
                chunks * 32
            }
            PreparedKind::U16x16 { lo, hi } => {
                let chunks = indices.len() / 32;
                // SAFETY: `lo`/`hi` have 16 bytes; `idx_ptr` covers `chunks * 32`
                // `u32`s and `dst` covers `chunks * 64` bytes.
                unsafe {
                    let t_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr().cast()));
                    let t_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr().cast()));
                    for c in 0..chunks {
                        let idx_raw = pack_32_u32_to_u8_interleaved(idx_ptr.add(c * 32));
                        let b_lo = _mm256_shuffle_epi8(t_lo, idx_raw);
                        let b_hi = _mm256_shuffle_epi8(t_hi, idx_raw);
                        let out0 = _mm256_unpacklo_epi8(b_lo, b_hi);
                        let out1 = _mm256_unpackhi_epi8(b_lo, b_hi);
                        _mm256_storeu_si256(dst.add(c * 64).cast(), out0);
                        _mm256_storeu_si256(dst.add(c * 64 + 32).cast(), out1);
                    }
                }
                chunks * 32
            }
            PreparedKind::U16x32 { lo0, hi0, lo1, hi1 } => {
                let chunks = indices.len() / 32;
                // SAFETY: LUTs have 16 bytes; `idx_ptr` covers `chunks * 32` `u32`s
                // and `dst` covers `chunks * 64` bytes.
                unsafe {
                    let t_lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo0.as_ptr().cast()));
                    let t_hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi0.as_ptr().cast()));
                    let t_lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo1.as_ptr().cast()));
                    let t_hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi1.as_ptr().cast()));
                    for c in 0..chunks {
                        let idx_raw = pack_32_u32_to_u8_interleaved(idx_ptr.add(c * 32));
                        let sel = _mm256_slli_epi16::<3>(idx_raw);
                        let b_lo = _mm256_blendv_epi8(
                            _mm256_shuffle_epi8(t_lo0, idx_raw),
                            _mm256_shuffle_epi8(t_lo1, idx_raw),
                            sel,
                        );
                        let b_hi = _mm256_blendv_epi8(
                            _mm256_shuffle_epi8(t_hi0, idx_raw),
                            _mm256_shuffle_epi8(t_hi1, idx_raw),
                            sel,
                        );
                        let out0 = _mm256_unpacklo_epi8(b_lo, b_hi);
                        let out1 = _mm256_unpackhi_epi8(b_lo, b_hi);
                        _mm256_storeu_si256(dst.add(c * 64).cast(), out0);
                        _mm256_storeu_si256(dst.add(c * 64 + 32).cast(), out1);
                    }
                }
                chunks * 32
            }
            PreparedKind::U32x8(lut) => {
                let chunks = indices.len() / 8;
                // SAFETY: `lut` has 32 bytes; `idx_ptr` and `dst` cover `chunks * 8` items.
                unsafe {
                    let table = _mm256_loadu_si256(lut.as_ptr().cast());
                    for c in 0..chunks {
                        let idx = _mm256_loadu_si256(idx_ptr.add(c * 8).cast());
                        let out = _mm256_permutevar8x32_epi32(table, idx);
                        _mm256_storeu_si256(dst.add(c * 32).cast(), out);
                    }
                }
                chunks * 8
            }
            PreparedKind::U32x16(lut0, lut1) => {
                let chunks = indices.len() / 8;
                // SAFETY: `lut0`/`lut1` have 32 bytes; `idx_ptr` and `dst` cover `chunks * 8` items.
                unsafe {
                    let t0 = _mm256_loadu_si256(lut0.as_ptr().cast());
                    let t1 = _mm256_loadu_si256(lut1.as_ptr().cast());
                    for c in 0..chunks {
                        let idx = _mm256_loadu_si256(idx_ptr.add(c * 8).cast());
                        let a = _mm256_permutevar8x32_epi32(t0, idx);
                        let b = _mm256_permutevar8x32_epi32(t1, idx);
                        let sel = _mm256_slli_epi32::<28>(idx);
                        let out = _mm256_castps_si256(_mm256_blendv_ps(
                            _mm256_castsi256_ps(a),
                            _mm256_castsi256_ps(b),
                            _mm256_castsi256_ps(sel),
                        ));
                        _mm256_storeu_si256(dst.add(c * 32).cast(), out);
                    }
                }
                chunks * 8
            }
            PreparedKind::U64x4(lut) => {
                let chunks = indices.len() / 4;
                // SAFETY: `lut` has 32 bytes; `idx_ptr` covers `chunks * 4` `u32`s
                // and `dst` covers `chunks * 32` bytes.
                unsafe {
                    let table = _mm256_loadu_si256(lut.as_ptr().cast());
                    let hi_one = _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1);
                    for c in 0..chunks {
                        let idx4 = _mm_loadu_si128(idx_ptr.add(c * 4).cast());
                        let wide = _mm256_cvtepu32_epi64(idx4);
                        let dup = _mm256_shuffle_epi32::<0xA0>(wide);
                        let perm = _mm256_or_si256(_mm256_slli_epi32::<1>(dup), hi_one);
                        let out = _mm256_permutevar8x32_epi32(table, perm);
                        _mm256_storeu_si256(dst.add(c * 32).cast(), out);
                    }
                }
                chunks * 4
            }
            PreparedKind::U64x8(lut0, lut1) => {
                let chunks = indices.len() / 4;
                // SAFETY: `lut0`/`lut1` have 32 bytes; `idx_ptr` covers `chunks * 4`
                // `u32`s and `dst` covers `chunks * 32` bytes.
                unsafe {
                    let t0 = _mm256_loadu_si256(lut0.as_ptr().cast());
                    let t1 = _mm256_loadu_si256(lut1.as_ptr().cast());
                    let hi_one = _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1);
                    for c in 0..chunks {
                        let idx4 = _mm_loadu_si128(idx_ptr.add(c * 4).cast());
                        let wide = _mm256_cvtepu32_epi64(idx4);
                        let dup = _mm256_shuffle_epi32::<0xA0>(wide);
                        let perm = _mm256_or_si256(_mm256_slli_epi32::<1>(dup), hi_one);
                        let a = _mm256_permutevar8x32_epi32(t0, perm);
                        let b = _mm256_permutevar8x32_epi32(t1, perm);
                        let sel = _mm256_slli_epi32::<29>(dup);
                        let out = _mm256_castps_si256(_mm256_blendv_ps(
                            _mm256_castsi256_ps(a),
                            _mm256_castsi256_ps(b),
                            _mm256_castsi256_ps(sel),
                        ));
                        _mm256_storeu_si256(dst.add(c * 32).cast(), out);
                    }
                }
                chunks * 4
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon {
    use std::arch::aarch64::{
        uint8x16_t, uint8x16x2_t, uint8x16x4_t, vld1q_u8, vld1q_u32, vmovn_high_u16,
        vmovn_high_u32, vmovn_u16, vmovn_u32, vorrq_u8, vqtbl1q_u8, vqtbl2q_u8, vqtbl4q_u8,
        vreinterpretq_u8_u32, vshlq_n_u32, vst1q_u8, vzip1q_u8, vzip2q_u8,
    };

    use super::PreparedKind;

    #[inline(always)]
    unsafe fn pack_16_u32_to_u8(src: *const u32) -> uint8x16_t {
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

    #[inline(never)]
    pub(super) unsafe fn gather_prepared(
        kind: &PreparedKind,
        indices: &[u32],
        dst: *mut u8,
    ) -> usize {
        const BCAST4: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        const OFF4: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let idx_ptr = indices.as_ptr();
        match kind {
            PreparedKind::None => 0,
            PreparedKind::U8x16(lut) => {
                let chunks = indices.len() / 16;
                // SAFETY: `lut` has 16 bytes; `idx_ptr` and `dst` cover `chunks * 16` items.
                unsafe {
                    let t = vld1q_u8(lut.as_ptr());
                    for c in 0..chunks {
                        let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                        vst1q_u8(dst.add(c * 16), vqtbl1q_u8(t, idx));
                    }
                }
                chunks * 16
            }
            PreparedKind::U8x32(lut) => {
                let chunks = indices.len() / 16;
                // SAFETY: `lut` has 32 bytes; `idx_ptr` and `dst` cover `chunks * 16` items.
                unsafe {
                    let t = uint8x16x2_t(vld1q_u8(lut.as_ptr()), vld1q_u8(lut.as_ptr().add(16)));
                    for c in 0..chunks {
                        let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                        vst1q_u8(dst.add(c * 16), vqtbl2q_u8(t, idx));
                    }
                }
                chunks * 16
            }
            PreparedKind::U8x64(lut) => {
                let chunks = indices.len() / 16;
                // SAFETY: `lut` has 64 bytes; `idx_ptr` and `dst` cover `chunks * 16` items.
                unsafe {
                    let t = uint8x16x4_t(
                        vld1q_u8(lut.as_ptr()),
                        vld1q_u8(lut.as_ptr().add(16)),
                        vld1q_u8(lut.as_ptr().add(32)),
                        vld1q_u8(lut.as_ptr().add(48)),
                    );
                    for c in 0..chunks {
                        let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                        vst1q_u8(dst.add(c * 16), vqtbl4q_u8(t, idx));
                    }
                }
                chunks * 16
            }
            PreparedKind::U16x16 { lo, hi } => {
                let chunks = indices.len() / 16;
                // SAFETY: `lo`/`hi` have 16 bytes; `idx_ptr` covers `chunks * 16`
                // `u32`s and `dst` covers `chunks * 32` bytes.
                unsafe {
                    let t_lo = vld1q_u8(lo.as_ptr());
                    let t_hi = vld1q_u8(hi.as_ptr());
                    for c in 0..chunks {
                        let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                        let b_lo = vqtbl1q_u8(t_lo, idx);
                        let b_hi = vqtbl1q_u8(t_hi, idx);
                        vst1q_u8(dst.add(c * 32), vzip1q_u8(b_lo, b_hi));
                        vst1q_u8(dst.add(c * 32 + 16), vzip2q_u8(b_lo, b_hi));
                    }
                }
                chunks * 16
            }
            PreparedKind::U16x32 { lo, hi } => {
                let chunks = indices.len() / 16;
                // SAFETY: `lo`/`hi` have 32 bytes; `idx_ptr` covers `chunks * 16`
                // `u32`s and `dst` covers `chunks * 32` bytes.
                unsafe {
                    let t_lo = uint8x16x2_t(vld1q_u8(lo.as_ptr()), vld1q_u8(lo.as_ptr().add(16)));
                    let t_hi = uint8x16x2_t(vld1q_u8(hi.as_ptr()), vld1q_u8(hi.as_ptr().add(16)));
                    for c in 0..chunks {
                        let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                        let b_lo = vqtbl2q_u8(t_lo, idx);
                        let b_hi = vqtbl2q_u8(t_hi, idx);
                        vst1q_u8(dst.add(c * 32), vzip1q_u8(b_lo, b_hi));
                        vst1q_u8(dst.add(c * 32 + 16), vzip2q_u8(b_lo, b_hi));
                    }
                }
                chunks * 16
            }
            PreparedKind::U16x64 { lo, hi } => {
                let chunks = indices.len() / 16;
                // SAFETY: `lo`/`hi` have 64 bytes; `idx_ptr` covers `chunks * 16`
                // `u32`s and `dst` covers `chunks * 32` bytes.
                unsafe {
                    let t_lo = uint8x16x4_t(
                        vld1q_u8(lo.as_ptr()),
                        vld1q_u8(lo.as_ptr().add(16)),
                        vld1q_u8(lo.as_ptr().add(32)),
                        vld1q_u8(lo.as_ptr().add(48)),
                    );
                    let t_hi = uint8x16x4_t(
                        vld1q_u8(hi.as_ptr()),
                        vld1q_u8(hi.as_ptr().add(16)),
                        vld1q_u8(hi.as_ptr().add(32)),
                        vld1q_u8(hi.as_ptr().add(48)),
                    );
                    for c in 0..chunks {
                        let idx = pack_16_u32_to_u8(idx_ptr.add(c * 16));
                        let b_lo = vqtbl4q_u8(t_lo, idx);
                        let b_hi = vqtbl4q_u8(t_hi, idx);
                        vst1q_u8(dst.add(c * 32), vzip1q_u8(b_lo, b_hi));
                        vst1q_u8(dst.add(c * 32 + 16), vzip2q_u8(b_lo, b_hi));
                    }
                }
                chunks * 16
            }
            PreparedKind::U32x4(lut) => {
                let chunks = indices.len() / 4;
                // SAFETY: `lut`, `BCAST4`, `OFF4` have 16 bytes; `idx_ptr` covers
                // `chunks * 4` `u32`s and `dst` covers `chunks * 16` bytes.
                unsafe {
                    let bcast = vld1q_u8(BCAST4.as_ptr());
                    let off = vld1q_u8(OFF4.as_ptr());
                    let t = vld1q_u8(lut.as_ptr());
                    for c in 0..chunks {
                        let shl =
                            vreinterpretq_u8_u32(vshlq_n_u32::<2>(vld1q_u32(idx_ptr.add(c * 4))));
                        let b_idx = vorrq_u8(vqtbl1q_u8(shl, bcast), off);
                        vst1q_u8(dst.add(c * 16), vqtbl1q_u8(t, b_idx));
                    }
                }
                chunks * 4
            }
            PreparedKind::U32x8(lut) => {
                let chunks = indices.len() / 4;
                // SAFETY: `lut` has 32 bytes; `idx_ptr` covers `chunks * 4` `u32`s
                // and `dst` covers `chunks * 16` bytes.
                unsafe {
                    let bcast = vld1q_u8(BCAST4.as_ptr());
                    let off = vld1q_u8(OFF4.as_ptr());
                    let t = uint8x16x2_t(vld1q_u8(lut.as_ptr()), vld1q_u8(lut.as_ptr().add(16)));
                    for c in 0..chunks {
                        let shl =
                            vreinterpretq_u8_u32(vshlq_n_u32::<2>(vld1q_u32(idx_ptr.add(c * 4))));
                        let b_idx = vorrq_u8(vqtbl1q_u8(shl, bcast), off);
                        vst1q_u8(dst.add(c * 16), vqtbl2q_u8(t, b_idx));
                    }
                }
                chunks * 4
            }
            PreparedKind::U32x16(lut) => {
                let chunks = indices.len() / 4;
                // SAFETY: `lut` has 64 bytes; `idx_ptr` covers `chunks * 4` `u32`s
                // and `dst` covers `chunks * 16` bytes.
                unsafe {
                    let bcast = vld1q_u8(BCAST4.as_ptr());
                    let off = vld1q_u8(OFF4.as_ptr());
                    let t = uint8x16x4_t(
                        vld1q_u8(lut.as_ptr()),
                        vld1q_u8(lut.as_ptr().add(16)),
                        vld1q_u8(lut.as_ptr().add(32)),
                        vld1q_u8(lut.as_ptr().add(48)),
                    );
                    for c in 0..chunks {
                        let shl =
                            vreinterpretq_u8_u32(vshlq_n_u32::<2>(vld1q_u32(idx_ptr.add(c * 4))));
                        let b_idx = vorrq_u8(vqtbl1q_u8(shl, bcast), off);
                        vst1q_u8(dst.add(c * 16), vqtbl4q_u8(t, b_idx));
                    }
                }
                chunks * 4
            }
        }
    }
}
