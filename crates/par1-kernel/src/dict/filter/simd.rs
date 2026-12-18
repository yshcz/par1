//! SIMD kernels and uninitialized stack batching for dictionary-key predicate
//! matching.
//!
//! All entry points expose safe slice interfaces and isolate architecture-gated
//! dispatch and unaligned vector loads/stores from [`super`].

use std::mem::MaybeUninit;

use par1_format::errors::Result;
#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", target_feature = "neon", not(miri))
))]
use par1_ir::bit::BitWordWriter;

#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::bitpack::BitPackedSlice;
use crate::bitpack::unpack_groups_u32;

/// Leaf copy of `DictKeyPred` so this submodule has no back-edge to `super`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[derive(Clone, Copy)]
pub(super) enum FusedPred<'a> {
    None,
    Single(u32),
    Small16(u16),
    Small64(u64),
    Wide(&'a [u64]),
}

/// Evaluates up to 64 dictionary keys (`< 64`) when a SIMD backend applies,
/// returning `(bits, consumed)` for the processed prefix.
#[inline]
pub(super) fn match_keys_bitset64_prefix(keys: &[u32], mask: u64) -> Option<(u64, usize)> {
    #[cfg(target_arch = "x86_64")]
    {
        if keys.len() >= 32 && crate::dispatch::has_avx2_popcnt() {
            let mut out = [0u64; 1];
            // SAFETY: [cpu-feature] AVX2 availability was checked immediately above.
            #[expect(unsafe_code)]
            let done = unsafe { x86::match_keys_bitset64_words_avx2(keys, mask, &mut out) };
            return Some((out[0], done));
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        if keys.len() >= 16 {
            // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
            #[expect(unsafe_code)]
            return Some(unsafe { neon::match_keys_bitset64_prefix(keys, mask) });
        }
    }
    let _ = (keys, mask);
    None
}

/// Evaluates 64-key blocks of `keys` (`< 64`) into `out` when a SIMD backend
/// applies, returning the number of leading keys written into `out`.
///
/// The returned count is either `keys.len()` or sits within the final partial
/// 64-key block (aligned to 32 keys on `x86_64` AVX2 and 16 keys on `aarch64`
/// NEON), with bits below that offset already populated in `out`.
#[inline]
pub(super) fn match_keys_bitset64_words_prefix(
    keys: &[u32],
    mask: u64,
    out: &mut [u64],
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if keys.len() >= 32 && crate::dispatch::has_avx2_popcnt() {
            // SAFETY: [cpu-feature] AVX2 availability was checked once above.
            #[expect(unsafe_code)]
            return Some(unsafe { x86::match_keys_bitset64_words_avx2(keys, mask, out) });
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        let (full, tail) = keys.as_chunks::<64>();
        for (dst, block) in out.iter_mut().zip(full) {
            // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
            #[expect(unsafe_code)]
            let (bits, done) = unsafe { neon::match_keys_bitset64_prefix(block, mask) };
            debug_assert_eq!(done, 64);
            *dst = bits;
        }
        let base = full.len() * 64;
        if tail.len() >= 16 {
            // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
            #[expect(unsafe_code)]
            let (bits, done) = unsafe { neon::match_keys_bitset64_prefix(tail, mask) };
            out[full.len()] = bits;
            return Some(base + done);
        }
        Some(base)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (keys, mask, out);
        None
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn match_keys_bitset64_words_avx2_test(
    keys: &[u32],
    mask: u64,
    out: &mut [u64],
) -> usize {
    assert!(crate::dispatch::has_avx2_popcnt());
    // SAFETY: [cpu-feature] AVX2 availability was asserted immediately above.
    #[expect(unsafe_code)]
    unsafe {
        x86::match_keys_bitset64_words_avx2(keys, mask, out)
    }
}

/// Evaluates as many whole 32-value groups as safely fit the AVX2 tail slack
/// window using register-fused unpack + bounds-check + predicate matching.
///
/// Returns `Ok((groups_done, max_key))`, or `Err(oob_key)` when `pred` is
/// [`FusedPred::Wide`] and encounters a key `>= dict_len`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal dispatch forwarding fused bitpack predicate parameters"
)]
pub(super) fn try_match_groups32_fused(
    width: usize,
    slice: BitPackedSlice<'_>,
    first_byte: usize,
    groups: usize,
    dict_len: usize,
    need_bounds: bool,
    pred: FusedPred<'_>,
    writer: &mut BitWordWriter<&mut [u64]>,
) -> std::result::Result<(usize, u32), u32> {
    if width <= crate::bitpack::avx2::MAX_WIDTH && groups > 0 {
        let avx_groups =
            crate::bitpack::avx2::safe_groups32_dyn(width, slice.stream(), first_byte, groups);
        if avx_groups > 0 {
            let src = &slice.stream()[first_byte..];
            // SAFETY: [cpu-feature] `safe_groups32_dyn` verified AVX2 support.
            #[expect(unsafe_code)]
            let amax = unsafe {
                x86::match_groups32_fused_avx2(
                    width,
                    src,
                    avx_groups,
                    dict_len,
                    need_bounds,
                    pred,
                    writer,
                )?
            };
            return Ok((avx_groups, amax));
        }
    }
    Ok((0, 0))
}

/// Unpacks `groups` 32-value groups of `bit_width` bits from `src` in
/// L1-resident batches of up to 8 groups and invokes `f` on each initialized
/// slice of unpacked keys.
#[inline]
pub(super) fn for_each_unpacked_batch32(
    bit_width: u8,
    src: &[u8],
    groups: usize,
    mut f: impl FnMut(&[u32]) -> Result<()>,
) -> Result<()> {
    const BATCH_GROUPS: usize = 8;
    let stride = 4 * usize::from(bit_width);
    let mut buf = [[const { MaybeUninit::<u32>::uninit() }; 32]; BATCH_GROUPS];
    let mut src_at = 0usize;
    let mut rem = groups;
    while rem > 0 {
        let batch = rem.min(BATCH_GROUPS);
        let bytes = batch * stride;
        unpack_groups_u32(bit_width, &src[src_at..src_at + bytes], &mut buf[..batch]);
        // SAFETY: [local] `unpack_groups_u32` initialized all `batch * 32` slots.
        #[expect(unsafe_code)]
        let keys = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u32>(), batch * 32) };
        f(keys)?;
        src_at += bytes;
        rem -= batch;
    }
    Ok(())
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
pub(super) fn match_blocks32_single_neon(
    blocks: &[[u32; 32]],
    needle: u32,
    writer: &mut BitWordWriter<&mut [u64]>,
) {
    // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
    #[expect(unsafe_code)]
    unsafe {
        neon::match_blocks32_single(blocks, needle, writer)
    };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
pub(super) fn match_blocks32_small16_neon(
    blocks: &[[u32; 32]],
    mask16: u16,
    writer: &mut BitWordWriter<&mut [u64]>,
) {
    // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
    #[expect(unsafe_code)]
    unsafe {
        neon::match_blocks32_small16(blocks, mask16, writer)
    };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
pub(super) fn match_blocks32_small64_neon(
    blocks: &[[u32; 32]],
    mask64: u64,
    writer: &mut BitWordWriter<&mut [u64]>,
) {
    // SAFETY: [cpu-feature] NEON is statically enabled under `target_feature = "neon"`.
    #[expect(unsafe_code)]
    unsafe {
        neon::match_blocks32_small64(blocks, mask64, writer)
    };
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_movemask_epi8, _mm256_packus_epi16,
        _mm256_packus_epi32, _mm256_permutevar8x32_epi32, _mm256_set1_epi8, _mm256_set1_epi64x,
        _mm256_setr_epi8, _mm256_setr_epi32, _mm256_shuffle_epi8, _mm256_srli_epi16,
    };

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

    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_u8x16(src: &[u8; 16]) -> std::arch::x86_64::__m128i {
        let (w, _) = src.as_chunks::<4>();
        std::arch::x86_64::_mm_setr_epi32(
            i32::from_le_bytes(w[0]),
            i32::from_le_bytes(w[1]),
            i32::from_le_bytes(w[2]),
            i32::from_le_bytes(w[3]),
        )
    }

    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_u8x32(src: &[u8; 32]) -> __m256i {
        let (q, _) = src.as_chunks::<8>();
        std::arch::x86_64::_mm256_setr_epi64x(
            i64::from_le_bytes(q[0]),
            i64::from_le_bytes(q[1]),
            i64::from_le_bytes(q[2]),
            i64::from_le_bytes(q[3]),
        )
    }

    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_u32x8(dst: &mut [u32; 8], v: __m256i) {
        // SAFETY: [local] `dst` is an 8-element `u32` array (32 writable bytes).
        #[expect(unsafe_code)]
        unsafe {
            std::arch::x86_64::_mm256_storeu_si256(dst.as_mut_ptr().cast(), v)
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn match_keys_bitset64_words_avx2(
        keys: &[u32],
        mask: u64,
        out: &mut [u64],
    ) -> usize {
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
            let (halves, _) = block.as_chunks::<32>();
            let lo = match32_avx2(&halves[0], mask_lut, bit_lut, low3, fix_order) as u64;
            let hi = match32_avx2(&halves[1], mask_lut, bit_lut, low3, fix_order) as u64;
            *dst = lo | (hi << 32);
        }
        let base = full.len() * 64;
        if let Some((lo_keys, _)) = tail.split_first_chunk::<32>() {
            out[full.len()] = match32_avx2(lo_keys, mask_lut, bit_lut, low3, fix_order) as u64;
            base + 32
        } else {
            base
        }
    }

    /// Evaluates 32 `u32` keys (`< 64`) against the preloaded 64-bit mask LUT,
    /// returning a 32-bit match mask.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn match32_avx2(
        keys: &[u32; 32],
        mask_lut: __m256i,
        bit_lut: __m256i,
        low3: __m256i,
        fix_order: __m256i,
    ) -> u32 {
        let (chunks, _) = keys.as_chunks::<8>();
        let k0 = load_u32x8(&chunks[0]);
        let k1 = load_u32x8(&chunks[1]);
        let k2 = load_u32x8(&chunks[2]);
        let k3 = load_u32x8(&chunks[3]);
        // Narrow 32 x u32 -> 32 x u8 in-lane, yielding 8 x 32-bit words ordered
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

    /// Unpacks `groups32` groups of 32 `width`-bit values from `src` in AVX2
    /// registers, validates the single entry slack bound once, and feeds each
    /// 4-vector group into `f`. Returns the lane-wise maximum when
    /// `need_bounds` is true (else `0`).
    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn for_each32_avx2<E>(
        width: usize,
        src: &[u8],
        groups32: usize,
        need_bounds: bool,
        mut f: impl FnMut(__m256i, __m256i, __m256i, __m256i) -> std::result::Result<(), E>,
    ) -> std::result::Result<u32, E> {
        use std::arch::x86_64::{
            _mm256_max_epu32, _mm256_set_m128i, _mm256_set1_epi32, _mm256_setzero_si256,
            _mm256_srlv_epi32,
        };
        if groups32 == 0 {
            return Ok(0);
        }
        assert!((1..=crate::bitpack::avx2::MAX_WIDTH).contains(&width));
        let half_off = (4 * width) / 8;
        let stride = 4 * width;
        let needed = (groups32 * 4 - 1)
            .checked_mul(width)
            .and_then(|n| n.checked_add(half_off + 16))
            .expect("bit-packed slice length overflow");
        assert!(src.len() >= needed);
        let ptr = src.as_ptr();

        let (shuf_arr, shift_arr) = crate::bitpack::avx2::consts_dyn(width);
        let shuffle = load_u8x32(shuf_arr);
        let shifts = load_u32x8(shift_arr);
        let wmask = _mm256_set1_epi32(par1_ir::bit::low_bits(width as u32) as i32);
        let zero = _mm256_setzero_si256();
        let mut max_v = zero;

        for g in 0..groups32 {
            let base = g * stride;
            let mut ks = [zero; 4];
            for (lane, slot) in ks.iter_mut().enumerate() {
                let off = base + lane * width;
                // SAFETY: [local] `g < groups32` and `lane < 4`, so
                // `off + half_off + 16 <= needed <= src.len()`.
                #[expect(unsafe_code)]
                let (lo_bytes, hi_bytes) = unsafe {
                    let p = ptr.add(off);
                    (&*p.cast::<[u8; 16]>(), &*p.add(half_off).cast::<[u8; 16]>())
                };
                let v = _mm256_shuffle_epi8(
                    _mm256_set_m128i(load_u8x16(hi_bytes), load_u8x16(lo_bytes)),
                    shuffle,
                );
                *slot = _mm256_and_si256(_mm256_srlv_epi32(v, shifts), wmask);
            }
            let [k0, k1, k2, k3] = ks;
            if need_bounds {
                let m01 = _mm256_max_epu32(k0, k1);
                let m23 = _mm256_max_epu32(k2, k3);
                max_v = _mm256_max_epu32(max_v, _mm256_max_epu32(m01, m23));
            }
            f(k0, k1, k2, k3)?;
        }

        if !need_bounds {
            return Ok(0);
        }
        let mut lanes = [0u32; 8];
        store_u32x8(&mut lanes, max_v);
        Ok(lanes.into_iter().fold(0u32, u32::max))
    }

    /// Register-fused AVX2 unpack + bounds-check + predicate evaluation over
    /// `groups32` groups of 32 `width`-bit values starting at `src`.
    #[cfg(not(miri))]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) fn match_groups32_fused_avx2(
        width: usize,
        src: &[u8],
        groups32: usize,
        dict_len: usize,
        need_bounds: bool,
        pred: super::FusedPred<'_>,
        writer: &mut par1_ir::bit::BitWordWriter<&mut [u64]>,
    ) -> std::result::Result<u32, u32> {
        use std::arch::x86_64::{
            _mm256_broadcastsi128_si256, _mm256_castsi256_ps, _mm256_cmpeq_epi32,
            _mm256_movemask_ps, _mm256_set1_epi32,
        };

        match pred {
            super::FusedPred::None => {
                for_each32_avx2(width, src, groups32, need_bounds, |_, _, _, _| {
                    writer.push_bits(0, 32);
                    Ok(())
                })
            }
            super::FusedPred::Single(needle) => {
                let c = _mm256_set1_epi32(needle as i32);
                for_each32_avx2(width, src, groups32, need_bounds, |k0, k1, k2, k3| {
                    let m0 =
                        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(k0, c))) as u32;
                    let m1 =
                        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(k1, c))) as u32;
                    let m2 =
                        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(k2, c))) as u32;
                    let m3 =
                        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(k3, c))) as u32;
                    let bits32 = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
                    writer.push_bits(u64::from(bits32), 32);
                    Ok(())
                })
            }
            super::FusedPred::Small16(mask16) => {
                let mut lut_arr = [0u8; 16];
                for (i, slot) in lut_arr.iter_mut().enumerate() {
                    *slot = if (mask16 >> i) & 1 != 0 { 0xFF } else { 0 };
                }
                let lut16 = _mm256_broadcastsi128_si256(load_u8x16(&lut_arr));
                let fix_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                for_each32_avx2(width, src, groups32, need_bounds, |k0, k1, k2, k3| {
                    let p01 = _mm256_packus_epi32(k0, k1);
                    let p23 = _mm256_packus_epi32(k2, k3);
                    let bytes = _mm256_packus_epi16(p01, p23);
                    let hit = _mm256_shuffle_epi8(lut16, bytes);
                    let ordered = _mm256_permutevar8x32_epi32(hit, fix_order);
                    let bits32 = _mm256_movemask_epi8(ordered) as u32;
                    writer.push_bits(u64::from(bits32), 32);
                    Ok(())
                })
            }
            super::FusedPred::Small64(mask64) => {
                let mask_lut = _mm256_set1_epi64x(mask64 as i64);
                let bit_lut = _mm256_setr_epi8(
                    1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0, //
                    1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0,
                );
                let low3 = _mm256_set1_epi8(0x07);
                let fix_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                for_each32_avx2(width, src, groups32, need_bounds, |k0, k1, k2, k3| {
                    let p01 = _mm256_packus_epi32(k0, k1);
                    let p23 = _mm256_packus_epi32(k2, k3);
                    let bytes = _mm256_packus_epi16(p01, p23);
                    let byte_idx = _mm256_and_si256(_mm256_srli_epi16(bytes, 3), low3);
                    let bit_idx = _mm256_and_si256(bytes, low3);
                    let mask_byte = _mm256_shuffle_epi8(mask_lut, byte_idx);
                    let bit_mask = _mm256_shuffle_epi8(bit_lut, bit_idx);
                    let eq = _mm256_cmpeq_epi8(_mm256_and_si256(mask_byte, bit_mask), bit_mask);
                    let ordered = _mm256_permutevar8x32_epi32(eq, fix_order);
                    let bits32 = _mm256_movemask_epi8(ordered) as u32;
                    writer.push_bits(u64::from(bits32), 32);
                    Ok(())
                })
            }
            super::FusedPred::Wide(words) => {
                let mut buf = [0u32; 32];
                for_each32_avx2(width, src, groups32, need_bounds, |k0, k1, k2, k3| {
                    let (chunks, _) = buf.as_chunks_mut::<8>();
                    store_u32x8(&mut chunks[0], k0);
                    store_u32x8(&mut chunks[1], k1);
                    store_u32x8(&mut chunks[2], k2);
                    store_u32x8(&mut chunks[3], k3);
                    let mut bits32 = 0u32;
                    for (i, &k) in buf.iter().enumerate() {
                        if k as usize >= dict_len {
                            return Err(k);
                        }
                        let ki = k as usize;
                        bits32 |= (((words[ki / 64] >> (ki % 64)) & 1) as u32) << i;
                    }
                    writer.push_bits(u64::from(bits32), 32);
                    Ok(())
                })
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon {
    use std::arch::aarch64::{
        uint8x16_t, uint8x16x4_t, uint32x4_t, vaddv_u8, vandq_u8, vceqq_u32, vcombine_u64,
        vcreate_u64, vdupq_n_u32, vget_high_u8, vget_low_u8, vgetq_lane_u32, vpaddq_u8, vqtbl1q_u8,
        vqtbl4q_u8, vreinterpretq_u8_u16, vreinterpretq_u8_u64, vreinterpretq_u16_u32,
        vreinterpretq_u32_u8, vreinterpretq_u32_u64, vuzp1q_u8, vuzp1q_u16,
    };

    use par1_ir::bit::BitWordWriter;

    const POS_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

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
    fn load_lut64(mask: u64) -> uint8x16x4_t {
        let mut lut = [0u8; 64];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = if (mask >> i) & 1 != 0 { 0xFF } else { 0 };
        }
        let (parts, _) = lut.as_chunks::<16>();
        uint8x16x4_t(
            load_u8x16(&parts[0]),
            load_u8x16(&parts[1]),
            load_u8x16(&parts[2]),
            load_u8x16(&parts[3]),
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn pack_2x16_u8_to_u32(m0: uint8x16_t, m1: uint8x16_t, weights: uint8x16_t) -> u32 {
        let p0 = vandq_u8(m0, weights);
        let p1 = vandq_u8(m1, weights);
        let s01 = vpaddq_u8(p0, p1);
        let s2 = vpaddq_u8(s01, s01);
        let s3 = vpaddq_u8(s2, s2);
        vgetq_lane_u32::<0>(vreinterpretq_u32_u8(s3))
    }

    /// Evaluates the full 16-key prefix of `keys` (`keys.len() <= 64`, every
    /// key `< 64`) using NEON `vqtbl4q_u8`, returning `(bits, consumed)`.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn match_keys_bitset64_prefix(keys: &[u32], mask: u64) -> (u64, usize) {
        debug_assert!(keys.len() <= 64);
        debug_assert!(keys.iter().all(|&k| k < 64));
        let tbl = load_lut64(mask);
        let pos_weights = load_u8x16(&POS_WEIGHTS);
        let (chunks, _) = keys.as_chunks::<16>();
        let mut out = 0u64;
        for (c, chunk) in chunks.iter().enumerate() {
            let b = crate::dict::gather::pack_16_u32_to_u8(chunk);
            let hit = vqtbl4q_u8(tbl, b);
            let weighted = vandq_u8(hit, pos_weights);
            let lo = u64::from(vaddv_u8(vget_low_u8(weighted)));
            let hi = u64::from(vaddv_u8(vget_high_u8(weighted)));
            out |= (lo | (hi << 8)) << (16 * c);
        }
        (out, chunks.len() * 16)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn match_blocks32_single(
        blocks: &[[u32; 32]],
        needle: u32,
        writer: &mut BitWordWriter<&mut [u64]>,
    ) {
        let c = vdupq_n_u32(needle);
        let w = load_u8x16(&POS_WEIGHTS);
        for block in blocks {
            let (q, _) = block.as_chunks::<4>();
            let a0 = vceqq_u32(load_u32x4(&q[0]), c);
            let a1 = vceqq_u32(load_u32x4(&q[1]), c);
            let a2 = vceqq_u32(load_u32x4(&q[2]), c);
            let a3 = vceqq_u32(load_u32x4(&q[3]), c);
            let n01 = vuzp1q_u16(vreinterpretq_u16_u32(a0), vreinterpretq_u16_u32(a1));
            let n23 = vuzp1q_u16(vreinterpretq_u16_u32(a2), vreinterpretq_u16_u32(a3));
            let lo = vuzp1q_u8(vreinterpretq_u8_u16(n01), vreinterpretq_u8_u16(n23));

            let b0 = vceqq_u32(load_u32x4(&q[4]), c);
            let b1 = vceqq_u32(load_u32x4(&q[5]), c);
            let b2 = vceqq_u32(load_u32x4(&q[6]), c);
            let b3 = vceqq_u32(load_u32x4(&q[7]), c);
            let n45 = vuzp1q_u16(vreinterpretq_u16_u32(b0), vreinterpretq_u16_u32(b1));
            let n67 = vuzp1q_u16(vreinterpretq_u16_u32(b2), vreinterpretq_u16_u32(b3));
            let hi = vuzp1q_u8(vreinterpretq_u8_u16(n45), vreinterpretq_u8_u16(n67));

            writer.push_bits(u64::from(pack_2x16_u8_to_u32(lo, hi, w)), 32);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn match_blocks32_small16(
        blocks: &[[u32; 32]],
        mask16: u16,
        writer: &mut BitWordWriter<&mut [u64]>,
    ) {
        let mut lut = [0u8; 16];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = if (mask16 >> i) & 1 != 0 { 0xFF } else { 0 };
        }
        let tbl = load_u8x16(&lut);
        let w = load_u8x16(&POS_WEIGHTS);
        for block in blocks {
            let (halves, _) = block.as_chunks::<16>();
            let lo_b = crate::dict::gather::pack_16_u32_to_u8(&halves[0]);
            let hi_b = crate::dict::gather::pack_16_u32_to_u8(&halves[1]);
            let bits32 = pack_2x16_u8_to_u32(vqtbl1q_u8(tbl, lo_b), vqtbl1q_u8(tbl, hi_b), w);
            writer.push_bits(u64::from(bits32), 32);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn match_blocks32_small64(
        blocks: &[[u32; 32]],
        mask64: u64,
        writer: &mut BitWordWriter<&mut [u64]>,
    ) {
        let tbl = load_lut64(mask64);
        let w = load_u8x16(&POS_WEIGHTS);
        for block in blocks {
            let (halves, _) = block.as_chunks::<16>();
            let lo_b = crate::dict::gather::pack_16_u32_to_u8(&halves[0]);
            let hi_b = crate::dict::gather::pack_16_u32_to_u8(&halves[1]);
            let bits32 = pack_2x16_u8_to_u32(vqtbl4q_u8(tbl, lo_b), vqtbl4q_u8(tbl, hi_b), w);
            writer.push_bits(u64::from(bits32), 32);
        }
    }
}
