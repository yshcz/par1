//! Word-level bit extraction (`pext`), bit deposit (`pdep`), bitmap
//! scatter/compact, and flag-packing kernels.
//!
//! [`dispatch_bitops`] checks once per call for fast (non-microcoded) hardware
//! BMI2 on `x86_64` and passes a zero-sized [`BitOps`] witness
//! (`Bmi2BitOps` on supported `x86_64` CPUs, [`PortableBitOps`] everywhere
//! else) into a [`BitOpsRunner`]. Higher-level helpers build on that dispatch:
//! [`scatter_bits_by_mask`] scatters dense bits into a [`BitBuilder`],
//! [`compact_bits_by_mask`] packs selected bits into a [`BitWordWriter`], and
//! [`pack_flags64`] converts 64 byte flags into a 64-bit bitmask.
//! [`pext_u64_portable`] and [`pdep_u64_portable`] expose the portable word
//! kernels directly.

use par1_ir::bit::{BitChunks, BitWordSink, BitWordWriter, low_bits, read_bits64_at};
use par1_ir::bitmap::{BitAppendOp, BitBuilder};

mod sealed {
    pub trait Sealed {}
}

/// Word-level parallel bit extract (`pext`) and deposit (`pdep`) operations
/// selected once per kernel invocation via [`dispatch_bitops`].
///
/// Implementations are zero-sized capability proofs passed by value; on
/// `x86_64`, `Bmi2BitOps` can only be constructed after runtime verification
/// of fast hardware BMI2 support, so callers inside [`BitOpsRunner::run`]
/// invoke `pext_u64` and `pdep_u64` without per-word feature checks.
pub trait BitOps: sealed::Sealed + Copy {
    /// Compresses the bits of `src` at set positions of `mask` into the low
    /// `mask.count_ones()` bits of the result, clearing higher bits.
    fn pext_u64(self, src: u64, mask: u64) -> u64;

    /// Deposits the low `mask.count_ones()` bits of `src` into the set
    /// positions of `mask`, clearing all other bits.
    fn pdep_u64(self, src: u64, mask: u64) -> u64;
}

/// Portable implementation of [`BitOps`] available on every target.
#[derive(Debug, Clone, Copy, Default)]
pub struct PortableBitOps;

impl sealed::Sealed for PortableBitOps {}

impl BitOps for PortableBitOps {
    #[inline(always)]
    fn pext_u64(self, src: u64, mask: u64) -> u64 {
        pext_u64_portable(src, mask)
    }

    #[inline(always)]
    fn pdep_u64(self, src: u64, mask: u64) -> u64 {
        pdep_u64_portable(src, mask)
    }
}

/// Hardware BMI2 implementation of [`BitOps`] on `x86_64`.
///
/// Values of this zero-sized token carry a proof that the current CPU supports
/// fast (non-microcoded) hardware BMI2.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy)]
pub struct Bmi2BitOps(());

#[cfg(target_arch = "x86_64")]
impl Bmi2BitOps {
    /// Returns a capability token when the CPU reports fast (non-microcoded)
    /// hardware BMI2 support.
    #[inline]
    #[must_use]
    pub fn new() -> Option<Self> {
        crate::cpu::has_fast_bmi2().then_some(Self(()))
    }
}

#[cfg(target_arch = "x86_64")]
impl sealed::Sealed for Bmi2BitOps {}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
pub(crate) fn pext_u64_bmi2(src: u64, mask: u64) -> u64 {
    std::arch::x86_64::_pext_u64(src, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
pub(crate) fn pdep_u64_bmi2(src: u64, mask: u64) -> u64 {
    std::arch::x86_64::_pdep_u64(src, mask)
}

#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "BMI2 witness dispatches to target_feature intrinsics"
)]
impl BitOps for Bmi2BitOps {
    #[inline(always)]
    fn pext_u64(self, src: u64, mask: u64) -> u64 {
        // SAFETY: [cpu-feature] `Bmi2BitOps` is only constructed after checking BMI2 support.
        unsafe { pext_u64_bmi2(src, mask) }
    }

    #[inline(always)]
    fn pdep_u64(self, src: u64, mask: u64) -> u64 {
        // SAFETY: [cpu-feature] `Bmi2BitOps` is only constructed after checking BMI2 support.
        unsafe { pdep_u64_bmi2(src, mask) }
    }
}

/// Computation parameterized over a [`BitOps`] implementation for
/// once-per-call runtime dispatch via [`dispatch_bitops`].
///
/// Annotate [`Self::run`] with `#[inline(always)]` so its body compiles inside
/// the `x86_64` `bmi2` trampoline and hardware `pext` / `pdep` inline without
/// per-word call overhead.
pub trait BitOpsRunner {
    /// Value produced by [`Self::run`].
    type Output;

    /// Executes this kernel using the dispatched `ops` capability token.
    fn run<B: BitOps>(self, ops: B) -> Self::Output;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi2")]
fn run_avx2_popcnt_bmi2<R: BitOpsRunner>(runner: R, ops: Bmi2BitOps) -> R::Output {
    runner.run(ops)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
fn run_bmi2<R: BitOpsRunner>(runner: R, ops: Bmi2BitOps) -> R::Output {
    runner.run(ops)
}

/// Dispatches `runner` to `Bmi2BitOps` on `x86_64` CPUs reporting fast
/// (non-microcoded) BMI2 support (validating `is_x86_feature_detected!("bmi2")`
/// while excluding microcoded `pext`/`pdep` implementations), also enabling
/// `avx2` and `popcnt` in the trampoline when available, and to
/// [`PortableBitOps`] everywhere else.
#[inline]
pub fn dispatch_bitops<R: BitOpsRunner>(runner: R) -> R::Output {
    #[cfg(target_arch = "x86_64")]
    #[expect(unsafe_code, reason = "runtime BMI2/AVX2 target_feature dispatch")]
    if let Some(ops) = Bmi2BitOps::new() {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            // SAFETY: [cpu-feature] `avx2`, `popcnt`, and fast `bmi2` were verified above.
            return unsafe { run_avx2_popcnt_bmi2(runner, ops) };
        }
        // SAFETY: [cpu-feature] `Bmi2BitOps::new` verified `has_fast_bmi2()`.
        return unsafe { run_bmi2(runner, ops) };
    }
    runner.run(PortableBitOps)
}

/// Entry `(m << 4) | s` deposits the low bits of nibble `s` at the set bits of
/// nibble `m`, in LSB-first order.
static EXPAND4: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let (m, s) = (i >> 4, i & 0xF);
        let (mut j, mut next, mut out) = (0, 0, 0);
        while j < 4 {
            if (m >> j) & 1 != 0 {
                out |= ((s >> next) & 1) << j;
                next += 1;
            }
            j += 1;
        }
        table[i] = out as u8;
        i += 1;
    }
    table
};

/// Deposits the low `mask.count_ones()` bits of `src` into the set positions of
/// `mask`, in LSB-first order, a nibble at a time.
#[inline(always)]
#[must_use]
pub fn pdep_u64_portable(src: u64, mask: u64) -> u64 {
    let (mut bits, mut taken) = (0u64, 0u32);
    for n in 0..16 {
        let m = (mask >> (4 * n)) & 0xF;
        // `taken` is at most the 60 set bits before the final nibble.
        let s = (src >> taken) & 0xF;
        bits |= u64::from(EXPAND4[((m << 4) | s) as usize]) << (4 * n);
        taken += m.count_ones();
    }
    bits
}

/// Compresses the bits of `src` at positions where `mask` is `1` into the low
/// `mask.count_ones()` bits of the result using a portable three-way
/// smallest-loop algorithm: deletes `0`-bits of `mask` when near-full,
/// otherwise iterates whichever of `src & mask` or `mask & !src` has fewer set
/// bits.
#[inline(always)]
#[must_use]
pub fn pext_u64_portable(src: u64, mask: u64) -> u64 {
    let sv = src & mask;
    if sv == 0 {
        return 0;
    }
    let ones = mask.count_ones();
    let all = low_bits(ones);
    if sv == mask {
        return all;
    }
    let zeros_in_mask = 64 - ones;
    let sv_ones = sv.count_ones();
    let sv_zeros = ones - sv_ones;
    if zeros_in_mask <= sv_ones && zeros_in_mask <= sv_zeros {
        pext_u64_delete_zeros(src, mask)
    } else if sv_ones <= sv_zeros {
        pext_u64_loop(sv, mask)
    } else {
        all & !pext_u64_loop(mask & !src, mask)
    }
}

#[inline(always)]
fn pext_u64_delete_zeros(mut out: u64, mask: u64) -> u64 {
    let mut zeros = !mask;
    let mut removed = 0u32;
    while zeros != 0 {
        let k = zeros.trailing_zeros() - removed;
        zeros &= zeros - 1;
        let lo = (1u64 << k) - 1;
        out = (out & lo) | ((out >> 1) & !lo);
        removed += 1;
    }
    out
}

#[inline(always)]
fn pext_u64_loop(mut active: u64, mask: u64) -> u64 {
    let mut out = 0u64;
    while active != 0 {
        let tz = active.trailing_zeros();
        let dense_idx = (mask & ((1u64 << tz) - 1)).count_ones();
        out |= 1u64 << dense_idx;
        active &= active - 1;
    }
    out
}

struct ScatterBits<'a> {
    dense: &'a [u8],
    dense_offset: usize,
    mask: BitChunks<'a>,
    unset_fill: bool,
    out: &'a mut BitBuilder,
}

struct ScatterBitsOp<'a, B> {
    dense: &'a [u8],
    dense_offset: usize,
    mask: BitChunks<'a>,
    unset_fill: bool,
    ops: B,
}

impl<B: BitOps> BitAppendOp for ScatterBitsOp<'_, B> {
    type Output = ();
    type Error = par1_ir::IrError;

    #[inline(always)]
    fn run(self, mut dst: &mut [u8], lead: usize) -> par1_ir::Result<()> {
        let mut dense_pos = self.dense_offset;
        let mut carry = 0u64;
        for (word, width) in self.mask.iter_sized() {
            let ones = word.count_ones() as usize;
            let width_mask = low_bits(width as u32);
            let mut deposited = if ones == width {
                read_bits64_at(self.dense, dense_pos, width)
            } else if ones == 0 {
                if self.unset_fill { width_mask } else { 0 }
            } else {
                let src = read_bits64_at(self.dense, dense_pos, ones);
                self.ops.pdep_u64(src, word)
            };
            if self.unset_fill && ones != width && ones != 0 {
                deposited |= (!word) & width_mask;
            }
            let packed = (deposited << lead) | carry;
            let bytes = packed.to_le_bytes();
            let take = dst.len();
            if take >= 8 {
                let (head, rest) = dst.split_at_mut(8);
                head.copy_from_slice(&bytes);
                dst = rest;
            } else {
                dst.copy_from_slice(&bytes[..take]);
                dst = &mut [];
            }
            carry = if lead == 0 {
                0
            } else {
                deposited >> (64 - lead)
            };
            dense_pos += ones;
        }
        if let Some(last) = dst.first_mut() {
            *last = carry as u8;
        }
        Ok(())
    }
}

impl BitOpsRunner for ScatterBits<'_> {
    type Output = par1_ir::Result<()>;

    #[inline(always)]
    fn run<B: BitOps>(self, ops: B) -> Self::Output {
        let total_len = self.mask.chunk_len() * 64 + self.mask.remainder_len();
        self.out.try_append_with_op(
            total_len,
            ScatterBitsOp {
                dense: self.dense,
                dense_offset: self.dense_offset,
                mask: self.mask,
                unset_fill: self.unset_fill,
                ops,
            },
        )
    }
}

/// Appends one bit per logical position in `mask` to `out`: the next bit from
/// `dense` (starting at bit `dense_offset`, zero-padded past the slice end) at
/// set positions of `mask`, and `unset_fill` at cleared positions.
///
/// Selects BMI2 once per call via [`dispatch_bitops`].
///
/// # Errors
///
/// Returns an error if growing `out` overflows or fails to allocate.
pub fn scatter_bits_by_mask(
    dense: &[u8],
    dense_offset: usize,
    mask: BitChunks<'_>,
    unset_fill: bool,
    out: &mut BitBuilder,
) -> par1_ir::Result<()> {
    dispatch_bitops(ScatterBits {
        dense,
        dense_offset,
        mask,
        unset_fill,
        out,
    })
}

struct CompactBits<'a, S: BitWordSink> {
    values: BitChunks<'a>,
    mask: BitChunks<'a>,
    writer: &'a mut BitWordWriter<S>,
}

impl<S: BitWordSink> BitOpsRunner for CompactBits<'_, S> {
    type Output = (usize, usize);

    #[inline(always)]
    fn run<B: BitOps>(self, ops: B) -> Self::Output {
        let mut written = 0usize;
        let mut ones = 0usize;
        for ((v, _), (m, width)) in self.values.iter_sized().zip(self.mask.iter_sized()) {
            match m {
                0 => {}
                u64::MAX => {
                    debug_assert_eq!(width, 64);
                    ones += v.count_ones() as usize;
                    written += 64;
                    self.writer.push_bits(v, 64);
                }
                m => {
                    let count = m.count_ones();
                    let packed = ops.pext_u64(v, m);
                    ones += packed.count_ones() as usize;
                    written += count as usize;
                    self.writer.push_bits(packed, count);
                }
            }
        }
        (written, ones)
    }
}

/// Compacts the bits of `values` at positions where `mask` is set into `writer`
/// in LSB-first order, returning `(written, ones)`.
///
/// Selects BMI2 once per call via [`dispatch_bitops`]. The caller remains
/// responsible for calling [`BitWordWriter::finish`] once all segments have
/// been written.
///
/// # Panics
///
/// Panics if `values` and `mask` have different logical bit lengths.
pub fn compact_bits_by_mask<S: BitWordSink>(
    values: BitChunks<'_>,
    mask: BitChunks<'_>,
    writer: &mut BitWordWriter<S>,
) -> (usize, usize) {
    let values_len = values.chunk_len() * 64 + values.remainder_len();
    let mask_len = mask.chunk_len() * 64 + mask.remainder_len();
    assert_eq!(
        values_len, mask_len,
        "values length {values_len} differs from mask length {mask_len}"
    );
    dispatch_bitops(CompactBits {
        values,
        mask,
        writer,
    })
}

/// Packs 64 `0`/`1` byte flags into a 64-bit little-endian bitmask.
#[inline]
#[must_use]
pub fn pack_flags64(flags: &[u8; 64]) -> u64 {
    debug_assert!(flags.iter().all(|&b| b <= 1));
    #[cfg(target_arch = "x86_64")]
    #[expect(
        unsafe_code,
        reason = "baseline SSE2 intrinsics inside non-target_feature fn"
    )]
    {
        use std::arch::x86_64::{_mm_cmpgt_epi8, _mm_setzero_si128};
        // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
        let zero = unsafe { _mm_setzero_si128() };
        // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
        crate::simd::x86::sse2_movemask_u8_64(flags, |v| unsafe { _mm_cmpgt_epi8(v, zero) })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        pack_flags64_portable(flags)
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
#[inline]
fn pack_flags64_portable(flags: &[u8; 64]) -> u64 {
    const MAGIC: u64 = 0x0102_0408_1020_4080;
    let mut word = 0u64;
    let (chunks, _) = flags.as_chunks::<8>();
    for (i, chunk) in chunks.iter().enumerate() {
        let bits = u64::from_le_bytes(*chunk).wrapping_mul(MAGIC) >> 56;
        word |= bits << (i * 8);
    }
    word
}

#[cfg(test)]
mod tests {
    use par1_ir::bit::{get_bit, set_bit};
    use rand::prelude::*;

    use super::*;
    use crate::test_sizes::{StdRng, or_miri};

    fn scalar_pext(src: u64, mask: u64) -> u64 {
        let mut out = 0u64;
        let mut dst = 0u32;
        for bit in 0..64u32 {
            if (mask >> bit) & 1 != 0 {
                if (src >> bit) & 1 != 0 {
                    out |= 1u64 << dst;
                }
                dst += 1;
            }
        }
        out
    }

    fn scalar_pdep(src: u64, mask: u64) -> u64 {
        let mut out = 0u64;
        let mut pos = 0u32;
        for bit in 0..64u32 {
            if (mask >> bit) & 1 != 0 {
                if (src >> pos) & 1 != 0 {
                    out |= 1u64 << bit;
                }
                pos += 1;
            }
        }
        out
    }

    fn edge_pairs() -> Vec<(u64, u64)> {
        let edges = [
            0u64,
            u64::MAX,
            1,
            1u64 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_0F0F_0F0F_0F0F,
            u64::MAX - 1,
            u64::MAX ^ (1u64 << 63),
        ];
        edges
            .into_iter()
            .flat_map(|m| edges.into_iter().map(move |s| (s, m)))
            .collect()
    }

    fn biased_mask(rng: &mut impl Rng) -> u64 {
        match rng.random_range(0..5) {
            0 => rng.random::<u64>() & rng.random::<u64>() & rng.random::<u64>(),
            1 => rng.random::<u64>() | rng.random::<u64>() | rng.random::<u64>(),
            _ => rng.random(),
        }
    }

    #[test]
    fn pext_and_pdep_match_scalar_reference() {
        let mut rng = StdRng::seed_from_u64(42);
        struct CheckAll(Vec<(u64, u64)>);
        impl BitOpsRunner for CheckAll {
            type Output = ();

            #[inline(always)]
            fn run<B: BitOps>(self, ops: B) {
                for (src, mask) in self.0 {
                    let want_ext = scalar_pext(src, mask);
                    let want_dep = scalar_pdep(src, mask);
                    assert_eq!(PortableBitOps.pext_u64(src, mask), want_ext);
                    assert_eq!(ops.pext_u64(src, mask), want_ext);
                    assert_eq!(PortableBitOps.pdep_u64(src, mask), want_dep);
                    assert_eq!(ops.pdep_u64(src, mask), want_dep);
                }
            }
        }
        let cases: Vec<(u64, u64)> = edge_pairs()
            .into_iter()
            .chain((0..or_miri(2000, 64)).map(|_| (rng.random(), biased_mask(&mut rng))))
            .collect();
        dispatch_bitops(CheckAll(cases));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bmi2_bitops_matches_portable() {
        if !std::is_x86_feature_detected!("bmi2") {
            return;
        }
        struct Compare(Vec<(u64, u64)>);
        impl BitOpsRunner for Compare {
            type Output = ();

            #[inline(always)]
            fn run<B: BitOps>(self, ops: B) {
                for (src, mask) in self.0 {
                    assert_eq!(ops.pext_u64(src, mask), PortableBitOps.pext_u64(src, mask));
                    assert_eq!(ops.pdep_u64(src, mask), PortableBitOps.pdep_u64(src, mask));
                }
            }
        }
        let mut rng = StdRng::seed_from_u64(0xB170_9501);
        let cases: Vec<(u64, u64)> = edge_pairs()
            .into_iter()
            .chain((0..or_miri(4000, 64)).map(|_| (rng.random(), biased_mask(&mut rng))))
            .collect();
        #[expect(unsafe_code, reason = "test invokes BMI2 trampoline after detection")]
        // SAFETY: [cpu-feature] `is_x86_feature_detected!("bmi2")` returned true above.
        unsafe {
            run_bmi2(Compare(cases), Bmi2BitOps(()))
        };
    }

    #[test]
    fn scatter_and_compact_bits_cover_boundaries() {
        let mut rng = StdRng::seed_from_u64(0x5CA7_7E21);
        let mut dense = [0u8; 32];
        let mut mask_bytes = [0u8; 32];
        for byte in &mut dense {
            *byte = rng.random();
        }
        for byte in &mut mask_bytes {
            *byte = rng.random();
        }
        let prefixes: &[usize] = or_miri(&[0, 1, 7, 63], &[0, 7, 63]);
        let offsets: &[usize] = or_miri(&[0, 3, 7, 65], &[0, 7, 65]);
        let lens: &[usize] = or_miri(&[0, 1, 63, 64, 65, 128], &[0, 1, 64, 65]);
        for &prefix in prefixes {
            for &offset in offsets {
                for &len in lens {
                    for unset_fill in [false, true] {
                        let mask = BitChunks::new(&mask_bytes, offset, len);
                        let mut out = BitBuilder::new(prefix + len);
                        out.append_n(prefix, true);
                        scatter_bits_by_mask(&dense, offset, mask, unset_fill, &mut out).unwrap();
                        assert_eq!(out.len(), prefix + len);
                        for i in 0..prefix {
                            assert!(out.get_bit(i));
                        }
                        let mut dense_idx = offset;
                        let mut expected_dense = Vec::new();
                        for i in 0..len {
                            let valid = get_bit(&mask_bytes, offset + i);
                            let want = if valid {
                                let b = get_bit(&dense, dense_idx);
                                expected_dense.push(b);
                                dense_idx += 1;
                                b
                            } else {
                                unset_fill
                            };
                            assert_eq!(
                                out.get_bit(prefix + i),
                                want,
                                "prefix={prefix} offset={offset} len={len} fill={unset_fill} i={i}"
                            );
                        }
                        let mut compacted = Vec::new();
                        let mut writer = BitWordWriter::new(&mut compacted);
                        let scattered = BitChunks::new(out.as_slice(), prefix, len);
                        let (written, ones) = compact_bits_by_mask(scattered, mask, &mut writer);
                        writer.finish();
                        assert_eq!(written, expected_dense.len());
                        assert_eq!(ones, expected_dense.iter().filter(|&&b| b).count());
                        for (i, &want) in expected_dense.iter().enumerate() {
                            assert_eq!(get_bit(&compacted, i), want);
                        }
                    }
                }
            }
        }
        // All-zero and all-one mask edges.
        let zeros = [0u8; 16];
        let ones = [0xFFu8; 16];
        let mut src = [0u8; 16];
        set_bit(&mut src, 0, true);
        set_bit(&mut src, 64, true);
        let mut out = BitBuilder::new(0);
        scatter_bits_by_mask(&src, 0, BitChunks::new(&zeros, 0, 65), true, &mut out).unwrap();
        assert_eq!(out.iter().filter(|&b| b).count(), 65);
        out.clear();
        scatter_bits_by_mask(&src, 0, BitChunks::new(&ones, 0, 65), false, &mut out).unwrap();
        assert!(out.get_bit(0) && out.get_bit(64) && out.iter().filter(|&b| b).count() == 2);
    }

    #[test]
    fn pack_flags64_matches_portable_and_bits() {
        let mut rng = StdRng::seed_from_u64(0xF1A6_0064);
        for _ in 0..or_miri(256, 16) {
            let mut flags = [0u8; 64];
            let mut want = 0u64;
            for (i, slot) in flags.iter_mut().enumerate() {
                let bit = rng.random_bool(0.5);
                *slot = u8::from(bit);
                want |= u64::from(bit) << i;
            }
            assert_eq!(pack_flags64_portable(&flags), want);
            assert_eq!(pack_flags64(&flags), want);
        }
    }
}
