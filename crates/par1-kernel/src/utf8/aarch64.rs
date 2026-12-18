//! NEON UTF-8 validation (Keiser–Lemire lookup), anchor-pair scanning, and
//! substring search.

use core::arch::aarch64::*;

use crate::simd::neon::load_u8x16;

use super::lookup::{CURR_HIGH, PREV_HIGH, PREV_LOW, TWO_CONTS};

type Block = [uint8x16_t; 4];

#[inline]
#[target_feature(enable = "neon")]
fn load_tables() -> [uint8x16_t; 3] {
    [
        load_u8x16(&PREV_HIGH),
        load_u8x16(&PREV_LOW),
        load_u8x16(&CURR_HIGH),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn load(block: &[u8; 64]) -> Block {
    let (chunks, _) = block.as_chunks::<16>();
    [
        load_u8x16(&chunks[0]),
        load_u8x16(&chunks[1]),
        load_u8x16(&chunks[2]),
        load_u8x16(&chunks[3]),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn load_tail(tail: &[u8]) -> Block {
    load(&super::pad_tail(tail))
}

#[inline]
#[target_feature(enable = "neon")]
fn is_ascii([a, b, c, d]: Block) -> bool {
    vmaxvq_u8(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d))) < 0x80
}

#[inline]
#[target_feature(enable = "neon")]
fn incomplete(last: uint8x16_t) -> uint8x16_t {
    // Leads of at least 4, 3, or 2 bytes in the final 3, 2, or 1 lanes,
    // respectively, require continuation bytes beyond this block.
    const LIMITS: [u8; 16] = [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xef, 0xdf,
        0xbf,
    ];
    vqsubq_u8(last, load_u8x16(&LIMITS))
}

#[inline]
#[target_feature(enable = "neon")]
fn check(prev: uint8x16_t, curr: uint8x16_t, tables: [uint8x16_t; 3]) -> uint8x16_t {
    let p1 = vextq_u8::<15>(prev, curr);
    let p2 = vextq_u8::<14>(prev, curr);
    let p3 = vextq_u8::<13>(prev, curr);
    let pairs = vandq_u8(
        vandq_u8(
            vqtbl1q_u8(tables[0], vshrq_n_u8::<4>(p1)),
            vqtbl1q_u8(tables[1], vandq_u8(p1, vdupq_n_u8(15))),
        ),
        vqtbl1q_u8(tables[2], vshrq_n_u8::<4>(curr)),
    );
    // For two adjacent continuation bytes, the second must be the third or
    // fourth byte of a scalar. The biased saturating subtracts put those
    // length tests in the same bit as TWO_CONTS, without a byte comparison.
    let required = vorrq_u8(
        vqsubq_u8(p2, vdupq_n_u8(0x60)),
        vqsubq_u8(p3, vdupq_n_u8(0x70)),
    );
    veorq_u8(pairs, vandq_u8(required, vdupq_n_u8(TWO_CONTS)))
}

#[inline]
#[target_feature(enable = "neon")]
fn check_block(prev: uint8x16_t, [a, b, c, d]: Block, tables: [uint8x16_t; 3]) -> uint8x16_t {
    let ab = vorrq_u8(check(prev, a, tables), check(a, b, tables));
    let cd = vorrq_u8(check(b, c, tables), check(c, d, tables));
    vorrq_u8(ab, cd)
}

#[inline]
#[expect(unsafe_code, reason = "NEON target_feature dispatch")]
pub(super) fn validate(data: &[u8]) -> bool {
    if data.len() < 64 {
        return std::str::from_utf8(data).is_ok();
    }
    if let Ok(block) = <&[u8; 64]>::try_from(data) {
        // SAFETY: [cpu-feature] This module is only compiled with NEON enabled.
        return unsafe { validate_one(block) };
    }
    // SAFETY: [cpu-feature] This module is only compiled with NEON enabled.
    unsafe { validate_neon(data) }
}

#[target_feature(enable = "neon")]
#[inline(never)]
fn validate_one(block: &[u8; 64]) -> bool {
    let block = load(block);
    if is_ascii(block) {
        return true;
    }
    let error = check_block(vdupq_n_u8(0), block, load_tables());
    vmaxvq_u8(vorrq_u8(error, incomplete(block[3]))) == 0
}

#[target_feature(enable = "neon")]
// Keep the tail buffer and SIMD loop out of the short-input dispatcher.
#[inline(never)]
pub(super) fn validate_neon(data: &[u8]) -> bool {
    let (blocks, tail) = data.as_chunks::<64>();
    let mut blocks = blocks.iter();
    let tables = load_tables();
    let zero = vdupq_n_u8(0);
    let mut error = zero;
    let mut prev = zero;
    let mut first_non_ascii = None;
    for block in blocks.by_ref() {
        let block = load(block);
        if !is_ascii(block) {
            first_non_ascii = Some(block);
            break;
        }
    }
    if let Some(first) = first_non_ascii {
        error = check_block(zero, first, tables);
        // Reject a malformed prefix without scanning the entire input. A
        // pending scalar alone is not an error: the next block can finish it.
        if !blocks.as_slice().is_empty() && vmaxvq_u8(error) != 0 {
            return false;
        }
        prev = first[3];
        for block in blocks {
            let block = load(block);
            if is_ascii(block) {
                // ASCII cannot finish a pending scalar, and after 64 ASCII bytes
                // no bytes from the earlier block can affect future checks.
                error = vorrq_u8(error, incomplete(prev));
                prev = zero;
            } else {
                error = vorrq_u8(error, check_block(prev, block, tables));
                prev = block[3];
            }
        }
    }
    if !tail.is_empty() {
        let block = load_tail(tail);
        if !is_ascii(block) {
            // Padding is ASCII: it cannot complete an otherwise truncated scalar.
            return vmaxvq_u8(vorrq_u8(error, check_block(prev, block, tables))) == 0;
        }
        // An all-ASCII tail cannot complete a scalar; use the EOF check below.
    }
    vmaxvq_u8(vorrq_u8(error, incomplete(prev))) == 0
}

#[inline]
#[target_feature(enable = "neon")]
fn mask_u32_neon(
    [mut a, mut b, mut c, mut d]: Block,
    masked: &[usize],
    next: &mut usize,
    base: usize,
) -> Block {
    let end = base + 64;
    #[inline]
    #[target_feature(enable = "neon")]
    fn keep(at: usize) -> Block {
        load(super::U32_KEEP_MASK[at..].first_chunk::<64>().unwrap())
    }
    let at = |offset: usize| end.saturating_sub(offset).min(68);
    let i = *next;
    let mut last = masked.get(i).copied().unwrap_or(usize::MAX);
    let [k0, k1, k2, k3] = keep(at(last));
    a = vandq_u8(a, k0);
    b = vandq_u8(b, k1);
    c = vandq_u8(c, k2);
    d = vandq_u8(d, k3);
    let mut j = i + usize::from(last < end);
    while let Some(&offset) = masked.get(j)
        && offset < end
    {
        let [k0, k1, k2, k3] = keep(at(offset));
        a = vandq_u8(a, k0);
        b = vandq_u8(b, k1);
        c = vandq_u8(c, k2);
        d = vandq_u8(d, k3);
        last = offset;
        j += 1;
    }
    let reaches = end.saturating_sub(last).wrapping_sub(1) < 3;
    *next = j - usize::from(reaches);
    [a, b, c, d]
}

/// Validates UTF-8 across the unmasked spans of `data` outside sorted 4-byte
/// `masked` offsets.
#[inline(never)]
#[expect(unsafe_code, reason = "NEON target_feature dispatch")]
pub(super) fn validate_masked_u32(data: &[u8], masked: &[usize]) -> bool {
    let mut unused_hits = Vec::new();
    // SAFETY: [cpu-feature] This module is only compiled with NEON enabled.
    unsafe {
        validate_masked_u32_neon_inner::<true, false, false>(
            data,
            masked,
            0,
            0,
            0,
            &mut unused_hits,
        )
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
fn push_neon_hits(base: usize, [eq0, eq1, eq2, eq3]: Block, hits: &mut Vec<usize>) {
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bits = load_u8x16(&BIT_MASK);
    let m0 = vandq_u8(eq0, bits);
    let m1 = vandq_u8(eq1, bits);
    let m2 = vandq_u8(eq2, bits);
    let m3 = vandq_u8(eq3, bits);
    let p01 = vpaddq_u8(m0, m1);
    let p23 = vpaddq_u8(m2, m3);
    let p0123 = vpaddq_u8(p01, p23);
    let packed = vpaddq_u8(p0123, p0123);
    let mut mask = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(packed));
    #[cfg(target_endian = "big")]
    {
        mask = mask.swap_bytes();
    }
    while mask != 0 {
        let tz = mask.trailing_zeros() as usize;
        hits.push(base + tz);
        mask &= mask - 1;
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn scan_pair_block_neon<const DELTA_ZERO: bool>(
    raw: Block,
    shifted: &[u8; 64],
    base: usize,
    vc0: uint8x16_t,
    vc1: uint8x16_t,
    hits: &mut Vec<usize>,
) {
    let eq = if DELTA_ZERO {
        [
            vceqq_u8(raw[0], vc0),
            vceqq_u8(raw[1], vc0),
            vceqq_u8(raw[2], vc0),
            vceqq_u8(raw[3], vc0),
        ]
    } else {
        let shifted = load(shifted);
        [
            vandq_u8(vceqq_u8(raw[0], vc0), vceqq_u8(shifted[0], vc1)),
            vandq_u8(vceqq_u8(raw[1], vc0), vceqq_u8(shifted[1], vc1)),
            vandq_u8(vceqq_u8(raw[2], vc0), vceqq_u8(shifted[2], vc1)),
            vandq_u8(vceqq_u8(raw[3], vc0), vceqq_u8(shifted[3], vc1)),
        ]
    };
    let any = vorrq_u8(vorrq_u8(eq[0], eq[1]), vorrq_u8(eq[2], eq[3]));
    if vmaxvq_u8(any) != 0 {
        push_neon_hits(base, eq, hits);
    }
}

/// NEON (64 bytes/iter) anchor-pair scan.
#[inline(never)]
#[expect(unsafe_code, reason = "NEON target_feature dispatch")]
pub(super) fn find_pair(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    let limit = data.len() - delta;
    let (raw_blocks, _) = data[..limit].as_chunks::<64>();
    let (shifted_blocks, _) = data[delta..].as_chunks::<64>();
    // SAFETY: [cpu-feature] This module is only compiled with NEON enabled.
    unsafe {
        let vc0 = vdupq_n_u8(c0);
        let vc1 = vdupq_n_u8(c1);
        if delta == 0 {
            for (i, block) in raw_blocks.iter().enumerate() {
                scan_pair_block_neon::<true>(load(block), block, i * 64, vc0, vc1, hits);
            }
        } else {
            for (i, (block, shifted)) in raw_blocks.iter().zip(shifted_blocks).enumerate() {
                scan_pair_block_neon::<false>(load(block), shifted, i * 64, vc0, vc1, hits);
            }
        }
    }
    super::find_pair_scalar(data, raw_blocks.len() * 64, c0, c1, delta, hits);
}

#[inline]
#[target_feature(enable = "neon")]
fn validate_masked_u32_neon_inner<
    const HAS_MASKS: bool,
    const FIND_PAIR: bool,
    const DELTA_ZERO: bool,
>(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    let limit = if FIND_PAIR && !(DELTA_ZERO && c0 != c1) {
        data.len().saturating_sub(delta)
    } else {
        0
    };
    let vc0 = vdupq_n_u8(c0);
    let vc1 = vdupq_n_u8(c1);
    let (blocks, tail) = data.as_chunks::<64>();
    let pair_blocks = if FIND_PAIR { limit / 64 } else { 0 };
    let (pair_slice, rest_slice) = blocks.split_at(pair_blocks);
    let tables = load_tables();
    let zero = vdupq_n_u8(0);
    let mut error = zero;
    let mut prev = zero;
    let mut next = 0usize;
    let mut base = 0usize;
    if FIND_PAIR && !pair_slice.is_empty() {
        let shifted_slice = if DELTA_ZERO {
            pair_slice
        } else {
            &data[delta..].as_chunks::<64>().0[..pair_blocks]
        };
        for (block, shifted) in pair_slice.iter().zip(shifted_slice) {
            let raw = load(block);
            scan_pair_block_neon::<DELTA_ZERO>(raw, shifted, base, vc0, vc1, hits);
            let cleared = if HAS_MASKS {
                mask_u32_neon(raw, masked, &mut next, base)
            } else {
                raw
            };
            base += 64;
            if is_ascii(cleared) {
                error = vorrq_u8(error, incomplete(prev));
                prev = zero;
            } else {
                error = vorrq_u8(error, check_block(prev, cleared, tables));
                prev = cleared[3];
            }
        }
    }
    let pair_done = base;
    for block in rest_slice {
        let raw = load(block);
        let cleared = if HAS_MASKS {
            mask_u32_neon(raw, masked, &mut next, base)
        } else {
            raw
        };
        base += 64;
        if is_ascii(cleared) {
            error = vorrq_u8(error, incomplete(prev));
            prev = zero;
        } else {
            error = vorrq_u8(error, check_block(prev, cleared, tables));
            prev = cleared[3];
        }
    }
    if !tail.is_empty() {
        let raw = load_tail(tail);
        let cleared = if HAS_MASKS {
            mask_u32_neon(raw, masked, &mut next, base)
        } else {
            raw
        };
        if !is_ascii(cleared) {
            if vmaxvq_u8(vorrq_u8(error, check_block(prev, cleared, tables))) != 0 {
                return false;
            }
            if FIND_PAIR {
                super::find_pair_scalar(data, pair_done, c0, c1, delta, hits);
            }
            return true;
        }
    }
    if vmaxvq_u8(vorrq_u8(error, incomplete(prev))) != 0 {
        return false;
    }
    if FIND_PAIR {
        super::find_pair_scalar(data, pair_done, c0, c1, delta, hits);
    }
    true
}

#[inline]
#[target_feature(enable = "neon")]
#[expect(
    clippy::too_many_arguments,
    reason = "internal NEON helper keeping vector registers in arguments"
)]
fn check_subslice_16_neon(
    haystack: &[u8],
    needle: &[u8],
    base: usize,
    b0: &[u8; 16],
    b1: &[u8; 16],
    vc0: uint8x16_t,
    vc1: uint8x16_t,
    bits: uint8x16_t,
) -> Option<usize> {
    let m0 = vceqq_u8(load_u8x16(b0), vc0);
    let eq = if needle.len() == 1 {
        m0
    } else {
        vandq_u8(m0, vceqq_u8(load_u8x16(b1), vc1))
    };
    if vmaxvq_u8(eq) == 0 {
        return None;
    }
    let m = vandq_u8(eq, bits);
    let lo = vaddv_u8(vget_low_u8(m));
    let hi = vaddv_u8(vget_high_u8(m));
    let mask = u32::from(lo) | (u32::from(hi) << 8);
    super::verify_subslice_mask(haystack, needle, base, mask)
}

/// NEON (16 bytes/iter) zero-allocation substring pair search.
#[inline(never)]
#[expect(unsafe_code, reason = "NEON target_feature dispatch")]
pub(super) fn find_subslice_pair(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let nlen = needle.len();
    assert!(
        nlen > 0 && haystack.len() >= nlen && offset.checked_add(delta).is_some_and(|i| i < nlen)
    );
    let count = haystack.len() - nlen + 1;
    assert!(count >= 16);
    let c0 = needle[offset];
    let c1 = needle[offset + delta];

    let s0 = &haystack[offset..offset + count];
    let s1 = &haystack[offset + delta..offset + delta + count];
    let (c0_blocks, _) = s0.as_chunks::<16>();
    let (c1_blocks, _) = s1.as_chunks::<16>();
    // SAFETY: [cpu-feature] This module is only compiled with NEON enabled.
    unsafe {
        let vc0 = vdupq_n_u8(c0);
        let vc1 = vdupq_n_u8(c1);
        let bits = load_u8x16(&BIT_MASK);
        for (i, (b0, b1)) in c0_blocks.iter().zip(c1_blocks).enumerate() {
            if let Some(found) =
                check_subslice_16_neon(haystack, needle, i * 16, b0, b1, vc0, vc1, bits)
            {
                return Some(found);
            }
        }
        if !count.is_multiple_of(16) {
            let b0 = s0.last_chunk::<16>().unwrap();
            let b1 = s1.last_chunk::<16>().unwrap();
            return check_subslice_16_neon(haystack, needle, count - 16, b0, b1, vc0, vc1, bits);
        }
    }
    None
}

/// Fused single-load NEON UTF-8 validation (with 4-byte masked `u32` spans)
/// and anchor-pair prefilter scan.
#[inline(never)]
#[expect(unsafe_code, reason = "NEON target_feature dispatch")]
pub(super) fn validate_masked_u32_and_find_pair(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    if delta == 0 && c0 != c1 {
        return validate_masked_u32(data, masked);
    }
    // SAFETY: [cpu-feature] This module is only compiled with NEON enabled.
    unsafe {
        match (masked.is_empty(), delta == 0) {
            (true, false) => validate_masked_u32_neon_inner::<false, true, false>(
                data, masked, c0, c1, delta, hits,
            ),
            (false, false) => validate_masked_u32_neon_inner::<true, true, false>(
                data, masked, c0, c1, delta, hits,
            ),
            (true, true) => validate_masked_u32_neon_inner::<false, true, true>(
                data, masked, c0, c1, delta, hits,
            ),
            (false, true) => validate_masked_u32_neon_inner::<true, true, true>(
                data, masked, c0, c1, delta, hits,
            ),
        }
    }
}
