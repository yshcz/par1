//! NEON boolean UTF-8 validation using the Keiser–Lemire lookup method.

use core::arch::aarch64::*;

use super::lookup::{CURR_HIGH, PREV_HIGH, PREV_LOW, TWO_CONTS};

const PAIR_TABLES: [[u8; 16]; 3] = [PREV_HIGH, PREV_LOW, CURR_HIGH];

type Block = [uint8x16_t; 4];

#[inline]
#[expect(unsafe_code)]
fn load_tables() -> [uint8x16_t; 3] {
    PAIR_TABLES.each_ref().map(|table| {
        // SAFETY: [local] NEON is enabled and each table has 16 initialized bytes.
        unsafe { vld1q_u8(table.as_ptr()) }
    })
}

#[inline(always)]
#[expect(unsafe_code)]
fn load(block: &[u8; 64]) -> Block {
    // SAFETY: [local] NEON is enabled for this module. Each unaligned load fits in the
    // initialized 64-byte array.
    unsafe {
        let p = block.as_ptr();
        [
            vld1q_u8(p),
            vld1q_u8(p.add(16)),
            vld1q_u8(p.add(32)),
            vld1q_u8(p.add(48)),
        ]
    }
}

#[inline]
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
#[expect(unsafe_code)]
fn incomplete(last: uint8x16_t) -> uint8x16_t {
    // Leads of at least 4, 3, or 2 bytes in the final 3, 2, or 1 lanes,
    // respectively, require continuation bytes beyond this block.
    const LIMITS: [u8; 16] = [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xef, 0xdf,
        0xbf,
    ];
    // SAFETY: [local] NEON is enabled and LIMITS is a fully initialized 16-byte array.
    vqsubq_u8(last, unsafe { vld1q_u8(LIMITS.as_ptr()) })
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
#[expect(unsafe_code)]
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
    if let Some(first) = blocks.by_ref().map(load).find(|&block| !is_ascii(block)) {
        error = check_block(zero, first, tables);
        // Reject a malformed prefix without scanning the entire input. A
        // pending scalar alone is not an error: the next block can finish it.
        if !blocks.as_slice().is_empty() && vmaxvq_u8(error) != 0 {
            return false;
        }
        prev = first[3];
        for block in blocks.map(load) {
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
    #[inline(always)]
    #[expect(unsafe_code)]
    fn keep(at: usize) -> Block {
        let p = super::U32_KEEP_MASK[at..at + 64].as_ptr();
        // SAFETY: [local] NEON is enabled and all four 16-byte loads fit inside U32_KEEP_MASK[at..at+64].
        unsafe {
            [
                vld1q_u8(p),
                vld1q_u8(p.add(16)),
                vld1q_u8(p.add(32)),
                vld1q_u8(p.add(48)),
            ]
        }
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
#[target_feature(enable = "neon")]
pub(super) fn validate_masked_u32_neon(data: &[u8], masked: &[usize]) -> bool {
    let mut unused_hits = Vec::new();
    validate_masked_u32_neon_inner::<true, false>(data, masked, 0, 0, 0, &mut unused_hits)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
#[expect(unsafe_code)]
fn push_neon_hits(base: usize, [eq0, eq1, eq2, eq3]: Block, hits: &mut Vec<usize>) {
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: [local] NEON is enabled and BIT_MASK is 16 initialized bytes.
    let bits = unsafe { vld1q_u8(BIT_MASK.as_ptr()) };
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
#[expect(unsafe_code)]
fn scan_pair_block_neon(
    raw: Block,
    data: &[u8],
    base: usize,
    vc0: uint8x16_t,
    vc1: uint8x16_t,
    delta: usize,
    hits: &mut Vec<usize>,
) {
    let eq = if delta == 0 {
        [
            vceqq_u8(raw[0], vc0),
            vceqq_u8(raw[1], vc0),
            vceqq_u8(raw[2], vc0),
            vceqq_u8(raw[3], vc0),
        ]
    } else {
        // SAFETY: [caller] NEON is enabled and caller ensures `base + delta + 64 <= data.len()`.
        let shifted = unsafe {
            let p = data.as_ptr().add(base + delta);
            [
                vld1q_u8(p),
                vld1q_u8(p.add(16)),
                vld1q_u8(p.add(32)),
                vld1q_u8(p.add(48)),
            ]
        };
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
#[target_feature(enable = "neon")]
#[expect(unsafe_code)]
pub(super) fn find_pair_neon(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    let limit = data.len() - delta;
    let vc0 = vdupq_n_u8(c0);
    let vc1 = vdupq_n_u8(c1);
    let mut base = 0usize;
    while base + 64 <= limit {
        // SAFETY: [local] NEON is enabled and `base + 64 <= limit <= data.len()`.
        let raw = unsafe {
            let p = data.as_ptr().add(base);
            [
                vld1q_u8(p),
                vld1q_u8(p.add(16)),
                vld1q_u8(p.add(32)),
                vld1q_u8(p.add(48)),
            ]
        };
        scan_pair_block_neon(raw, data, base, vc0, vc1, delta, hits);
        base += 64;
    }
    super::find_pair_scalar(data, base, c0, c1, delta, hits);
}

#[inline]
#[target_feature(enable = "neon")]
fn validate_masked_u32_neon_inner<const HAS_MASKS: bool, const FIND_PAIR: bool>(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    let limit = if FIND_PAIR && !(delta == 0 && c0 != c1) {
        data.len().saturating_sub(delta)
    } else {
        0
    };
    let vc0 = vdupq_n_u8(c0);
    let vc1 = vdupq_n_u8(c1);
    let (blocks, tail) = data.as_chunks::<64>();
    let tables = load_tables();
    let zero = vdupq_n_u8(0);
    let mut error = zero;
    let mut prev = zero;
    let mut next = 0usize;
    let mut base = 0usize;
    let mut pair_done = 0usize;
    for block in blocks {
        let raw = load(block);
        if FIND_PAIR && base + 64 <= limit {
            scan_pair_block_neon(raw, data, base, vc0, vc1, delta, hits);
            pair_done = base + 64;
        }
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
#[expect(unsafe_code)]
fn check_subslice_16_neon(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
    base: usize,
    vc0: uint8x16_t,
    vc1: uint8x16_t,
    bits: uint8x16_t,
) -> Option<usize> {
    let nlen = needle.len();
    // SAFETY: [caller] NEON is enabled and
    // `base + offset + delta + 16 <= count + (nlen - 1) == haystack.len()`.
    let eq = unsafe {
        let p0 = haystack.as_ptr().add(base + offset);
        let m0 = vceqq_u8(vld1q_u8(p0), vc0);
        if nlen == 1 {
            m0
        } else {
            let m1 = vceqq_u8(vld1q_u8(p0.add(delta)), vc1);
            vandq_u8(m0, m1)
        }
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
#[target_feature(enable = "neon")]
#[expect(unsafe_code)]
pub(super) fn find_subslice_pair_neon(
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
    let vc0 = vdupq_n_u8(c0);
    let vc1 = vdupq_n_u8(c1);
    // SAFETY: [local] NEON is enabled and BIT_MASK is 16 initialized bytes.
    let bits = unsafe { vld1q_u8(BIT_MASK.as_ptr()) };

    let mut base = 0usize;
    while base + 16 <= count {
        if let Some(found) =
            check_subslice_16_neon(haystack, needle, offset, delta, base, vc0, vc1, bits)
        {
            return Some(found);
        }
        base += 16;
    }
    if base < count {
        return check_subslice_16_neon(haystack, needle, offset, delta, count - 16, vc0, vc1, bits);
    }
    None
}

/// Fused single-load NEON UTF-8 validation (with 4-byte masked `u32` spans)
/// and anchor-pair prefilter scan.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) fn validate_masked_u32_and_find_pair_neon(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    if masked.is_empty() {
        validate_masked_u32_neon_inner::<false, true>(data, masked, c0, c1, delta, hits)
    } else {
        validate_masked_u32_neon_inner::<true, true>(data, masked, c0, c1, delta, hits)
    }
}
