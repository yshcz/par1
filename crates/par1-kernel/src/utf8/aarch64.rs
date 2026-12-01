//! NEON boolean UTF-8 validation using the Keiser–Lemire lookup method.

use core::arch::aarch64::*;

use super::lookup::{CURR_HIGH, PREV_HIGH, PREV_LOW, TWO_CONTS};

const PAIR_TABLES: [[u8; 16]; 3] = [PREV_HIGH, PREV_LOW, CURR_HIGH];

type Block = [uint8x16_t; 4];

#[inline]
fn load_tables() -> [uint8x16_t; 3] {
    PAIR_TABLES.each_ref().map(|table| {
        // SAFETY: NEON is enabled and each table has 16 initialized bytes.
        unsafe { vld1q_u8(table.as_ptr()) }
    })
}

#[inline(always)]
fn load(block: &[u8; 64]) -> Block {
    // SAFETY: NEON is enabled for this module. Each unaligned load fits in the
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
    let mut padded = [0; 64];
    // Use constant-size copies (the two ranges may overlap within the
    // source or within the destination) to keep this out of libc memcpy.
    macro_rules! copy_ends {
        ($n:expr) => {{
            let (_, end) = tail.split_last_chunk::<$n>().unwrap();
            padded[..$n].copy_from_slice(&tail[..$n]);
            padded[tail.len() - $n..tail.len()].copy_from_slice(end);
        }};
    }
    match tail.len() {
        32..=63 => copy_ends!(32),
        16..=31 => copy_ends!(16),
        8..=15 => copy_ends!(8),
        4..=7 => copy_ends!(4),
        2..=3 => copy_ends!(2),
        1 => padded[0] = tail[0],
        _ => unreachable!("expected a nonempty tail shorter than 64 bytes"),
    }
    load(&padded)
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
    // SAFETY: NEON is enabled and LIMITS is a fully initialized 16-byte array.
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
pub(super) fn validate(data: &[u8]) -> bool {
    if data.len() < 64 {
        return std::str::from_utf8(data).is_ok();
    }
    if let Ok(block) = <&[u8; 64]>::try_from(data) {
        // SAFETY: This module is only compiled with NEON enabled.
        return unsafe { validate_one(block) };
    }
    // SAFETY: This module is only compiled with NEON enabled.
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

/// # Safety
/// The CPU must support NEON.
#[target_feature(enable = "neon")]
// Keep the tail buffer and SIMD loop out of the short-input dispatcher.
#[inline(never)]
pub(super) unsafe fn validate_neon(data: &[u8]) -> bool {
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
