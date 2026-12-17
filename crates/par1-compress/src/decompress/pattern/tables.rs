//! Pure compile-time tables and portable bit-shift helpers for short-offset
//! (`1..16`) overlapping pattern expansion.

/// 64-byte-aligned per-offset shuffle indices expanding the 16 initialized
/// history bytes before `d` (`d[-16..0]`) into 64 repeating pattern bytes for
/// every short overlapping copy offset `1..16`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
#[repr(C, align(64))]
pub(super) struct PatternTable(pub(super) [[u8; 64]; 16]);

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
const fn build_pattern_table() -> PatternTable {
    let mut table = [[0u8; 64]; 16];
    let mut offset = 1;
    while offset < 16 {
        let start = 16 - offset;
        let mut i = 0;
        while i < 64 {
            table[offset][i] = (start + (i % offset)) as u8;
            i += 1;
        }
        offset += 1;
    }
    PatternTable(table)
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
pub(super) static PATTERN_TABLE: PatternTable = build_pattern_table();

/// Bit-shift counts (`8 * (16 % offset)` and `8 * (offset - (16 % offset))`)
/// for division-free 16-byte rotation in portable pattern expansion.
#[cfg(any(not(target_arch = "aarch64"), miri, test))]
pub(super) const PATTERN_ROT_RIGHT_BITS: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut o = 1;
    while o < 16 {
        t[o] = (8 * (16 % o)) as u8;
        o += 1;
    }
    t
};

#[cfg(any(not(target_arch = "aarch64"), miri, test))]
pub(super) const PATTERN_ROT_LEFT_BITS: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut o = 1;
    while o < 16 {
        t[o] = (8 * (o - (16 % o))) as u8;
        o += 1;
    }
    t
};

/// Largest multiple of `offset` at most 32, for every `offset` in `1..16`.
///
/// Every entry for `offset in 1..16` lies in `22..=32` (`>= 16`), so after
/// seeding 32 bytes with [`super::pattern32`], an extended LZ4 match can step
/// by non-overlapping 16-byte copies from `written - period`.
#[cfg(feature = "lz4")]
pub(in crate::decompress) const PATTERN_PERIOD_32: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut o = 1;
    while o < 16 {
        t[o] = ((32 / o) * o) as u8;
        o += 1;
    }
    t
};

/// Expands the last `offset` bytes (`1..16`) of the 16-byte little-endian
/// `history` window into 16 repeating bytes without runtime checked shifts.
#[cfg(any(not(target_arch = "aarch64"), miri, test))]
#[inline(always)]
pub(super) fn expand_period16(history: u128, offset: usize) -> u128 {
    let mut pattern = history >> (8 * (16 - offset));
    pattern |= pattern << (8 * offset);
    if offset < 8 {
        pattern |= pattern << (16 * offset);
        if offset < 4 {
            pattern |= pattern << (32 * offset);
            if offset < 2 {
                pattern |= pattern << 64;
            }
        }
    }
    pattern
}
