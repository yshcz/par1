//! Seeded multiply-fold hashing of byte strings for the dictionary tables.

use std::hash::BuildHasher;

/// Values up to this many bytes are hashed from two zero-padded 8-byte words.
pub(crate) const SHORT_LEN: usize = 15;

/// Per-table secret keys.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Seed([u64; 4]);

impl Seed {
    /// A fresh seed, different for every call.
    pub(crate) fn random() -> Self {
        // Each `RandomState` has fresh keys (a random per-thread base plus a counter)
        let mut x = std::collections::hash_map::RandomState::new().hash_one(0x5eed_u64);
        Self(std::array::from_fn(|_| {
            x = splitmix64(x);
            x
        }))
    }
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Multiply-fold mix of two 64-bit words.
#[inline(always)]
pub fn fold(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    (p as u64) ^ ((p >> 64) as u64)
}

/// Masks of the bytes of `a` and `b` that belong to a value of each length.
const MASKS: [[u64; 2]; SHORT_LEN + 1] = {
    let mut m = [[0; 2]; SHORT_LEN + 1];
    let mut len = 0;
    while len <= SHORT_LEN {
        let a = if len >= 8 { 8 } else { len };
        let b = len - a;
        m[len] = [low_bytes(a), low_bytes(b)];
        len += 1;
    }

    m
};

const fn low_bytes(n: usize) -> u64 {
    if n >= 8 { u64::MAX } else { (1 << (8 * n)) - 1 }
}

/// The two zero-padded little-endian words of a value of at most [`SHORT_LEN`] bytes
/// starting at `start`, read with two 8-byte loads when `data` has 16 bytes there.
#[inline(always)]
pub(crate) fn short_words(data: &[u8], start: usize, len: usize) -> (u64, u64) {
    debug_assert!(len <= SHORT_LEN);

    match data.get(start..start + 16) {
        Some(w) => {
            let a = u64::from_le_bytes(w[..8].try_into().unwrap());
            let b = u64::from_le_bytes(w[8..].try_into().unwrap());
            let [ma, mb] = MASKS[len & SHORT_LEN];
            (a & ma, b & mb)
        }
        None => short_words_slow(&data[start..start + len]),
    }
}

#[cold]
#[inline(never)]
fn short_words_slow(value: &[u8]) -> (u64, u64) {
    let mut buf = [0u8; 16];
    buf[..value.len()].copy_from_slice(value);
    (
        u64::from_le_bytes(buf[..8].try_into().unwrap()),
        u64::from_le_bytes(buf[8..].try_into().unwrap()),
    )
}

/// [`short_words`] without the bounds check.
///
/// # Safety
///
/// `start + 16 <= data.len()`.
#[inline(always)]
pub(crate) unsafe fn short_words_unchecked(data: &[u8], start: usize, len: usize) -> (u64, u64) {
    debug_assert!(start + 16 <= data.len());

    // SAFETY: the caller guarantees the 16 bytes are in `data`, and `[u8; 16]` has
    // alignment 1
    let w = unsafe { &*data.as_ptr().add(start).cast::<[u8; 16]>() };
    let a = u64::from_le_bytes(w[..8].try_into().unwrap());
    let b = u64::from_le_bytes(w[8..].try_into().unwrap());
    let [ma, mb] = MASKS[len & SHORT_LEN];
    (a & ma, b & mb)
}

/// The two zero-padded little-endian words of an inline byte view (`len <= 12`),
/// matching [`short_words`] without touching memory.
#[inline(always)]
pub(crate) fn view_inline_words(view: u128, len: usize) -> (u64, u64) {
    debug_assert!(len <= 12);
    let [ma, mb] = MASKS[len];
    (
        ((view >> 32) as u64) & ma,
        ((view >> 96) as u32 as u64) & mb,
    )
}

/// Hash of a value of `len <= SHORT_LEN` bytes given its [`short_words`].
#[inline(always)]
pub(crate) fn hash_short(a: u64, b: u64, len: usize, seed: &Seed) -> u64 {
    // `b` has at most 7 bytes, so its top byte is free to hold the length: `(a, b, len)`
    // maps injectively to the two multiplicands, and only seed-dependent collisions remain
    fold(a ^ seed.0[0], (b | ((len as u64) << 56)) ^ seed.0[1])
}

#[inline(always)]
fn r64(v: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(v[at..at + 8].try_into().unwrap())
}

/// Hash of a value longer than [`SHORT_LEN`] bytes.
///
/// Unless `full`, values longer than 32 bytes are hashed from their length and first
/// and last 16 bytes only, as [`hash_head_tail`].
#[inline(always)]
pub(crate) fn hash_long(v: &[u8], seed: &Seed, full: bool) -> u64 {
    let len = v.len();
    debug_assert!(len > SHORT_LEN);
    let tail = [r64(v, len - 16), r64(v, len - 8)];

    if !(full && len > 32) {
        return hash_head_tail([r64(v, 0), r64(v, 8)], tail, len, seed);
    }
    hash_long_full(v, tail, seed)
}

#[cold]
#[inline(never)]
fn hash_long_full(v: &[u8], tail: [u64; 2], seed: &Seed) -> u64 {
    let len = v.len();
    let [k0, k1, k2, k3] = seed.0;
    let mut s0 = k2 ^ len as u64;
    let mut s1 = k3;

    // 16-byte chunks at 0, 16, 32, ... while they end before the last 16 bytes, then
    // the last 16 bytes: the positions depend only on `len` and cover every byte
    let (pairs, rest) = v[..len - 1].as_chunks::<32>();

    for c in pairs {
        s0 = fold(r64(c, 0) ^ k0, r64(c, 8) ^ s0);
        s1 = fold(r64(c, 16) ^ k1, r64(c, 24) ^ s1);
    }

    if let Some(c) = rest.get(..16) {
        s0 = fold(r64(c, 0) ^ k0, r64(c, 8) ^ s0);
    }

    s1 = fold(tail[0] ^ k1, tail[1] ^ s1);
    fold(s0 ^ k3, s1 ^ k2)
}

/// [`hash_long`] of a value of `len` bytes, more than [`SHORT_LEN`], from the two
/// little-endian words of its first and of its last 16 bytes; for values of up to 32
/// bytes, which these words cover, or with partial hashing.
#[inline(always)]
pub(crate) fn hash_head_tail(head: [u64; 2], tail: [u64; 2], len: usize, seed: &Seed) -> u64 {
    let [k0, k1, k2, k3] = seed.0;
    let s0 = fold(head[0] ^ k0, head[1] ^ (k2 ^ len as u64));
    let s1 = fold(tail[0] ^ k1, tail[1] ^ k3);
    fold(s0 ^ k3, s1 ^ k2)
}

/// Hash and zero-padded first word of any value, as the specialised paths above.
#[inline(always)]
pub(crate) fn hash_bytes(v: &[u8], seed: &Seed, full: bool) -> (u64, u64) {
    if v.len() <= SHORT_LEN {
        let (a, b) = short_words(v, 0, v.len());
        (hash_short(a, b, v.len(), seed), a)
    } else {
        (hash_long(v, seed, full), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_tail_hash_is_the_long_hash() {
        let seed = Seed::random();
        let bytes: Vec<u8> = (0..200u32).map(|i| (i * 37 + 11) as u8).collect();

        for len in SHORT_LEN + 1..=100 {
            let v = &bytes[len % 7..len % 7 + len];
            let head = [r64(v, 0), r64(v, 8)];
            let tail = [r64(v, len - 16), r64(v, len - 8)];
            let h = hash_head_tail(head, tail, len, &seed);
            assert_eq!(h, hash_long(v, &seed, false), "{len}");

            if len <= 32 {
                assert_eq!(h, hash_long(v, &seed, true), "{len}");
                assert_eq!(hash_bytes(v, &seed, true).0, h);
            }
        }
    }
}
