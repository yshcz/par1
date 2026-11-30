//! Sizes, and the random generator, of the unit tests under Miri.
//!
//! Natively the tests run at their full sizes, rounds and seeds: random volume
//! is what finds wrong results. Miri interprets the code two to three orders of
//! magnitude slower, and what it adds is the check of the `unsafe` code for
//! undefined behavior, which needs every path taken with the shapes that
//! matter (empty, one value, the edges of blocks of 8 to 64 values and of
//! 64-bit words, unaligned starts, every bit and byte width), not volume. So
//! under Miri the tests keep their widths and the thresholds of the code they
//! cross, and take fewer rounds and shorter lengths. Each call site names the
//! native value first and the Miri value second. Natively every helper here
//! returns what the tests computed before they used it.

use std::ops::{Bound, RangeBounds};

use rand::prelude::*;

/// `native`, or `miri` under Miri.
pub(crate) fn or_miri<T>(native: T, miri: T) -> T {
    if cfg!(miri) { miri } else { native }
}

/// The lengths in `range`, in increasing order: every one natively; under Miri
/// its first and last, 0 to 3, and the neighbours `2^k - 1`, `2^k` and
/// `2^k + 1` of each power of two from 8 on, those of them in `range`.
pub(crate) fn lengths(range: impl RangeBounds<usize>) -> Vec<usize> {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s + 1,
        Bound::Unbounded => 0,
    };
    let last = match range.end_bound() {
        Bound::Included(&e) => e,
        Bound::Excluded(&e) if e > start => e - 1,
        Bound::Excluded(_) => return Vec::new(),
        Bound::Unbounded => panic!("lengths of an unbounded range"),
    };
    if !cfg!(miri) {
        return (start..=last).collect();
    }

    let around = (3..usize::BITS).flat_map(|k| {
        let p = 1usize << k;
        [p - 1, p, p + 1]
    });
    let mut v: Vec<usize> = [start, last]
        .into_iter()
        .chain(0..=3)
        .chain(around.take_while(|&n| n <= last))
        .filter(|&n| (start..=last).contains(&n))
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

// The generator of the tests: `rand`'s `StdRng` natively, and under Miri
// `SplitMix64`, seeded the same way. A word of ChaCha12 costs hundreds of
// interpreted steps, which made drawing the inputs most of the run time of
// the tests under Miri; there they draw other values anyway, at other sizes.
#[cfg(miri)]
pub(crate) use SplitMix64 as StdRng;
#[cfg(not(miri))]
pub(crate) use rand::rngs::StdRng;

/// SplitMix64 (Steele, Lea and Flood), the generator of the tests under Miri:
/// a few operations per word.
#[cfg(miri)]
#[derive(Clone, Debug)]
pub(crate) struct SplitMix64(u64);

#[cfg(miri)]
impl rand::TryRng for SplitMix64 {
    type Error = std::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok((self.try_next_u64()? >> 32) as u32)
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = self.0;
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Ok(z ^ (z >> 31))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        for c in dst.chunks_mut(8) {
            c.copy_from_slice(&self.try_next_u64()?.to_le_bytes()[..c.len()]);
        }
        Ok(())
    }
}

#[cfg(miri)]
impl SeedableRng for SplitMix64 {
    type Seed = [u8; 8];

    fn from_seed(seed: [u8; 8]) -> Self {
        Self(u64::from_le_bytes(seed))
    }

    fn seed_from_u64(state: u64) -> Self {
        Self(state)
    }
}

/// `n` random bytes from `rng`: natively one draw of `rng.random::<u8>()` per
/// byte, the values the tests have always drawn; under Miri filled with
/// `fill_bytes`, which draws a quarter of the words and is interpreted several
/// times faster.
pub(crate) fn random_bytes(rng: &mut impl Rng, n: usize) -> Vec<u8> {
    if cfg!(miri) {
        let mut v = vec![0; n];
        rng.fill_bytes(&mut v);
        v
    } else {
        (0..n).map(|_| rng.random()).collect()
    }
}

mod tests {
    use super::*;

    #[test]
    fn lengths_of_ranges() {
        let every = |r: std::ops::RangeInclusive<usize>| r.collect::<Vec<_>>();
        if cfg!(miri) {
            assert_eq!(
                lengths(0..=70),
                [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 70]
            );
            assert_eq!(lengths(5..40), [5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 39]);
            assert_eq!(lengths(0..2), [0, 1]);
        } else {
            assert_eq!(lengths(0..=70), every(0..=70));
            assert_eq!(lengths(5..40), every(5..=39));
            assert_eq!(lengths(0..2), every(0..=1));
        }
        assert!(lengths(3..3).is_empty());
        assert_eq!(lengths(4..=4), [4]);
        assert_eq!(or_miri(3000, 20), if cfg!(miri) { 20 } else { 3000 });
    }
}
