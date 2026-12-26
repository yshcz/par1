//! Shared Miri sizing and fast PRNG helpers for integration tests.

/// `native`, or `miri` under Miri, which interprets code two to three orders
/// of magnitude slower: tests keep every unsafe path and boundary while using
/// fewer rounds and smaller inputs.
pub(crate) fn or_miri<T>(native: T, miri: T) -> T {
    if cfg!(miri) { miri } else { native }
}

// Match `src/test_sizes.rs`: `rand::rngs::StdRng` natively, and `SplitMix64`
// under Miri so drawing inputs does not dominate interpretation time.
#[cfg(miri)]
pub(crate) use SplitMix64 as StdRng;
#[cfg(not(miri))]
pub(crate) use rand::rngs::StdRng;

/// SplitMix64 (Steele, Lea and Flood), used under Miri to avoid interpreting
/// ChaCha12 rounds for every generated test input.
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
impl rand::SeedableRng for SplitMix64 {
    type Seed = [u8; 8];

    fn from_seed(seed: [u8; 8]) -> Self {
        Self(u64::from_le_bytes(seed))
    }

    fn seed_from_u64(state: u64) -> Self {
        Self(state)
    }
}
