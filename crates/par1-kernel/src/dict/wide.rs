//! Open-addressing dictionary table ([`WideDictionary`]) for fixed-width byte
//! values longer than 16 bytes (such as `Decimal256` or wide
//! `FIXED_LEN_BYTE_ARRAY` columns).
//!
//! Unlike [`super::FixedDictionary`] (which stores `<= 16`-byte values inside
//! its buckets), [`WideDictionary`] stores only key indices in its hash slots
//! and compares candidates against a caller-owned contiguous PLAIN dictionary
//! page passed to [`WideDictionary::intern`]. Reset between column chunks with
//! [`WideDictionary::clear`].

use std::hash::BuildHasher;

use par1_format::errors::{ParquetError, Result};

use super::hash::fold;

const WIDE_MIN_BITS: u32 = 6;

/// Open-addressing table indexing fixed-width values longer than 16 bytes
/// stored contiguously in a caller-owned PLAIN dictionary `page`.
#[derive(Debug)]
pub struct WideDictionary {
    /// Key plus one per slot (`0` if empty); load factor stays at or below 0.5.
    slots: Vec<u32>,
    bits: u32,
    seed: u64,
    max_probe: usize,
}

impl Default for WideDictionary {
    fn default() -> Self {
        Self::new()
    }
}

impl WideDictionary {
    /// Creates an empty table with a randomized hash multiplier.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: vec![0; 1 << WIDE_MIN_BITS],
            bits: WIDE_MIN_BITS,
            seed: std::collections::hash_map::RandomState::new()
                .hash_one(0x5eed_u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                | 1,
            max_probe: 0,
        }
    }

    /// Longest linear-probe distance recorded since creation or the last
    /// [`Self::clear`] / table resize.
    #[inline]
    #[must_use]
    pub fn max_probe_len(&self) -> usize {
        self.max_probe
    }

    #[inline]
    fn hash(&self, v: &[u8]) -> u64 {
        let mut h = self.seed;
        let (words, rest) = v.as_chunks::<8>();

        for w in words {
            h = fold(h ^ u64::from_le_bytes(*w), 0x9e37_79b9_7f4a_7c15);
        }

        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        fold(h ^ u64::from_le_bytes(tail), 0xff51_afd7_ed55_8ccd)
    }

    fn home(&self, v: &[u8]) -> usize {
        (self.hash(v).wrapping_mul(self.seed) >> (64 - self.bits)) as usize
    }

    /// Doubles the slot table, reinserting every `width`-byte entry of `page`.
    fn grow(&mut self, page: &[u8], width: usize) -> Result<()> {
        if self.bits >= 31 {
            return Err(ParquetError::general(
                "too many distinct values for the dictionary",
            ));
        }

        self.bits += 1;
        self.slots.clear();
        self.slots.resize(1 << self.bits, 0);
        self.max_probe = 0;
        let mask = self.slots.len() - 1;

        for (k, v) in page.chunks_exact(width).enumerate() {
            let mut pos = self.home(v);
            let mut dist = 0;
            while self.slots[pos] != 0 {
                pos = (pos + 1) & mask;
                dist += 1;
            }

            self.slots[pos] = k as u32 + 1;
            self.max_probe = self.max_probe.max(dist);
        }

        Ok(())
    }

    /// Interns `width`-byte slices from `values` into `page`, appending one
    /// first-occurrence key per value to `keys`. On error `keys` is truncated
    /// back to its initial length.
    ///
    /// # Errors
    ///
    /// Returns an error if the dictionary would exceed `2^30` slots.
    pub fn intern(
        &mut self,
        values: &[u8],
        width: usize,
        page: &mut Vec<u8>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        let start = keys.len();

        for v in values.chunks_exact(width) {
            let len = page.len() / width;

            if 2 * (len + 1) > self.slots.len()
                && let Err(e) = self.grow(page, width)
            {
                keys.truncate(start);
                return Err(e);
            }

            let mask = self.slots.len() - 1;
            let mut pos = self.home(v);
            let mut dist = 0;
            let key = loop {
                match self.slots[pos] {
                    0 => {
                        self.slots[pos] = len as u32 + 1;
                        page.extend_from_slice(v);
                        self.max_probe = self.max_probe.max(dist);
                        break len as u32;
                    }
                    s => {
                        let k = (s - 1) as usize;
                        if &page[k * width..(k + 1) * width] == v {
                            break k as u32;
                        }
                    }
                }

                pos = (pos + 1) & mask;
                dist += 1;
            };

            keys.push(key);
        }

        Ok(())
    }

    /// Removes all indexed keys while retaining slot allocation.
    pub fn clear(&mut self) {
        self.slots.fill(0);
        self.max_probe = 0;
    }
}
