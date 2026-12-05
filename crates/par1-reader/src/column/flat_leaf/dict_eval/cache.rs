//! Cached per-dictionary predicate match bitset ([`DictFilterCache`]).

use std::sync::Arc;

use par1_ir::Bitmap;
use par1_ir::bit::BitChunks;

use super::DictFilterKey;

/// Pre-evaluated predicate result over every entry of a column chunk's
/// dictionary page.
#[derive(Debug, Clone)]
pub(super) struct DictFilterCache {
    /// Packed 64-bit bitset of matching dictionary entry indices.
    pub(super) mask: Vec<u64>,
    /// Number of dictionary entries matching the predicate.
    pub(super) match_count: usize,
    /// The sole matching dictionary index when `match_count == 1`.
    pub(super) single_hit: Option<u32>,
    /// Whether a NULL value satisfies the predicate.
    pub(super) null_matches: bool,
    /// Number of entries in the dictionary page.
    pub(super) dict_len: usize,
}

impl DictFilterCache {
    /// Bytes charged for one logical cache entry, including the key and Arc,
    /// the Arc allocation (value and two reference counts), and mask words.
    pub(super) fn entry_bytes(dict_len: usize) -> usize {
        size_of::<(DictFilterKey, Arc<Self>)>()
            .saturating_add(size_of::<Self>() + 2 * size_of::<usize>())
            .saturating_add(dict_len.div_ceil(64) * size_of::<u64>())
    }

    /// Builds a [`DictFilterCache`] from a per-entry predicate bitmap.
    pub(super) fn from_mask(buf: &Bitmap, null_matches: bool) -> Self {
        let dict_len = buf.len();
        let mut mask = vec![0u64; dict_len.div_ceil(64)];
        let mut match_count = 0usize;
        let mut single_hit: Option<u32> = None;

        let window = buf.mask();
        let chunks = BitChunks::new(window.bytes(), window.offset(), window.len());
        for (word_idx, (slot, word)) in mask.iter_mut().zip(chunks.iter_padded()).enumerate() {
            *slot = word;
            let ones = word.count_ones() as usize;
            if ones > 0 {
                if match_count == 0 && ones == 1 {
                    single_hit = u32::try_from(word_idx * 64 + word.trailing_zeros() as usize).ok();
                } else {
                    single_hit = None;
                }
                match_count += ones;
            }
        }
        if match_count != 1 {
            single_hit = None;
        }
        Self {
            mask,
            match_count,
            single_hit,
            null_matches,
            dict_len,
        }
    }

    /// Returns whether dictionary entry `idx` (`idx < dict_len`) matched.
    #[inline(always)]
    pub(super) fn matches_key(&self, idx: u32) -> bool {
        let i = idx as usize;
        (self.mask[i / 64] >> (i % 64)) & 1 != 0
    }
}
