//! Power-of-two bucket slice views shared by dictionary hash tables.

/// Non-empty power-of-two bucket slice indexed by the top bits of a
/// `KEY_BITS`-wide hash or tag (`32` or `64`).
#[derive(Clone, Copy)]
pub(super) struct Pow2Table<'a, B, const KEY_BITS: u32> {
    buckets: &'a [B],
    shift: u32,
}

impl<'a, B, const KEY_BITS: u32> Pow2Table<'a, B, KEY_BITS> {
    /// Creates a view indexed by the top `bits` of a `KEY_BITS`-bit key after
    /// verifying `buckets.len() == 1 << bits`.
    #[inline(always)]
    pub(super) fn new(buckets: &'a [B], bits: u32, min_bits: u32, max_bits: u32) -> Self {
        assert!(
            min_bits >= 1
                && max_bits < KEY_BITS
                && max_bits < usize::BITS
                && (min_bits..=max_bits).contains(&bits)
                && buckets.len() == 1usize << bits
        );
        Self {
            buckets,
            shift: KEY_BITS - bits,
        }
    }
}

impl<'a, B> Pow2Table<'a, B, 64> {
    /// Bucket addressed by the top bits of `hash`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked bucket index within verified power-of-two length"
    )]
    pub(super) fn get_u64(self, hash: u64) -> &'a B {
        // SAFETY: [invariant] `1 <= 64 - self.shift < usize::BITS` and
        // `self.buckets.len() == 1usize << (64 - self.shift)`, so
        // `(hash >> self.shift) as usize < self.buckets.len()`.
        unsafe { self.buckets.get_unchecked((hash >> self.shift) as usize) }
    }
}

impl<'a, B> Pow2Table<'a, B, 32> {
    /// Bucket addressed by the top bits of `tag`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked bucket index within verified power-of-two length"
    )]
    pub(super) fn get_u32(self, tag: u32) -> &'a B {
        // SAFETY: [invariant] `1 <= 32 - self.shift < usize::BITS` and
        // `self.buckets.len() == 1usize << (32 - self.shift)`, so
        // `(tag >> self.shift) as usize < self.buckets.len()`.
        unsafe { self.buckets.get_unchecked((tag >> self.shift) as usize) }
    }
}

#[cfg(test)]
mod tests {
    use super::Pow2Table;

    #[test]
    fn pow2_table_indexes_top_bits_for_u32_and_u64() {
        let buckets: Vec<u32> = (0..16).collect();
        let t64 = Pow2Table::<_, 64>::new(&buckets, 4, 1, 16);
        assert_eq!(*t64.get_u64(0), 0);
        assert_eq!(*t64.get_u64(u64::MAX), 15);
        assert_eq!(*t64.get_u64(0xA000_0000_0000_0000), 10);

        let t32 = Pow2Table::<_, 32>::new(&buckets, 4, 1, 16);
        assert_eq!(*t32.get_u32(0), 0);
        assert_eq!(*t32.get_u32(u32::MAX), 15);
        assert_eq!(*t32.get_u32(0x7000_0000), 7);
    }
}
