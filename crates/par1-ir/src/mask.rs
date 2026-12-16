//! Borrowed row-level bitmasks shared across decoding, encoding, and filtering.
//!
//! Within `par1-ir`, [`BitSlice`] is the canonical read-only view for passing
//! either nullability (which rows hold values) or row selection (which rows
//! survived a filter) into kernels and codec pipelines without tying them to
//! how the buffer is owned. Owned counterparts live in [`crate::BitBuf`]
//! (general-purpose bit windows such as filter outputs) and [`crate::Validity`]
//! (normalized column null bitmaps).
//!
//! A [`BitSlice`] is a bounds-checked `Copy` window over LSB-first bytes with a
//! bit offset, row count, and a [`BitCount`] that is guaranteed to equal the
//! exact set-bit popcount whenever verified.

pub use crate::bit::BitCount;
use crate::bit::{BitChunks, BitSliceIterator, Runs, count_set_bits, select_nth_set};
use crate::error::{IrError, Result};

/// A borrowed LSB-first window of a packed bitmap with a sound optional set-bit
/// count.
///
/// Row `index` of the slice is bit `offset + index` of [`Self::bytes`]. Every
/// row lies within the backing slice, and whenever [`Self::known_valid_count`]
/// returns `Some(n)`, `n` equals the exact number of set bits in the window.
#[derive(Debug, Clone, Copy)]
pub struct BitSlice<'a> {
    bits: &'a [u8],
    offset: usize,
    len: usize,
    count: BitCount,
}

impl<'a> BitSlice<'a> {
    /// Borrows `len` bits of `bits` starting at bit `offset` without counting
    /// set bits (empty windows carry a verified count of `0`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if `offset + len` overflows or
    /// exceeds `bits.len() * 8`.
    #[inline]
    pub fn try_new(bits: &'a [u8], offset: usize, len: usize) -> Result<Self> {
        let available = bits.len().saturating_mul(8);
        match offset.checked_add(len) {
            Some(end) if end <= available => Ok(Self {
                bits,
                offset,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(IrError::bit_range("mask", offset, len, available)),
        }
    }

    /// Borrows `len` bits of `bits` starting at bit `offset`, attaching `count`
    /// without recounting in release builds.
    ///
    /// # Safety
    ///
    /// If `count.verified()` is `Some(valid)`, `valid` must equal the exact
    /// number of set (`1`) bits in `offset..offset + len` of `bits`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if the range exceeds `bits`, or
    /// [`crate::IrErrorKind::Count`] if a verified count exceeds `len`.
    #[inline]
    pub unsafe fn with_count(
        bits: &'a [u8],
        offset: usize,
        len: usize,
        count: BitCount,
    ) -> Result<Self> {
        let slice = Self::try_new(bits, offset, len)?;
        if let Some(valid) = count.verified() {
            if valid > len {
                return Err(IrError::count("mask valid rows", valid, len));
            }
            debug_assert_eq!(
                count_set_bits(bits, offset, len),
                valid,
                "verified BitSlice count did not match bitmap"
            );
            return Ok(Self { count, ..slice });
        }
        Ok(slice)
    }

    /// Shorthand for [`Self::with_count`] with [`BitCount::assume_verified`].
    ///
    /// # Safety
    ///
    /// `valid` must equal the exact number of set (`1`) bits in
    /// `offset..offset + len` of `bits`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::BitRange`] if the range exceeds `bits`, or
    /// [`crate::IrErrorKind::Count`] if `valid > len`.
    #[inline]
    pub unsafe fn with_valid_unchecked(
        bits: &'a [u8],
        offset: usize,
        len: usize,
        valid: usize,
    ) -> Result<Self> {
        // SAFETY: caller guarantees `valid` matches `bits[offset..offset + len]`.
        unsafe { Self::with_count(bits, offset, len, BitCount::assume_verified(valid)) }
    }

    #[inline]
    pub(crate) fn from_checked(bits: &'a [u8], offset: usize, len: usize, count: BitCount) -> Self {
        debug_assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= bits.len().saturating_mul(8))
        );
        if let Some(valid) = count.verified() {
            debug_assert_eq!(count_set_bits(bits, offset, len), valid);
        }
        Self {
            bits,
            offset,
            len,
            count,
        }
    }

    /// Ensures the cached set-bit count is verified, returning `self` unchanged
    /// in O(1) when already verified or popcounting the window once otherwise.
    #[inline]
    #[must_use]
    pub fn verify(self) -> Self {
        if self.count.is_verified() {
            return self;
        }
        let valid = count_set_bits(self.bits, self.offset, self.len);
        Self {
            count: BitCount::new_verified(valid),
            ..self
        }
    }

    /// The `len` rows of this slice from row `start` on.
    ///
    /// A full window preserves the slice's verified count and an empty window
    /// yields a verified count of `0`. Strict non-empty subwindows clear the
    /// cached count to unknown.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `start + len` overflows or
    /// exceeds `self.len()`.
    #[inline]
    pub fn window(&self, start: usize, len: usize) -> Result<Self> {
        if start == 0 && len == self.len {
            return Ok(*self);
        }
        match start.checked_add(len) {
            Some(end) if end <= self.len => Ok(Self {
                bits: self.bits,
                offset: self.offset + start,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(IrError::window(start, len, self.len)),
        }
    }

    /// As [`Self::window`], attaching a caller-verified valid-row count without
    /// recounting in release builds.
    ///
    /// # Safety
    ///
    /// `valid` must equal the exact number of set (`1`) bits in row range
    /// `start..start + len` of `self`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Window`] if `start + len` exceeds
    /// `self.len()`, or [`crate::IrErrorKind::Count`] if `valid > len`.
    #[inline]
    pub unsafe fn window_with_valid_unchecked(
        &self,
        start: usize,
        len: usize,
        valid: usize,
    ) -> Result<Self> {
        let slice = self.window(start, len)?;
        if valid > len {
            return Err(IrError::count("mask valid rows", valid, len));
        }
        debug_assert_eq!(
            count_set_bits(slice.bits, slice.offset, slice.len),
            valid,
            "verified BitSlice window count did not match bitmap"
        );
        // SAFETY: caller guarantees `valid` matches `self`'s window.
        let count = unsafe { BitCount::assume_verified(valid) };
        Ok(Self { count, ..slice })
    }

    /// The exact number of valid (set) rows, returning the verified cached
    /// count in O(1) or computing it from the bitmap when unknown.
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> usize {
        match self.count.verified() {
            Some(valid) => valid,
            None => count_set_bits(self.bits, self.offset, self.len),
        }
    }

    /// The exact number of null (cleared) rows.
    #[inline]
    #[must_use]
    pub fn null_count(&self) -> usize {
        self.len - self.valid_count()
    }

    /// The number of rows.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the slice has no rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bit of the bitmap that the first row uses.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// The backing byte slice.
    #[inline]
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bits
    }

    /// The cached [`BitCount`] attached to this slice.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> BitCount {
        self.count
    }

    /// The verified valid-row count if already cached.
    #[inline]
    #[must_use]
    pub const fn known_valid_count(&self) -> Option<usize> {
        self.count.verified()
    }

    /// Whether row `index` is valid, or `false` past the last row.
    #[inline]
    #[must_use]
    pub fn is_valid(&self, index: usize) -> bool {
        index < self.len && crate::bit::get_bit(self.bits, self.offset + index)
    }

    /// The bits of the window as 64-bit words with their padding.
    #[inline]
    #[must_use]
    pub fn chunks(&self) -> crate::bit::UnalignedBitChunk<'a> {
        crate::bit::UnalignedBitChunk::new(self.bits, self.offset, self.len)
    }

    /// The bits of the window as logical LSB-first 64-bit chunks plus remainder.
    #[inline]
    #[must_use]
    pub fn bit_chunks(&self) -> BitChunks<'a> {
        BitChunks::new(self.bits, self.offset, self.len)
    }

    /// The contiguous runs of valid rows.
    #[must_use]
    pub fn valid_runs(&self) -> Runs<'a> {
        match self.known_valid_count() {
            _ if self.is_empty() => Runs::All(None),
            Some(0) => Runs::All(None),
            Some(n) if n == self.len => Runs::All(Some((0, n))),
            _ => Runs::Some(BitSliceIterator::new(self.bits, self.offset, self.len)),
        }
    }
}

/// The runs of valid rows of `mask` for `len` rows.
///
/// A `None` mask selects every row.
///
/// # Panics
///
/// Panics if `mask` is `Some` and `len > mask.len()`.
#[must_use]
pub fn valid_runs(mask: Option<BitSlice<'_>>, len: usize) -> Runs<'_> {
    match mask {
        Some(mask) if len == mask.len() => mask.valid_runs(),
        Some(mask) => mask
            .window(0, len)
            .expect("invalid validity prefix")
            .valid_runs(),
        None => Runs::All((len > 0).then_some((0, len))),
    }
}

/// The longest prefix of `len` rows of `mask` with at most `max_values` valid
/// values, as `(rows, values)`.
///
/// It ends right before the first valid value past `max_values`, so it
/// includes the nulls in front of that value.
///
/// # Panics
///
/// Panics if `mask` is `Some` and `len > mask.len()`.
#[must_use]
pub fn prefix_with_values(
    mask: Option<BitSlice<'_>>,
    len: usize,
    max_values: usize,
) -> (usize, usize) {
    let Some(mask) = mask else {
        let rows = len.min(max_values);
        return (rows, rows);
    };

    assert!(len <= mask.len(), "invalid validity prefix");
    if len == mask.len()
        && let Some(valid) = mask.known_valid_count()
        && valid <= max_values
    {
        return (len, valid);
    }

    let chunks = BitChunks::new(mask.bytes(), mask.offset(), len);
    let mut rows = 0;
    let mut taken = 0;
    for (word, width) in chunks.iter_sized() {
        let ones = word.count_ones() as usize;
        if taken + ones > max_values {
            let rank = (max_values - taken) as u32;
            return (rows + select_nth_set(word, rank) as usize, max_values);
        }
        taken += ones;
        rows += width;
    }

    (len, taken)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    fn bits_of(mask: BitSlice<'_>) -> Vec<bool> {
        (0..mask.len()).map(|i| mask.is_valid(i)).collect()
    }

    fn reference_runs(bits: &[bool]) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut start = None;
        for (i, &bit) in bits.iter().enumerate() {
            match (bit, start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    runs.push((s, i));
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            runs.push((s, bits.len()));
        }
        runs
    }

    #[test]
    fn construction_validates_bounds() {
        let bits = [0xFFu8; 2];
        assert!(BitSlice::try_new(&bits, 0, 16).is_ok());
        assert_eq!(
            BitSlice::try_new(&bits, 16, 0).unwrap().known_valid_count(),
            Some(0)
        );
        assert!(BitSlice::try_new(&bits, 16, 1).is_err());
        assert!(BitSlice::try_new(&bits, usize::MAX, 1).is_err());
        assert!(BitSlice::try_new(&bits, 0, 17).is_err());
        // SAFETY: `9 > 8` is rejected before the count is trusted.
        assert!(unsafe { BitSlice::with_valid_unchecked(&bits, 0, 8, 9) }.is_err());
        // SAFETY: all 8 bits of `bits[0]` (`0xFF`) are set.
        assert!(unsafe { BitSlice::with_valid_unchecked(&bits, 0, 8, 8) }.is_ok());
        assert!(BitSlice::try_new(&[], 0, 0).is_ok());
    }

    #[test]
    fn bit_count_verify_and_window_semantics() {
        let bits = [0b1010_1010u8; 3];
        assert_eq!(BitCount::unknown().verified(), None);
        assert!(!BitCount::unknown().is_verified());

        let slice = BitSlice::try_new(&bits, 2, 20).unwrap();
        assert!(slice.known_valid_count().is_none());
        let verified = slice.verify();
        assert_eq!(verified.known_valid_count(), Some(10));
        assert_eq!(verified.verify().known_valid_count(), Some(10));
        assert_eq!(
            verified.window(0, 20).unwrap().known_valid_count(),
            Some(10)
        );
        assert_eq!(verified.window(20, 0).unwrap().known_valid_count(), Some(0));

        let window = verified.window(3, 10).unwrap();
        assert_eq!(window.offset(), 5);
        assert_eq!(window.len(), 10);
        assert!(window.known_valid_count().is_none());
        assert_eq!(window.is_valid(0), crate::bit::get_bit(&bits, 5));
        assert!(slice.window(20, 1).is_err());
        assert!(slice.window(21, 0).is_err());
        assert!(slice.window(usize::MAX, 1).is_err());
        // SAFETY: `6 > 5` is rejected before the count is stored.
        assert!(unsafe { slice.window_with_valid_unchecked(0, 5, 6) }.is_err());
        let expected_five = count_set_bits(&bits, 2, 5);
        // SAFETY: `expected_five` was just counted from `bits[2..7]`.
        let checked = unsafe { slice.window_with_valid_unchecked(0, 5, expected_five) }.unwrap();
        assert_eq!(checked.known_valid_count(), Some(expected_five));
    }

    #[test]
    fn valid_counts_and_runs_match_the_bits() {
        let mut rng = StdRng::seed_from_u64(31);
        for _ in 0..500 {
            let bytes_len = rng.random_range(0..24);
            let mut bytes = vec![0u8; bytes_len];
            for byte in &mut bytes {
                *byte = rng.random();
            }
            let offset = rng.random_range(0..=bytes_len * 8);
            let len = rng.random_range(0..=bytes_len * 8 - offset);
            let mask = BitSlice::try_new(&bytes, offset, len).unwrap();
            let bits = bits_of(mask);
            let valid = bits.iter().filter(|&&b| b).count();
            assert_eq!(mask.valid_count(), valid);
            assert_eq!(mask.null_count(), len - valid);
            assert_eq!(mask.valid_runs().collect::<Vec<_>>(), reference_runs(&bits));

            let start = rng.random_range(0..=len);
            let window_len = rng.random_range(0..=len - start);
            let window = mask.window(start, window_len).unwrap();
            let window_bits = bits_of(window);
            assert_eq!(window_bits, bits[start..start + window_len]);
            let window_valid = window_bits.iter().filter(|&&b| b).count();
            assert_eq!(window.valid_count(), window_valid);
            assert_eq!(
                valid_runs(Some(window), window_len).collect::<Vec<_>>(),
                reference_runs(&window_bits)
            );
            assert_eq!(
                valid_runs(None, window_len).collect::<Vec<_>>(),
                reference_runs(&vec![true; window_len])
            );
            assert_eq!(valid_runs(None, 0).next(), None);

            if window_len > 0 {
                // SAFETY: `window_valid` was counted directly from `window_bits`.
                let known = unsafe {
                    BitSlice::with_valid_unchecked(
                        bytes.as_slice(),
                        offset + start,
                        window_len,
                        window_valid,
                    )
                }
                .unwrap();
                assert_eq!(known.valid_count(), window_valid);
                assert_eq!(known.known_valid_count(), Some(window_valid));
            }
        }
    }

    #[test]
    fn prefix_with_values_matches_a_reference() {
        let mut rng = StdRng::seed_from_u64(32);
        for _ in 0..3000 {
            let n: usize = rng.random_range(0..80);
            let density = [0.0, 0.3, 0.9, 1.0][rng.random_range(0..4)];
            let valid: Vec<bool> = (0..n).map(|_| !rng.random_bool(density)).collect();
            let mut bytes = vec![0u8; n.div_ceil(8)];
            for (i, &bit) in valid.iter().enumerate() {
                crate::bit::set_bit(&mut bytes, i, bit);
            }
            let offset = rng.random_range(0..=n);
            let rows = rng.random_range(0..=n - offset);
            let max_values = rng.random_range(0..50);
            let mask = BitSlice::try_new(&bytes, offset, rows).unwrap();

            let (mut r, mut v) = (0, 0);
            for &is_valid in &valid[offset..offset + rows] {
                if is_valid {
                    if v == max_values {
                        break;
                    }
                    v += 1;
                }
                r += 1;
            }
            assert_eq!(prefix_with_values(Some(mask), rows, max_values), (r, v));
            let all = rows.min(max_values);
            assert_eq!(prefix_with_values(None, rows, max_values), (all, all));
        }
    }

    #[test]
    fn empty_masks_have_no_runs() {
        let mask = BitSlice::try_new(&[], 0, 0).unwrap();
        assert!(mask.is_empty());
        assert_eq!(mask.null_count(), 0);
        assert_eq!(mask.valid_runs().next(), None);
        assert_eq!(prefix_with_values(Some(mask), 0, 0), (0, 0));
        assert_eq!(mask.chunks().count_ones(), 0);
        assert_eq!(mask.bit_chunks().count_ones(), 0);
        assert_eq!(mask.bit_chunks().iter_sized().next(), None);
    }

    #[test]
    fn bit_chunks_matches_unaligned_and_offset_windows() {
        let bytes = [0xD3u8; 25];
        for offset in [0usize, 1, 7, 63, 64, 65] {
            for len in [0usize, 1, 63, 64, 65, 128] {
                let mask = BitSlice::try_new(&bytes, offset, len).unwrap();
                let chunks = mask.bit_chunks();
                assert_eq!(chunks.count_ones(), mask.valid_count());
                let mut bit_idx = 0;
                for (word, width) in chunks.iter_sized() {
                    for b in 0..width {
                        assert_eq!((word >> b) & 1 != 0, mask.is_valid(bit_idx));
                        bit_idx += 1;
                    }
                }
                assert_eq!(bit_idx, len);
            }
        }
    }
}
