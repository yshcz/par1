//! Borrowed row-level bitmasks shared across decoding, encoding, and filtering.
//!
//! Within `par1-ir`, [`Mask`] is the common read-only view for passing either
//! nullability (which rows hold values) or row selection (which rows survived a
//! filter) into kernels and codec pipelines without tying them to how the
//! buffer is owned. Owned counterparts live in [`crate::Bitmap`]
//! (general-purpose bit windows such as filter outputs) and [`crate::Validity`]
//! (normalized column null bitmaps).
//!
//! A [`Mask`] is a bounds-checked `Copy` window over LSB-first bytes with a bit
//! offset, row count, and an optional cached valid-row count supplied via
//! [`Mask::with_valid`] when the caller already computed it.

use crate::bit::{BitChunks, BitSliceIterator, Runs, count_set_bits, select_nth_set};
use crate::error::{IrError, Result};

/// A window of a validity bitmap.
///
/// Bits are LSB-first: row `index` of the mask is bit `offset + index` of
/// [`Self::bytes`]. Every row of the window is inside the bitmap; the bits
/// outside it are not part of the mask.
#[derive(Debug, Clone, Copy)]
pub struct Mask<'a> {
    bits: &'a [u8],
    offset: usize,
    len: usize,
    valid: Option<usize>,
}

impl<'a> Mask<'a> {
    /// The `len` rows of `bits` from bit `offset` on, without a known valid
    /// count.
    #[inline]
    pub fn try_new(bits: &'a [u8], offset: usize, len: usize) -> Result<Self> {
        let available = bits.len().saturating_mul(8);
        match offset.checked_add(len) {
            Some(end) if end <= available => Ok(Self {
                bits,
                offset,
                len,
                valid: None,
            }),
            _ => Err(IrError::bit_range("mask", offset, len, available)),
        }
    }

    /// As [`Self::try_new`], with `valid` rows of the window known to be valid.
    /// The count is not recomputed; passing a count that disagrees with the
    /// bitmap cannot cause UB, but may produce wrong counts or skipped runs and
    /// may panic in kernels that expect an exact count.
    #[inline]
    pub fn with_valid(bits: &'a [u8], offset: usize, len: usize, valid: usize) -> Result<Self> {
        let mask = Self::try_new(bits, offset, len)?;
        if valid > len {
            return Err(IrError::count("mask valid rows", valid, len));
        }
        Ok(Self {
            valid: Some(valid),
            ..mask
        })
    }

    /// The `len` rows of this mask from row `start` on.
    ///
    /// A full window preserves the mask's known valid count. A strict
    /// subwindow has no known count unless supplied through
    /// [`Self::window_with_valid`].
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
                valid: None,
            }),
            _ => Err(IrError::window(start, len, self.len)),
        }
    }

    /// As [`Self::window`], with `valid` rows of the window known to be
    /// valid. Like [`Self::with_valid`], the count is not recomputed; a
    /// mismatch cannot cause UB, but may yield wrong results or a panic.
    #[inline]
    pub fn window_with_valid(&self, start: usize, len: usize, valid: usize) -> Result<Self> {
        let mask = self.window(start, len)?;
        if valid > len {
            return Err(IrError::count("mask valid rows", valid, len));
        }
        Ok(Self {
            valid: Some(valid),
            ..mask
        })
    }

    /// The number of valid rows, computed from the bitmap when the caller did
    /// not know it.
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> usize {
        match self.valid {
            Some(valid) => valid,
            None => count_set_bits(self.bits, self.offset, self.len),
        }
    }

    /// The number of null rows.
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

    /// Whether the mask has no rows.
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

    /// The whole bitmap.
    #[inline]
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bits
    }

    /// The valid count the caller gave, if any.
    #[inline]
    #[must_use]
    pub const fn known_valid_count(&self) -> Option<usize> {
        self.valid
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
/// A `None` mask selects every row. `len` is at most the length of the mask;
/// a larger one panics.
#[must_use]
pub fn valid_runs(mask: Option<Mask<'_>>, len: usize) -> Runs<'_> {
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
#[must_use]
pub fn prefix_with_values(mask: Option<Mask<'_>>, len: usize, max_values: usize) -> (usize, usize) {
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

/// Position of the `k`th row start after `from`, or `rep.len()` if there
/// are fewer. Level `from` starts the first row skipped; `k == 0` returns
/// `from` unchanged.
pub fn skip_rows(rep: &[u8], from: usize, k: usize) -> usize {
    if k == 0 {
        return from;
    }
    const BLOCK: usize = 256;
    let start = from.saturating_add(1).min(rep.len());
    let (blocks, tail) = rep[start..].as_chunks::<BLOCK>();
    let (mut pos, mut left) = (start, k - 1);
    for block in blocks {
        let zeros = block
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| count_zero_bytes(u64::from_ne_bytes(*word)))
            .sum::<usize>();
        if zeros > left {
            return pos + find_zero(block, left).expect("counted row starts");
        }
        pos += BLOCK;
        left -= zeros;
    }
    find_zero(tail, left).map_or(rep.len(), |index| pos + index)
}

// Adding 0x7f to the low seven bits of each byte sets its high bit iff
// those low bits are nonzero, without any carry into the next byte. OR
// with the original word to account for bytes that already had bit 7 set.
#[inline]
fn count_zero_bytes(word: u64) -> usize {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let nonzero = ((word & LOW) + LOW) | word;
    ((!nonzero) & !LOW).count_ones() as usize
}

/// Finds the zero byte with the given zero-based rank in a block.
fn find_zero(block: &[u8], rank: usize) -> Option<usize> {
    block
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v == 0)
        .nth(rank)
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    fn bits_of(mask: Mask<'_>) -> Vec<bool> {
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
        assert!(Mask::try_new(&bits, 0, 16).is_ok());
        assert!(Mask::try_new(&bits, 16, 0).is_ok());
        assert!(Mask::try_new(&bits, 16, 1).is_err());
        assert!(Mask::try_new(&bits, usize::MAX, 1).is_err());
        assert!(Mask::try_new(&bits, 0, 17).is_err());
        assert!(Mask::with_valid(&bits, 0, 8, 9).is_err());
        assert!(Mask::with_valid(&bits, 0, 8, 8).is_ok());
        assert!(Mask::try_new(&[], 0, 0).is_ok());
    }

    #[test]
    fn windows_validate_logical_bounds() {
        let bits = [0b1010_1010u8; 3];
        let mask = Mask::try_new(&bits, 2, 20).unwrap();
        assert!(mask.known_valid_count().is_none());
        let window = mask.window(3, 10).unwrap();
        assert_eq!(window.offset(), 5);
        assert_eq!(window.len(), 10);
        assert!(window.known_valid_count().is_none());
        assert_eq!(window.is_valid(0), crate::bit::get_bit(&bits, 5));
        assert!(mask.window(20, 0).is_ok());
        assert!(mask.window(20, 1).is_err());
        assert!(mask.window(21, 0).is_err());
        assert!(mask.window(usize::MAX, 1).is_err());
        assert!(mask.window_with_valid(0, 5, 6).is_err());
        assert_eq!(mask.window_with_valid(0, 5, 3).unwrap().valid_count(), 3);
    }

    #[test]
    fn only_the_full_window_preserves_the_known_count() {
        let mask = Mask::with_valid(&[0b0001_0100], 2, 4, 2).unwrap();
        assert_eq!(mask.window(0, 4).unwrap().known_valid_count(), Some(2));
        for (start, len) in [(0, 3), (1, 3), (4, 0)] {
            assert_eq!(mask.window(start, len).unwrap().known_valid_count(), None);
        }
        assert_eq!(
            mask.window_with_valid(1, 3, 1).unwrap().known_valid_count(),
            Some(1)
        );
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
            let mask = Mask::try_new(&bytes, offset, len).unwrap();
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
            assert_eq!(
                window.valid_count(),
                window_bits.iter().filter(|&&b| b).count()
            );
            assert_eq!(
                valid_runs(Some(window), window_len).collect::<Vec<_>>(),
                reference_runs(&window_bits)
            );
            assert_eq!(
                valid_runs(None, window_len).collect::<Vec<_>>(),
                reference_runs(&vec![true; window_len])
            );
            assert_eq!(valid_runs(None, 0).next(), None);

            // A known count is used exactly as given
            if window_len > 0 {
                let window_valid = window_bits.iter().filter(|&&b| b).count();
                let known =
                    Mask::with_valid(bytes.as_slice(), offset + start, window_len, window_valid)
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
            let mask = Mask::try_new(&bytes, offset, rows).unwrap();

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
        let mask = Mask::try_new(&[], 0, 0).unwrap();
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
                let mask = Mask::try_new(&bytes, offset, len).unwrap();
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

    #[test]
    fn skips_rows_from_nonzero_positions() {
        let rep = [0, 1, 0, 0, 1, 0];
        assert_eq!(skip_rows(&rep, 2, 0), 2);
        assert_eq!(skip_rows(&rep, 2, 1), 3);
        assert_eq!(skip_rows(&rep, 2, 2), 5);
        assert_eq!(skip_rows(&rep, 2, 3), 6);
        assert_eq!(skip_rows(&rep, 6, 1), 6);
    }

    #[test]
    fn zero_byte_count_handles_every_adjacent_byte_pair() {
        // Subtracting a repeated 0x01 can wrongly flag a 0x01 next to a
        // zero, so exercise every pair inside a word, not just the ends.
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                let word = [0xff, a, b, 1, 0, 1, 0x80, 0x7f];
                let zeros = 1 + usize::from(a == 0) + usize::from(b == 0);
                assert_eq!(count_zero_bytes(u64::from_ne_bytes(word)), zeros);
            }
        }
    }

    #[test]
    fn block_row_skips_match_the_scalar_model() {
        for len in [0usize, 1, 7, 8, 9, 255, 256, 257, 258, 511, 512, 513, 1025] {
            for pattern in 0..5 {
                let rep: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0,
                        1 => 1,
                        2 => (i % 2 != 0).into(),
                        3 => (i % 263 != 0).into(),
                        _ => {
                            if i % 7 < 3 {
                                0
                            } else {
                                u8::MAX
                            }
                        }
                    })
                    .collect();
                for from in (0..=10).chain(250..=262).chain(505..=519).chain([
                    len.saturating_sub(1),
                    len,
                    len + 1,
                    usize::MAX,
                ]) {
                    let starts: Vec<_> = rep
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &level)| (i > from && level == 0).then_some(i))
                        .collect();
                    for k in (0..=starts.len() + 2).chain([usize::MAX]) {
                        let expected = if k == 0 {
                            from
                        } else {
                            starts.get(k - 1).copied().unwrap_or(len)
                        };
                        assert_eq!(
                            skip_rows(&rep, from, k),
                            expected,
                            "len={len}, pattern={pattern}, from={from}, k={k}"
                        );
                    }
                }
            }
        }
    }
}
