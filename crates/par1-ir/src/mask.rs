//! A borrowed validity mask with optional known counts.
//!
//! [`Mask`] is a `Copy` window over a bitmap: a byte slice, a bit
//! offset, and a row count. It checks its bounds on construction and
//! counts the set bits on demand. A caller that knows the count can
//! give it to [`Mask::with_valid`] to avoid scanning the bitmap.

use crate::bit::{BitSliceIterator, Runs, count_set_bits};
use crate::error::{IrError, Result};

pub use crate::levels::skip_rows;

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
    pub fn new(bits: &'a [u8], offset: usize, len: usize) -> Result<Self> {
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

    /// As [`Self::new`], with `valid` rows of the window known to be valid.
    /// The count must match the bitmap and is not recomputed.
    #[inline]
    pub fn with_valid(bits: &'a [u8], offset: usize, len: usize, valid: usize) -> Result<Self> {
        let mask = Self::new(bits, offset, len)?;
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
    /// valid.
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

/// The valid count of the first `len` rows of `mask`.
fn valid_in(mask: &Mask<'_>, len: usize) -> usize {
    if len == mask.len() {
        mask.valid_count()
    } else {
        count_set_bits(mask.bytes(), mask.offset(), len)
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
    let valid = valid_in(&mask, len);
    if valid <= max_values {
        return (len, valid);
    }

    let mut taken = 0;
    for (start, end) in BitSliceIterator::new(mask.bytes(), mask.offset(), len) {
        let run = end - start;
        if taken + run > max_values {
            return (start + (max_values - taken), max_values);
        }
        taken += run;
    }

    // Not reached: the runs hold `valid > max_values` values
    (len, taken)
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
        assert!(Mask::new(&bits, 0, 16).is_ok());
        assert!(Mask::new(&bits, 16, 0).is_ok());
        assert!(Mask::new(&bits, 16, 1).is_err());
        assert!(Mask::new(&bits, usize::MAX, 1).is_err());
        assert!(Mask::new(&bits, 0, 17).is_err());
        assert!(Mask::with_valid(&bits, 0, 8, 9).is_err());
        assert!(Mask::with_valid(&bits, 0, 8, 8).is_ok());
        assert!(Mask::new(&[], 0, 0).is_ok());
    }

    #[test]
    fn windows_validate_logical_bounds() {
        let bits = [0b1010_1010u8; 3];
        let mask = Mask::new(&bits, 2, 20).unwrap();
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
            let mask = Mask::new(&bytes, offset, len).unwrap();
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
            let mask = Mask::new(&bytes, offset, rows).unwrap();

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
        let mask = Mask::new(&[], 0, 0).unwrap();
        assert!(mask.is_empty());
        assert_eq!(mask.null_count(), 0);
        assert_eq!(mask.valid_runs().next(), None);
        assert_eq!(prefix_with_values(Some(mask), 0, 0), (0, 0));
        assert_eq!(mask.chunks().count_ones(), 0);
    }
}
