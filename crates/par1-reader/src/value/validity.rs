//! Batch and page-slot validity helpers reusing tracked valid/null counts to
//! avoid rescanning packed bitmaps on targets without baseline hardware
//! `popcnt`.

use std::ops::Range;

use par1_format::errors::Result;
use par1_ir::bit::WordMask;
use par1_ir::buffer::ColumnPool;
use par1_ir::{BitBuilder, BitSlice, Validity};
use par1_kernel::bitpack::low_bits;

use crate::selection::MaskSlice;

enum LazyValidityState {
    AllValid { len: usize, spare: Option<Vec<u8>> },
    Mixed { bits: BitBuilder },
}

impl Default for LazyValidityState {
    #[inline]
    fn default() -> Self {
        Self::AllValid {
            len: 0,
            spare: None,
        }
    }
}

/// Validity accumulator that stays allocation-free while every recorded slot is
/// valid and materializes a packed bitmap only once a null arrives.
#[derive(Default)]
pub(crate) struct LazyValidity(LazyValidityState);

impl LazyValidity {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            LazyValidityState::AllValid { len, .. } => *len,
            LazyValidityState::Mixed { bits } => bits.len(),
        }
    }

    #[inline]
    pub(crate) fn clear_reuse(&mut self) {
        let spare = match std::mem::take(&mut self.0) {
            LazyValidityState::AllValid { spare, .. } => spare,
            LazyValidityState::Mixed { mut bits } => {
                bits.clear();
                let (buf, _) = bits.finish();
                (buf.capacity() > 0).then_some(buf)
            }
        };
        self.0 = LazyValidityState::AllValid { len: 0, spare };
    }

    #[inline]
    pub(crate) fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        if let LazyValidityState::AllValid { spare, .. } = &mut self.0
            && spare.is_none()
        {
            let buf = pool.take_validity();
            if buf.capacity() > 0 {
                *spare = Some(buf);
            }
        }
    }

    #[inline]
    pub(crate) fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        if let LazyValidityState::AllValid { spare, .. } = &mut self.0
            && let Some(buf) = spare.take()
        {
            let _ = pool.put_validity(buf);
        }
    }

    fn materialize(&mut self, capacity_hint: usize) -> &mut BitBuilder {
        if let LazyValidityState::AllValid { len, spare } = &mut self.0 {
            let len = *len;
            let need = capacity_hint.max(len);
            let mut bits = match spare.take() {
                Some(buf) => {
                    let mut b = BitBuilder::from_vec(buf);
                    if need > 0 {
                        b.try_reserve(need).expect("cannot allocate bitmap");
                    }
                    b
                }
                None => BitBuilder::new(need),
            };
            bits.append_n(len, true);
            self.0 = LazyValidityState::Mixed { bits };
        }
        match &mut self.0 {
            LazyValidityState::Mixed { bits } => bits,
            LazyValidityState::AllValid { .. } => unreachable!(),
        }
    }

    #[inline]
    pub(crate) fn push_valid_n(&mut self, n: usize) {
        match &mut self.0 {
            LazyValidityState::AllValid { len, .. } => *len += n,
            LazyValidityState::Mixed { bits } => {
                if n > 0 {
                    bits.append_n(n, true);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn push_null_n(&mut self, n: usize, capacity_hint: usize) {
        if n == 0 {
            return;
        }
        self.materialize(capacity_hint).append_n(n, false);
    }

    #[inline]
    pub(crate) fn append_word(&mut self, word: u64, width: usize, capacity_hint: usize) {
        if width == 0 {
            return;
        }
        let masked = word & low_bits(width as u32);
        let ones = masked.count_ones() as usize;
        if ones == width {
            self.push_valid_n(width);
        } else if ones == 0 {
            self.push_null_n(width, capacity_hint);
        } else {
            self.materialize(capacity_hint).append_word(masked, width);
        }
    }

    /// Appends the validity bits of `mask`, preserving tracked verified bit
    /// counts without rescanning when `mask` already carries one.
    #[inline]
    pub(crate) fn append_mask(&mut self, mask: BitSlice<'_>, capacity_hint: usize) {
        let rows = mask.len();
        if rows == 0 {
            return;
        }
        let mask = mask.verify();
        let valid = mask.valid_count();
        if valid == rows {
            self.push_valid_n(rows);
            return;
        }
        if valid == 0 {
            self.push_null_n(rows, capacity_hint);
            return;
        }
        self.materialize(capacity_hint).append_mask(mask);
    }

    #[inline]
    pub(crate) fn as_mixed_mask(&self) -> Option<BitSlice<'_>> {
        match &self.0 {
            LazyValidityState::AllValid { .. } => None,
            LazyValidityState::Mixed { bits } => Some(bits.as_mask()),
        }
    }

    #[inline]
    pub(crate) fn reserve_if_mixed(&mut self, n: usize) -> Result<()> {
        match &mut self.0 {
            LazyValidityState::AllValid { .. } => Ok(()),
            LazyValidityState::Mixed { bits } => Ok(bits.try_reserve(n)?),
        }
    }

    #[inline]
    pub(crate) fn take_ir(&mut self) -> (usize, Option<Validity>) {
        match std::mem::take(&mut self.0) {
            LazyValidityState::AllValid { len, spare } => {
                self.0 = LazyValidityState::AllValid { len: 0, spare };
                (len, None)
            }
            LazyValidityState::Mixed { bits } => {
                let len = bits.len();
                debug_assert!(bits.known_ones().is_some());
                (len, bits.finish_validity())
            }
        }
    }
}

/// The validity of some slots of a page, carrying a verified [`BitSlice`]
/// whose bit `i` is slot `i`.
#[derive(Clone, Copy)]
pub(crate) struct Slots<'a> {
    mask: BitSlice<'a>,
}

impl<'a> Slots<'a> {
    /// Wraps a slot validity slice, verifying its set-bit count in O(1) when
    /// already tracked or once otherwise.
    #[inline(always)]
    pub(crate) fn new(mask: BitSlice<'a>) -> Self {
        Self {
            mask: mask.verify(),
        }
    }

    #[inline(always)]
    pub(crate) fn mask(&self) -> BitSlice<'a> {
        self.mask
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.mask.len()
    }

    #[inline(always)]
    pub(crate) fn valid(&self) -> usize {
        self.mask.valid_count()
    }

    /// The validity of the first `rows` slots.
    #[inline]
    pub(crate) fn validity(&self, rows: usize) -> Result<BitSlice<'a>> {
        Ok(self.mask.window(0, rows.min(self.mask.len()))?)
    }

    /// The number of slots before the slot of valid value `t`, that is the
    /// slots that hold the first `t` valid values and the nulls after them:
    /// `len` when there are at most `t` valid slots.
    #[inline]
    pub(crate) fn rows_for(&self, t: usize) -> usize {
        rows_for(self.mask, t)
    }
}

/// [`Slots::rows_for`].
fn rows_for(mask: BitSlice<'_>, t: usize) -> usize {
    let len = mask.len();
    let chunks = mask.bit_chunks();
    let words = chunks
        .iter()
        .chain(std::iter::once(chunks.remainder_bits()));
    let mut left = t;
    for (w, word) in words.enumerate() {
        let ones = word.count_ones() as usize;
        if ones > left {
            let mut m = word;
            for _ in 0..left {
                m &= m - 1;
            }
            return (64 * w + m.trailing_zeros() as usize).min(len);
        }
        left -= ones;
    }
    len
}

/// Builds the tightened [`WordMask`] enclosing every set bit of `vals` and
/// reuses its cached popcount so selective decoders do not rescan words on
/// targets without baseline hardware `popcnt`.
#[inline]
pub(super) fn selected_word_mask<'a>(
    vals: &MaskSlice<'a>,
) -> Result<Option<(Range<usize>, WordMask<'a>)>> {
    let Some(bounds) = vals.selected_bounds() else {
        return Ok(None);
    };
    let mask = WordMask::try_new(vals.words(), vals.bit_offset() + bounds.start, bounds.len())?;
    // SAFETY: [invariant] `MaskSlice::selected_bounds` encloses every set bit
    // of `vals`, so `bounds` carries exact popcount `vals.selected()`.
    #[expect(
        unsafe_code,
        reason = "reuses MaskSlice cached popcount to avoid rescanning sparse selection masks"
    )]
    let mask = unsafe { mask.with_valid_unchecked(vals.selected()) };
    Ok(Some((bounds, mask)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_for_counts_slots_before_a_valid_value() {
        // Slots: 0 valid, 1 null, 2 null, 3 valid, 4 valid, 5 null
        let bits = [0b0001_1001u8];
        let mask = BitSlice::try_new(&bits, 0, 6).unwrap();
        assert_eq!(rows_for(mask, 0), 0);
        assert_eq!(rows_for(mask, 1), 3);
        assert_eq!(rows_for(mask, 2), 4);
        assert_eq!(rows_for(mask, 3), 6);
        assert_eq!(rows_for(mask, 9), 6);

        let mut wide = vec![0u8; 40];
        wide[20] = 0b100;
        wide[33] = 1;
        let wide_mask = BitSlice::try_new(&wide, 0, 320).unwrap();
        assert_eq!(rows_for(wide_mask, 0), 162);
        assert_eq!(rows_for(wide_mask, 1), 264);
        assert_eq!(rows_for(wide_mask, 2), 320);
    }
}
