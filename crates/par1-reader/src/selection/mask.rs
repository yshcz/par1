//! Zero-allocation bit-sliced mask views ([`MaskSlice`]) and run iterators
//! ([`MaskSliceRuns`]) over packed 64-bit selection words.

use std::ops::Range;

#[cfg(target_endian = "little")]
use par1_ir::bit::BitChunks;
use par1_ir::bit::select_nth_set;
#[cfg(target_endian = "little")]
use par1_ir::column::Scalar;

/// Bitmask with the lowest `bits` bits set (`0 < bits < 64`).
#[inline]
pub(super) const fn tail_mask(bits: usize) -> u64 {
    debug_assert!(bits > 0 && bits < 64);
    (1u64 << bits) - 1
}

/// Reads up to 64 bits starting at slice-local index `rel` (`rel < len`) from
/// `words` anchored at `bit_offset`, clearing bits at positions `>= width`.
#[inline]
fn read_word_at(words: &[u64], bit_offset: usize, len: usize, rel: usize) -> (u64, usize) {
    debug_assert!(rel < len);
    let width = (len - rel).min(64);
    let abs = bit_offset + rel;
    let wi = abs / 64;
    let bi = abs % 64;
    let lo = words[wi] >> bi;
    let hi = if bi != 0 && wi + 1 < words.len() {
        words[wi + 1] << (64 - bi)
    } else {
        0
    };
    let mask = if width == 64 {
        u64::MAX
    } else {
        tail_mask(width)
    };
    ((lo | hi) & mask, width)
}

/// Zero-allocation bit-sliced view over a
/// [`WindowSelection::Mask`](super::WindowSelection::Mask)'s packed
/// 64-bit words for per-page selective decoding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MaskSlice<'a> {
    pub(super) words: &'a [u64],
    pub(super) bit_offset: usize,
    pub(super) len: usize,
    pub(super) selected: usize,
    /// Slice-local lowest set bit index (valid iff `selected > 0`).
    pub(super) first_set: usize,
    /// Slice-local highest set bit index (valid iff `selected > 0`).
    pub(super) last_set: usize,
}

impl<'a> MaskSlice<'a> {
    /// Builds a [`MaskSlice`] over `len` bits starting at bit 0 of `words`,
    /// scanning `selected`, `first_set`, and `last_set`.
    #[inline]
    pub(crate) fn from_words(words: &'a [u64], len: usize) -> Self {
        let mut selected = 0usize;
        let mut first_set = usize::MAX;
        let mut last_set = 0usize;
        let full = len / 64;
        for (wi, &w) in words[..full].iter().enumerate() {
            if w != 0 {
                let base = wi * 64;
                if first_set == usize::MAX {
                    first_set = base + w.trailing_zeros() as usize;
                }
                last_set = base + (63 - w.leading_zeros() as usize);
                selected += w.count_ones() as usize;
            }
        }
        let rem = len % 64;
        if rem > 0 {
            let w = words[full] & tail_mask(rem);
            if w != 0 {
                let base = full * 64;
                if first_set == usize::MAX {
                    first_set = base + w.trailing_zeros() as usize;
                }
                last_set = base + (63 - w.leading_zeros() as usize);
                selected += w.count_ones() as usize;
            }
        }
        Self {
            words,
            bit_offset: 0,
            len,
            selected,
            first_set: if selected > 0 { first_set } else { 0 },
            last_set,
        }
    }

    /// Borrows the words directly on targets where native byte order matches
    /// the little-endian bitmap layout.
    #[cfg(target_endian = "little")]
    #[inline]
    pub(crate) fn bit_chunks(&self) -> BitChunks<'_> {
        BitChunks::new(Scalar::as_bytes(self.words), self.bit_offset, self.len)
    }

    /// Packs this slice into little-endian bitmap bytes on targets whose native
    /// `u64` byte order differs from the Parquet/IR bitmap layout.
    #[cfg(not(target_endian = "little"))]
    pub(crate) fn to_le_bitmap(&self) -> par1_ir::BitBuf {
        let mut builder = par1_ir::BitBuilder::new(self.len);
        let mut pos = 0usize;
        while pos < self.len {
            let (word, width) = self.word_at(pos);
            builder.append_word(word, width);
            pos += width;
        }
        builder.finish_bit_buf()
    }

    /// Packed 64-bit word slice backing this selection mask.
    #[inline]
    pub(crate) fn words(&self) -> &'a [u64] {
        self.words
    }

    /// Starting bit offset within [`Self::words`].
    #[inline]
    pub(crate) fn bit_offset(&self) -> usize {
        self.bit_offset
    }

    /// Total rows in this slice.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Number of selected rows in this slice.
    #[inline]
    pub(crate) fn selected(&self) -> usize {
        self.selected
    }

    /// Whether zero rows in this slice are selected.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.selected == 0
    }

    /// Returns the backing packed 64-bit word slice and starting bit offset.
    #[inline]
    pub(crate) fn raw_words(&self) -> (&'a [u64], usize) {
        (self.words, self.bit_offset)
    }

    /// Whether bit `rel` (`0 <= rel < self.len`) is selected.
    #[inline]
    pub(crate) fn bit(&self, rel: usize) -> bool {
        debug_assert!(rel < self.len);
        let abs = self.bit_offset + rel;
        (self.words[abs / 64] >> (abs % 64)) & 1 != 0
    }

    /// Returns `(word, width)` for up to 64 bits starting at `rel`, with bits
    /// at positions `>= width` cleared to 0.
    #[inline]
    pub(crate) fn word_at(&self, rel: usize) -> (u64, usize) {
        read_word_at(self.words, self.bit_offset, self.len, rel)
    }

    /// Average length of maximal contiguous selected runs in this slice
    /// (`0.0` when empty).
    pub(crate) fn avg_run_len(&self) -> f64 {
        if self.selected == 0 {
            return 0.0;
        }
        let mut runs = 0usize;
        let mut prev_msb = 0u64;
        if self.bit_offset.is_multiple_of(64) {
            let first_word = (self.bit_offset + self.first_set) / 64;
            let end_abs = self.bit_offset + self.last_set + 1;
            let last_word = (end_abs - 1) / 64;
            for &w in &self.words[first_word..last_word] {
                let shifted = (w << 1) | prev_msb;
                runs += (w & !shifted).count_ones() as usize;
                prev_msb = w >> 63;
            }
            let tail = end_abs % 64;
            let raw_last = self.words[last_word];
            let last = if tail == 0 {
                raw_last
            } else {
                raw_last & tail_mask(tail)
            };
            runs += (last & !((last << 1) | prev_msb)).count_ones() as usize;
        } else {
            let mut pos = self.first_set & !63;
            let end = self.last_set + 1;
            while pos < end {
                let (w, width) = read_word_at(self.words, self.bit_offset, end, pos);
                let shifted = (w << 1) | prev_msb;
                runs += (w & !shifted).count_ones() as usize;
                prev_msb = if width == 64 { w >> 63 } else { 0 };
                pos += width;
            }
        }
        self.selected as f64 / runs.max(1) as f64
    }

    /// Returns the subslice covering `offset..offset + len` (clamped).
    ///
    /// Uses cached `first_set..=last_set` bounds for O(1) identity, disjoint,
    /// and enclosing subslices without scanning words, and narrows partial
    /// overlaps strictly to `[first_set, last_set]`.
    #[inline]
    pub(crate) fn subslice(&self, offset: usize, len: usize) -> Self {
        let start = offset.min(self.len);
        let actual_len = len.min(self.len - start);
        if actual_len == 0 || self.selected == 0 {
            return Self {
                words: self.words,
                bit_offset: self.bit_offset + start,
                len: actual_len,
                selected: 0,
                first_set: 0,
                last_set: 0,
            };
        }
        if start == 0 && actual_len == self.len {
            return *self;
        }
        let end = start + actual_len;
        if end <= self.first_set || start > self.last_set {
            return Self {
                words: self.words,
                bit_offset: self.bit_offset + start,
                len: actual_len,
                selected: 0,
                first_set: 0,
                last_set: 0,
            };
        }
        if start <= self.first_set && end > self.last_set {
            return Self {
                words: self.words,
                bit_offset: self.bit_offset + start,
                len: actual_len,
                selected: self.selected,
                first_set: self.first_set - start,
                last_set: self.last_set - start,
            };
        }
        let base = self.bit_offset + start;
        let lo = self.first_set.saturating_sub(start);
        let hi = (self.last_set + 1 - start).min(actual_len);
        let abs_lo = base + lo;
        let abs_hi = base + hi;
        debug_assert!(abs_lo < abs_hi);
        let w_lo = abs_lo / 64;
        let w_hi = (abs_hi - 1) / 64;
        let lo_mask = u64::MAX << (abs_lo % 64);
        let hi_rem = abs_hi % 64;
        let hi_mask = if hi_rem == 0 {
            u64::MAX
        } else {
            tail_mask(hi_rem)
        };

        if w_lo == w_hi {
            let w = self.words[w_lo] & lo_mask & hi_mask;
            if w == 0 {
                return Self {
                    words: self.words,
                    bit_offset: base,
                    len: actual_len,
                    selected: 0,
                    first_set: 0,
                    last_set: 0,
                };
            }
            let word_base = w_lo * 64;
            return Self {
                words: self.words,
                bit_offset: base,
                len: actual_len,
                selected: w.count_ones() as usize,
                first_set: word_base + w.trailing_zeros() as usize - base,
                last_set: word_base + (63 - w.leading_zeros() as usize) - base,
            };
        }

        let first_w = self.words[w_lo] & lo_mask;
        let last_w = self.words[w_hi] & hi_mask;
        let mut count = (first_w.count_ones() + last_w.count_ones()) as usize;
        for &w in &self.words[w_lo + 1..w_hi] {
            count += w.count_ones() as usize;
        }
        if count == 0 {
            return Self {
                words: self.words,
                bit_offset: base,
                len: actual_len,
                selected: 0,
                first_set: 0,
                last_set: 0,
            };
        }

        let first_abs = if first_w != 0 {
            w_lo * 64 + first_w.trailing_zeros() as usize
        } else {
            let mut wi = w_lo + 1;
            while wi < w_hi && self.words[wi] == 0 {
                wi += 1;
            }
            let w = if wi < w_hi { self.words[wi] } else { last_w };
            wi * 64 + w.trailing_zeros() as usize
        };
        let last_abs = if last_w != 0 {
            w_hi * 64 + (63 - last_w.leading_zeros() as usize)
        } else {
            let mut wi = w_hi - 1;
            while wi > w_lo && self.words[wi] == 0 {
                wi -= 1;
            }
            let w = if wi > w_lo { self.words[wi] } else { first_w };
            wi * 64 + (63 - w.leading_zeros() as usize)
        };
        Self {
            words: self.words,
            bit_offset: base,
            len: actual_len,
            selected: count,
            first_set: first_abs - base,
            last_set: last_abs - base,
        }
    }

    /// Index of the last selected row in `0..self.len`, or `None` if empty.
    #[inline]
    pub(crate) fn last_selected_row(&self) -> Option<usize> {
        (self.selected > 0).then_some(self.last_set)
    }

    /// Number of consecutive unselected (`0`) bits starting at `offset` (up to
    /// `self.len - offset`), stopping at the first non-zero word without
    /// popcounting the remaining suffix.
    #[inline]
    pub(crate) fn leading_zeros_from(&self, offset: usize) -> usize {
        let start = offset.min(self.len);
        let rem = self.len - start;
        if rem == 0 || self.selected == 0 || start > self.last_set {
            return rem;
        }
        if start <= self.first_set {
            return self.first_set - start;
        }
        let mut pos = start;
        while pos < self.len {
            let (w, width) = self.word_at(pos);
            if w != 0 {
                return (pos - start) + w.trailing_zeros() as usize;
            }
            pos += width;
        }
        rem
    }

    /// Truncates this slice to `new_len` rows when every bit in
    /// `new_len..self.len` is known to be zero, avoiding a recount.
    #[inline]
    pub(crate) fn truncate_unselected_tail(&self, new_len: usize) -> Self {
        debug_assert!(new_len <= self.len);
        debug_assert!(!self.any_in(new_len, self.len - new_len));
        Self {
            len: new_len,
            ..*self
        }
    }

    /// Tightest range `first..last + 1` enclosing all selected rows in this
    /// slice, or `None` if empty.
    #[inline]
    pub(crate) fn selected_bounds(&self) -> Option<Range<usize>> {
        (self.selected > 0).then(|| self.first_set..self.last_set + 1)
    }

    /// Returns the shortest prefix length containing `max_selected` selected
    /// rows (or `self.len` when `self.selected <= max_selected`).
    pub(crate) fn prefix_for_selected(&self, max_selected: usize) -> usize {
        if max_selected == 0 {
            return 0;
        }
        if self.selected <= max_selected {
            return self.len;
        }
        let mut left = max_selected;
        let mut pos = 0usize;
        while pos < self.len {
            let (w, width) = self.word_at(pos);
            let ones = w.count_ones() as usize;
            if ones >= left {
                return pos + select_nth_set(w, (left - 1) as u32) as usize + 1;
            }
            left -= ones;
            pos += width;
        }
        self.len
    }

    /// Returns whether any bit in `offset..offset + len` (clamped) is set,
    /// short-circuiting on cached bounds or the first non-zero word without
    /// counting all bits.
    #[inline]
    pub(crate) fn any_in(&self, offset: usize, len: usize) -> bool {
        let start = offset.min(self.len);
        let actual_len = len.min(self.len - start);
        if actual_len == 0 || self.selected == 0 {
            return false;
        }
        let end = start + actual_len;
        if end <= self.first_set || start > self.last_set {
            return false;
        }
        if (start <= self.first_set && self.first_set < end)
            || (start <= self.last_set && self.last_set < end)
        {
            return true;
        }
        let mut pos = 0usize;
        while pos < actual_len {
            let (w, width) = self.word_at(start + pos);
            let rem = actual_len - pos;
            let take = width.min(rem);
            let bits = if take == 64 { w } else { w & tail_mask(take) };
            if bits != 0 {
                return true;
            }
            pos += take;
        }
        false
    }

    /// Iterates maximal contiguous runs `start..end` of selected rows in
    /// slice-local coordinates (`0..actual_len`) over `offset..offset + len`
    /// without pre-counting all selected bits.
    #[inline]
    pub(crate) fn runs_in(&self, offset: usize, len: usize) -> MaskSliceRuns<'a> {
        let start = offset.min(self.len);
        let actual_len = len.min(self.len - start);
        if actual_len == 0
            || self.selected == 0
            || start + actual_len <= self.first_set
            || start > self.last_set
        {
            return MaskSliceRuns::empty();
        }
        MaskSliceRuns {
            words: self.words,
            bit_offset: self.bit_offset + start,
            end: (self.last_set + 1 - start).min(actual_len),
            pos: self.first_set.saturating_sub(start),
        }
    }

    /// Iterates maximal contiguous runs `start..end` of selected rows in
    /// slice-local coordinates (`0..self.len`).
    #[inline]
    pub(crate) fn iter_runs(&self) -> MaskSliceRuns<'a> {
        if self.selected == 0 {
            return MaskSliceRuns::empty();
        }
        MaskSliceRuns {
            words: self.words,
            bit_offset: self.bit_offset,
            end: self.last_set + 1,
            pos: self.first_set,
        }
    }
}

/// Iterator over maximal contiguous selected runs (`Range<usize>`) of a
/// [`MaskSlice`] in slice-local coordinates.
#[derive(Debug, Clone)]
pub(crate) struct MaskSliceRuns<'a> {
    words: &'a [u64],
    bit_offset: usize,
    end: usize,
    pos: usize,
}

impl MaskSliceRuns<'_> {
    #[inline]
    const fn empty() -> Self {
        Self {
            words: &[],
            bit_offset: 0,
            end: 0,
            pos: 0,
        }
    }
}

impl Iterator for MaskSliceRuns<'_> {
    type Item = Range<usize>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let base = self.bit_offset;
        let limit = base + self.end;
        let mut abs = base + self.pos;
        // Scan one aligned backing word at a time without stitching across words.
        let start = loop {
            if abs >= limit {
                self.pos = self.end;
                return None;
            }
            let wi = abs / 64;
            let bi = abs % 64;
            let w = self.words[wi] >> bi;
            if w != 0 {
                break abs + w.trailing_zeros() as usize;
            }
            abs = (wi + 1) * 64;
        };
        if start >= limit {
            self.pos = self.end;
            return None;
        }
        let mut run_end = start;
        while run_end < limit {
            let wi = run_end / 64;
            let bi = run_end % 64;
            let w = self.words[wi] >> bi;
            let ones = w.trailing_ones() as usize;
            if bi + ones < 64 {
                run_end += ones;
                break;
            }
            run_end = (wi + 1) * 64;
        }
        let run_end = run_end.min(limit);
        self.pos = run_end - base;
        Some((start - base)..(run_end - base))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leading_zeros_from_matches_linear_scan() {
        for &(len, bit_off) in &[
            (0usize, 0usize),
            (1, 0),
            (64, 0),
            (130, 0),
            (130, 17),
            (195, 63),
        ] {
            let total = len + bit_off;
            let mut words = vec![0u64; total.div_ceil(64).max(1)];
            // Empty mask.
            let empty = MaskSlice::from_words(&words, total).subslice(bit_off, len);
            for off in 0..=len + 2 {
                assert_eq!(empty.leading_zeros_from(off), len.saturating_sub(off));
            }
            // Sparse bits across word boundaries.
            for &pos in &[0usize, 1, 31, 63, 64, 127, 129, 194] {
                if pos < len {
                    let idx = bit_off + pos;
                    words[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
            let mask = MaskSlice::from_words(&words, total).subslice(bit_off, len);
            for off in 0..=len + 2 {
                let start = off.min(len);
                let expected = (start..len)
                    .position(|i| mask.bit(i))
                    .unwrap_or(len - start);
                assert_eq!(
                    mask.leading_zeros_from(off),
                    expected,
                    "len={len} bit_off={bit_off} off={off}"
                );
            }
        }
    }
}
