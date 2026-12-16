//! Micro-level bitmask selection ([`WindowSelection`]) and streaming cursors
//! ([`OwnedSelectionCursor`]) for row-window execution.

mod cursor;
mod mask_slice;

use std::ops::Range;

#[cfg(test)]
use arrow_buffer::BooleanBuffer;
#[cfg(any(test, not(target_endian = "little")))]
use par1_ir::Bitmap;
use par1_ir::Mask;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
#[cfg(any(test, not(target_endian = "little")))]
use par1_ir::column::IrBuf;

pub(crate) use cursor::OwnedSelectionCursor;
pub(crate) use mask_slice::{MaskSlice, MaskSliceRuns};

/// Bitmask with the lowest `bits` bits set (`0 < bits < 64`).
#[inline]
pub(super) const fn tail_mask(bits: usize) -> u64 {
    debug_assert!(bits > 0 && bits < 64);
    (1u64 << bits) - 1
}

/// Sets `count` bits starting at bit index `start` in `words`.
pub(super) fn set_bit_range(words: &mut [u64], start: usize, count: usize) {
    if count == 0 {
        return;
    }
    let end = start + count;
    let first_word = start / 64;
    let first_bit = start % 64;
    let last_word = (end - 1) / 64;
    let last_bit = (end - 1) % 64;
    if first_word == last_word {
        let mask = if count == 64 {
            u64::MAX
        } else {
            ((1u64 << count) - 1) << first_bit
        };
        words[first_word] |= mask;
    } else {
        words[first_word] |= u64::MAX << first_bit;
        for w in &mut words[first_word + 1..last_word] {
            *w = u64::MAX;
        }
        let tail = if last_bit == 63 {
            u64::MAX
        } else {
            (1u64 << (last_bit + 1)) - 1
        };
        words[last_word] |= tail;
    }
}

/// Counts the number of maximal contiguous runs of `1` bits across `words`.
///
/// Assumes any padding bits past `len` in the final word are zero.
pub(super) fn count_set_runs(words: &[u64]) -> usize {
    let mut runs = 0usize;
    let mut prev_msb = 0u64;
    for &w in words {
        let shifted = (w << 1) | prev_msb;
        runs += (w & !shifted).count_ones() as usize;
        prev_msb = w >> 63;
    }
    runs
}

/// Returns `(first_set, last_set)` bit positions of a non-empty packed mask.
#[inline]
fn words_bounds(words: &[u64]) -> (usize, usize) {
    let first_w = words.iter().position(|&w| w != 0).expect("non-empty mask");
    let last_w = words.iter().rposition(|&w| w != 0).expect("non-empty mask");
    let first = first_w * 64 + words[first_w].trailing_zeros() as usize;
    let last = last_w * 64 + (63 - words[last_w].leading_zeros() as usize);
    (first, last)
}

/// A dense micro-level selection covering one row window (typically 2048–8192
/// rows in row-group-local coordinates).
///
/// All-selected and all-skipped windows stay zero-allocation as [`Self::All`]
/// and [`Self::None`]; mixed windows store a 64-bit packed bitmask in
/// [`Self::Mask`] so bitwise intersection and run-density checks stay in L1
/// cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WindowSelection {
    /// Every row in the window is selected (`len` rows).
    All(usize),
    /// No row in the window is selected (`len` rows).
    None(usize),
    /// Mixed packed bitmask: bit `i` (`0 <= i < len`) is 1 iff row `i` is
    /// selected.
    ///
    /// Invariants maintained by all constructors and mutators:
    /// - `0 < selected < len`
    /// - `words.len() == len.div_ceil(64)`
    /// - padding bits at positions `>= len` in the last word are 0
    /// - `words.iter().map(|w| w.count_ones() as usize).sum::<usize>() == selected`
    /// - `first_set <= last_set < len`, bits `first_set` and `last_set` are 1,
    ///   and all bits outside `first_set..=last_set` are 0
    Mask {
        /// Packed little-endian 64-bit bitmask words.
        words: Vec<u64>,
        /// Total number of rows in the window.
        len: usize,
        /// Number of selected rows (`0 < selected < len`).
        selected: usize,
        /// Lowest selected bit index (`0 <= first_set <= last_set < len`).
        first_set: usize,
        /// Highest selected bit index (`0 <= first_set <= last_set < len`).
        last_set: usize,
    },
}

impl WindowSelection {
    /// Normalizes a packed bitmask into the canonical variant.
    fn from_words(words: Vec<u64>, len: usize, selected: usize) -> Self {
        if selected == 0 {
            Self::None(len)
        } else if selected == len {
            Self::All(len)
        } else {
            debug_assert_eq!(words.len(), len.div_ceil(64));
            debug_assert!(
                len.is_multiple_of(64) || (words[words.len() - 1] & !tail_mask(len % 64)) == 0
            );
            debug_assert_eq!(
                words.iter().map(|w| w.count_ones() as usize).sum::<usize>(),
                selected
            );
            let (first_set, last_set) = words_bounds(&words);
            Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            }
        }
    }

    /// Adapts an Arrow selection used by legacy decoder tests.
    #[cfg(test)]
    pub(crate) fn from_boolean_buffer(mask: &BooleanBuffer) -> Self {
        Self::from_mask(
            Mask::try_new(mask.values(), mask.offset(), mask.len()).expect("Arrow bitmap bounds"),
        )
    }

    /// Builds a window from the logical bits of a borrowed mask.
    pub(crate) fn from_mask(mask: Mask<'_>) -> Self {
        let len = mask.len();
        if len == 0 {
            return Self::None(0);
        }

        let selected = mask.valid_count();
        if selected == 0 {
            return Self::None(len);
        }
        if selected == len {
            return Self::All(len);
        }

        let chunks = BitChunks::new(mask.bytes(), mask.offset(), len);
        let mut words = Vec::with_capacity(len.div_ceil(64));
        let mut first_set = usize::MAX;
        let mut last_set = 0usize;
        for (wi, w) in chunks.iter().enumerate() {
            if w != 0 {
                if first_set == usize::MAX {
                    first_set = wi * 64 + w.trailing_zeros() as usize;
                }
                last_set = wi * 64 + (63 - w.leading_zeros() as usize);
            }
            words.push(w);
        }

        let rem = chunks.remainder_len();
        if rem > 0 {
            let w = chunks.remainder_bits() & tail_mask(rem);
            if w != 0 {
                let wi = words.len();
                if first_set == usize::MAX {
                    first_set = wi * 64 + w.trailing_zeros() as usize;
                }
                last_set = wi * 64 + (63 - w.leading_zeros() as usize);
            }
            words.push(w);
        }

        Self::Mask {
            words,
            len,
            selected,
            first_set,
            last_set,
        }
    }

    /// Total number of rows covered by this window.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::All(n) | Self::None(n) | Self::Mask { len: n, .. } => *n,
        }
    }

    /// Number of selected rows in this window.
    #[inline]
    pub(crate) fn selected_count(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::None(_) => 0,
            Self::Mask { selected, .. } => *selected,
        }
    }

    /// Whether no rows are selected in this window (`selected_count() == 0`).
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.selected_count() == 0
    }

    /// Whether every row in this window is selected
    /// (`selected_count() == len()`).
    #[inline]
    pub(crate) fn is_all(&self) -> bool {
        self.selected_count() == self.len()
    }

    /// Average length of contiguous selected runs in this window.
    ///
    /// Returns `0.0` when no rows are selected (`None(_)` or `All(0)`),
    /// `len as f64` for non-empty `All(len)`, and `selected / selected_runs`
    /// for `Mask` (used to choose clustered `>= 32` vs scattered `< 32`
    /// decode strategies).
    pub(crate) fn avg_run_len(&self) -> f64 {
        match self {
            Self::All(n) => *n as f64,
            Self::None(_) => 0.0,
            Self::Mask {
                words,
                selected,
                first_set,
                last_set,
                ..
            } => {
                let runs = count_set_runs(&words[*first_set / 64..=*last_set / 64]).max(1);
                *selected as f64 / runs as f64
            }
        }
    }

    /// Intersects `self` in-place with a window-local `mask` of length
    /// `self.len()`.
    pub(crate) fn and_mask(&mut self, mask: Mask<'_>) {
        assert_eq!(
            mask.len(),
            self.len(),
            "WindowSelection::and_mask length mismatch"
        );
        match self {
            Self::None(_) => {}
            Self::All(_) => {
                *self = Self::from_mask(mask);
            }
            Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            } => {
                let chunks = BitChunks::new(mask.bytes(), mask.offset(), *len);
                let mut new_selected = 0usize;
                let mut new_first = usize::MAX;
                let mut new_last = 0usize;
                for (wi, (w, m)) in words.iter_mut().zip(chunks.iter()).enumerate() {
                    let kept = *w & m;
                    *w = kept;
                    if kept != 0 {
                        new_selected += kept.count_ones() as usize;
                        if new_first == usize::MAX {
                            new_first = wi * 64 + kept.trailing_zeros() as usize;
                        }
                        new_last = wi * 64 + (63 - kept.leading_zeros() as usize);
                    }
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    let wi = words.len() - 1;
                    let last = &mut words[wi];
                    let kept = *last & chunks.remainder_bits() & tail_mask(rem);
                    *last = kept;
                    if kept != 0 {
                        new_selected += kept.count_ones() as usize;
                        if new_first == usize::MAX {
                            new_first = wi * 64 + kept.trailing_zeros() as usize;
                        }
                        new_last = wi * 64 + (63 - kept.leading_zeros() as usize);
                    }
                }
                if new_selected == 0 {
                    *self = Self::None(*len);
                } else {
                    *selected = new_selected;
                    *first_set = new_first;
                    *last_set = new_last;
                }
            }
        }
    }

    /// Intersects `self` in-place with `mask` (length `self.len()`) and returns
    /// the relative selection of length `old_selected_count` whose bit `k` is
    /// set iff the `k`-th previously selected row survived `mask`.
    pub(crate) fn and_mask_returning_relative(&mut self, mask: Mask<'_>) -> Self {
        assert_eq!(
            mask.len(),
            self.len(),
            "WindowSelection::and_mask_returning_relative length mismatch"
        );
        match self {
            Self::None(_) => Self::None(0),
            Self::All(_) => {
                let next = Self::from_mask(mask);
                *self = next.clone();
                next
            }
            Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            } => {
                let prev_selected = *selected;
                let mut rel_bits = BitBufferBuilder::new(prev_selected);
                let chunks = BitChunks::new(mask.bytes(), mask.offset(), *len);
                let mut new_selected = 0usize;
                let mut new_first = usize::MAX;
                let mut new_last = 0usize;
                let mut apply_word = |wi: usize, w: &mut u64, m: u64| {
                    let prev_w = *w;
                    if prev_w == 0 {
                        return;
                    }
                    let kept = prev_w & m;
                    *w = kept;
                    let prev_ones = prev_w.count_ones() as usize;
                    if kept == prev_w {
                        new_selected += prev_ones;
                        if new_first == usize::MAX {
                            new_first = wi * 64 + kept.trailing_zeros() as usize;
                        }
                        new_last = wi * 64 + (63 - kept.leading_zeros() as usize);
                        rel_bits.append_n(prev_ones, true);
                    } else if kept == 0 {
                        rel_bits.append_n(prev_ones, false);
                    } else {
                        new_selected += kept.count_ones() as usize;
                        if new_first == usize::MAX {
                            new_first = wi * 64 + kept.trailing_zeros() as usize;
                        }
                        new_last = wi * 64 + (63 - kept.leading_zeros() as usize);
                        let mut p = prev_w;
                        let mut rel_word = 0u64;
                        let mut rel_len = 0usize;
                        while p != 0 {
                            let tz = p.trailing_zeros();
                            rel_word |= ((kept >> tz) & 1) << rel_len;
                            rel_len += 1;
                            p &= p - 1;
                        }
                        rel_bits.append_word(rel_word, rel_len);
                    }
                };
                for (wi, (w, m)) in words.iter_mut().zip(chunks.iter()).enumerate() {
                    apply_word(wi, w, m);
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    let wi = words.len() - 1;
                    let last = &mut words[wi];
                    apply_word(wi, last, chunks.remainder_bits() & tail_mask(rem));
                }
                if new_selected == 0 {
                    *self = Self::None(*len);
                    Self::None(prev_selected)
                } else if new_selected == prev_selected {
                    Self::All(prev_selected)
                } else {
                    *selected = new_selected;
                    *first_set = new_first;
                    *last_set = new_last;
                    Self::from_mask(rel_bits.finish_bitmap().mask())
                }
            }
        }
    }

    /// Intersects `self` in-place with `relative`, where `relative` has length
    /// `self.selected_count()` and bit `k` corresponds to the `k`-th currently
    /// selected row of `self`.
    pub(crate) fn and_relative(&mut self, relative: Mask<'_>) {
        assert_eq!(
            relative.len(),
            self.selected_count(),
            "WindowSelection::and_relative length mismatch"
        );
        match self {
            Self::None(_) => {}
            Self::All(_) => {
                *self = Self::from_mask(relative);
            }
            Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            } => {
                let rel_selected = relative.valid_count();
                if rel_selected == 0 {
                    *self = Self::None(*len);
                    return;
                }
                if rel_selected == *selected {
                    return;
                }
                let mut rel_idx = 0usize;
                let mut new_selected = 0usize;
                let mut new_first = usize::MAX;
                let mut new_last = 0usize;
                for (wi, word) in words.iter_mut().enumerate() {
                    let mut w = *word;
                    if w == 0 {
                        continue;
                    }
                    let mut keep = 0u64;
                    while w != 0 {
                        let bit = w.trailing_zeros();
                        if relative.is_valid(rel_idx) {
                            keep |= 1u64 << bit;
                            new_selected += 1;
                        }
                        rel_idx += 1;
                        w &= w - 1;
                    }
                    *word = keep;
                    if keep != 0 {
                        if new_first == usize::MAX {
                            new_first = wi * 64 + keep.trailing_zeros() as usize;
                        }
                        new_last = wi * 64 + (63 - keep.leading_zeros() as usize);
                    }
                }
                debug_assert_eq!(rel_idx, *selected);
                debug_assert_eq!(new_selected, rel_selected);
                *selected = new_selected;
                *first_set = new_first;
                *last_set = new_last;
            }
        }
    }

    /// Returns the tightest window-local range `first..last + 1` enclosing all
    /// selected rows, or `None` when empty.
    #[inline]
    pub(crate) fn selected_bounds(&self) -> Option<Range<usize>> {
        match self {
            Self::All(0) | Self::None(_) => None,
            Self::All(n) => Some(0..*n),
            Self::Mask {
                first_set,
                last_set,
                ..
            } => Some(*first_set..*last_set + 1),
        }
    }

    /// Returns whether at least one row in `range` (window-local coordinates)
    /// is selected.
    pub(crate) fn any_selected_in(&self, range: Range<usize>) -> bool {
        let len = self.len();
        let start = range.start.min(len);
        let end = range.end.min(len);
        if start >= end {
            return false;
        }
        match self {
            Self::All(_) => true,
            Self::None(_) => false,
            Self::Mask {
                words,
                first_set,
                last_set,
                ..
            } => {
                if end <= *first_set || start > *last_set {
                    return false;
                }
                if (start <= *first_set && *first_set < end)
                    || (start <= *last_set && *last_set < end)
                {
                    return true;
                }
                let first_word = start / 64;
                let first_bit = start % 64;
                let last_word = (end - 1) / 64;
                let last_bit = (end - 1) % 64;
                if first_word == last_word {
                    let count = end - start;
                    let mask = if count == 64 {
                        u64::MAX
                    } else {
                        ((1u64 << count) - 1) << first_bit
                    };
                    (words[first_word] & mask) != 0
                } else {
                    if (words[first_word] & (u64::MAX << first_bit)) != 0 {
                        return true;
                    }
                    if words[first_word + 1..last_word].iter().any(|&w| w != 0) {
                        return true;
                    }
                    let tail = if last_bit == 63 {
                        u64::MAX
                    } else {
                        (1u64 << (last_bit + 1)) - 1
                    };
                    (words[last_word] & tail) != 0
                }
            }
        }
    }

    /// If two selected runs are separated by an unselected gap covering at
    /// least one full span tested by `gap_skips_page(gap_start..gap_end)`,
    /// returns `Some(gap_start)` so the caller can split the window before the
    /// gap and skip intermediate payload pages completely.
    pub(crate) fn find_page_skipping_gap(
        &self,
        mut gap_skips_page: impl FnMut(Range<usize>) -> bool,
    ) -> Option<usize> {
        let mut runs = self.iter_runs();
        let mut prev_end = runs.next()?.end;
        for run in runs {
            if run.start > prev_end && gap_skips_page(prev_end..run.start) {
                return Some(prev_end);
            }
            prev_end = run.end;
        }
        None
    }

    /// Iterates maximal contiguous runs `start..end` of selected rows in
    /// window-local coordinates.
    pub(crate) fn iter_runs(&self) -> WindowRuns<'_> {
        match self {
            Self::All(0) | Self::None(_) => WindowRuns::Empty,
            Self::All(n) => WindowRuns::Single(Some(0..*n)),
            Self::Mask { words, len, .. } => WindowRuns::Mask {
                words,
                len: *len,
                pos: 0,
            },
        }
    }

    /// Iterates selected runs within the first `rows` positions, without
    /// scanning or copying the rest of the selection bitmap.
    pub(crate) fn iter_runs_in_prefix(&self, rows: usize) -> WindowRuns<'_> {
        let mut runs = self.iter_runs();
        match &mut runs {
            WindowRuns::Single(Some(run)) => run.end = run.end.min(rows),
            WindowRuns::Mask { len, .. } => *len = (*len).min(rows),
            WindowRuns::Empty | WindowRuns::Single(None) => {}
        }
        if rows == 0 { WindowRuns::Empty } else { runs }
    }

    /// Iterates window-local indices of selected rows in ascending order.
    pub(crate) fn selected_indices(&self) -> WindowIndices<'_> {
        match self {
            Self::All(0) | Self::None(_) => WindowIndices::Empty,
            Self::All(n) => WindowIndices::Range(0..*n),
            Self::Mask {
                words, selected, ..
            } => WindowIndices::Mask {
                words,
                word_idx: 0,
                cur: words.first().copied().unwrap_or(0),
                remaining: *selected,
            },
        }
    }

    /// Adapts the packed window for callers still reading Arrow masks.
    #[cfg(test)]
    pub(crate) fn to_boolean_buffer(&self) -> BooleanBuffer {
        par1_arrow::convert::bitmap_to_boolean_buffer(self.to_mask())
    }

    /// Packs the window in little-endian bit order on any target.
    #[cfg(any(test, not(target_endian = "little")))]
    pub(crate) fn to_mask(&self) -> Bitmap {
        let bytes = match self {
            Self::All(n) | Self::None(n) => {
                let mut builder = BitBufferBuilder::new(*n);
                builder.append_n(*n, matches!(self, Self::All(_)));
                builder.into_vec()
            }
            Self::Mask { words, .. } => {
                let mut bytes = Vec::with_capacity(words.len() * 8);
                for &word in words {
                    bytes.extend_from_slice(&word.to_le_bytes());
                }
                bytes.truncate(self.len().div_ceil(8));
                bytes
            }
        };
        Bitmap::with_valid(IrBuf::from_vec(bytes), 0, self.len(), self.selected_count())
            .expect("window fits its bitmap")
    }

    /// Returns a window of the same length keeping only selected rows in
    /// `[skip_selected .. skip_selected + take_selected)` (counting selected
    /// rows only).
    pub(crate) fn slice_selected(&self, skip_selected: usize, take_selected: usize) -> Self {
        let len = self.len();
        let total_sel = self.selected_count();
        if skip_selected >= total_sel || take_selected == 0 {
            return Self::None(len);
        }
        let keep = take_selected.min(total_sel - skip_selected);
        if skip_selected == 0 && keep == total_sel {
            return self.clone();
        }
        let mut words = vec![0u64; len.div_ceil(64)];
        for idx in self.selected_indices().skip(skip_selected).take(keep) {
            words[idx / 64] |= 1u64 << (idx % 64);
        }
        Self::from_words(words, len, keep)
    }

    /// Extends `self` with `other`, the window of the rows right after it.
    pub(crate) fn append(&mut self, other: &Self) {
        let (head_len, tail_len) = (self.len(), other.len());
        let len = head_len + tail_len;
        let selected = self.selected_count() + other.selected_count();
        if selected == 0 {
            *self = Self::None(len);
            return;
        }
        if selected == len {
            *self = Self::All(len);
            return;
        }
        let mut words = match std::mem::replace(self, Self::None(0)) {
            Self::Mask { words, .. } => words,
            Self::All(n) => {
                let mut words = vec![0u64; n.div_ceil(64)];
                set_bit_range(&mut words, 0, n);
                words
            }
            Self::None(n) => vec![0u64; n.div_ceil(64)],
        };
        words.resize(len.div_ceil(64), 0);
        match other {
            Self::All(n) => set_bit_range(&mut words, head_len, *n),
            Self::None(_) => {}
            Self::Mask { words: tail, .. } => {
                let (base, shift) = (head_len / 64, head_len % 64);
                for (i, &word) in tail.iter().enumerate() {
                    words[base + i] |= word << shift;
                    // Bits carried into the next word lie below `len`, as
                    // the padding bits of `tail` are zero
                    if shift != 0 && word >> (64 - shift) != 0 {
                        words[base + i + 1] |= word >> (64 - shift);
                    }
                }
            }
        }
        *self = Self::from_words(words, len, selected);
    }

    /// Returns the sub-window covering `offset..offset + len` in window-local
    /// coordinates, clamped to the end of `self`.
    pub(crate) fn slice(&self, offset: usize, len: usize) -> Self {
        let total = self.len();
        let start = offset.min(total);
        let actual_len = len.min(total - start);
        if actual_len == 0 {
            return Self::None(0);
        }
        match self {
            Self::All(_) => Self::All(actual_len),
            Self::None(_) => Self::None(actual_len),
            Self::Mask {
                words,
                first_set,
                last_set,
                ..
            } => {
                if start == 0 && actual_len == total {
                    return self.clone();
                }
                if start + actual_len <= *first_set || start > *last_set {
                    return Self::None(actual_len);
                }
                let out_word_count = actual_len.div_ceil(64);
                let mut out_words = Vec::with_capacity(out_word_count);
                let word_off = start / 64;
                let bit_off = start % 64;
                for i in 0..out_word_count {
                    let lo = words[word_off + i] >> bit_off;
                    let hi = if bit_off != 0 && word_off + i + 1 < words.len() {
                        words[word_off + i + 1] << (64 - bit_off)
                    } else {
                        0
                    };
                    out_words.push(lo | hi);
                }
                let rem = actual_len % 64;
                if rem != 0 {
                    *out_words.last_mut().expect("non-empty out_words") &= tail_mask(rem);
                }
                let selected: usize = out_words.iter().map(|w| w.count_ones() as usize).sum();
                Self::from_words(out_words, actual_len, selected)
            }
        }
    }

    /// Borrows the packed bitmask as a zero-allocation [`MaskSlice`] when
    /// `self` is [`Self::Mask`], or `None` for [`Self::All`] / [`Self::None`].
    #[inline]
    pub(crate) fn as_mask_slice(&self) -> Option<MaskSlice<'_>> {
        match self {
            Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            } => Some(MaskSlice {
                words,
                bit_offset: 0,
                len: *len,
                selected: *selected,
                first_set: *first_set,
                last_set: *last_set,
            }),
            Self::All(_) | Self::None(_) => None,
        }
    }
}

/// Iterator over maximal contiguous selected runs (`Range<usize>`) of a
/// [`WindowSelection`].
#[derive(Debug, Clone)]
pub(crate) enum WindowRuns<'a> {
    Empty,
    Single(Option<Range<usize>>),
    Mask {
        words: &'a [u64],
        len: usize,
        pos: usize,
    },
}

impl Iterator for WindowRuns<'_> {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::Single(range) => range.take(),
            Self::Mask { words, len, pos } => {
                let len = *len;
                let mut p = *pos;
                // Find the next set bit at or after `p`.
                let start = loop {
                    if p >= len {
                        *pos = len;
                        return None;
                    }
                    let wi = p / 64;
                    let bi = p % 64;
                    let w = words[wi] >> bi;
                    if w != 0 {
                        break p + w.trailing_zeros() as usize;
                    }
                    p = (wi + 1) * 64;
                };
                if start >= len {
                    *pos = len;
                    return None;
                }
                // Find the next clear bit at or after `start`.
                let mut end = start;
                while end < len {
                    let wi = end / 64;
                    let bi = end % 64;
                    let w = words[wi] >> bi;
                    let ones = w.trailing_ones() as usize;
                    if bi + ones < 64 {
                        end += ones;
                        break;
                    }
                    end = (wi + 1) * 64;
                }
                end = end.min(len);
                *pos = end;
                Some(start..end)
            }
        }
    }
}

/// Iterator over selected window-local row indices of a [`WindowSelection`].
#[derive(Debug, Clone)]
pub(crate) enum WindowIndices<'a> {
    Empty,
    Range(Range<usize>),
    Mask {
        words: &'a [u64],
        word_idx: usize,
        cur: u64,
        remaining: usize,
    },
}

impl Iterator for WindowIndices<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::Range(r) => r.next(),
            Self::Mask {
                words,
                word_idx,
                cur,
                remaining,
            } => {
                while *cur == 0 {
                    *word_idx += 1;
                    if *word_idx >= words.len() {
                        return None;
                    }
                    *cur = words[*word_idx];
                }
                let bit = cur.trailing_zeros() as usize;
                *cur &= *cur - 1;
                *remaining -= 1;
                Some(*word_idx * 64 + bit)
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = match self {
            Self::Empty => 0,
            Self::Range(r) => r.len(),
            Self::Mask { remaining, .. } => *remaining,
        };
        (n, Some(n))
    }
}

impl ExactSizeIterator for WindowIndices<'_> {}
