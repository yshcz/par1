//! Micro-level bitmask selection ([`WindowSelection`]) and streaming cursors
//! ([`SelectionCursor`], [`OwnedSelectionCursor`]) for row-window execution.
//!
//! Kept alongside [`RowSelection`] in `selection/`: depends only on `std` and
//! `arrow_buffer`.

use std::ops::Range;

use arrow_buffer::BooleanBuffer;
#[cfg(any(test, not(target_endian = "little")))]
use arrow_buffer::Buffer;
#[cfg(target_endian = "little")]
use arrow_buffer::{ToByteSlice, bit_chunk_iterator::BitChunks};

use super::{RowSelection, RowSelector, Runs};

/// Bitmask with the lowest `bits` bits set (`0 < bits < 64`).
#[inline]
const fn tail_mask(bits: usize) -> u64 {
    debug_assert!(bits > 0 && bits < 64);
    (1u64 << bits) - 1
}

/// Sets `count` bits starting at bit index `start` in `words`.
fn set_bit_range(words: &mut [u64], start: usize, count: usize) {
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
fn count_set_runs(words: &[u64]) -> usize {
    let mut runs = 0usize;
    let mut prev_msb = 0u64;
    for &w in words {
        let shifted = (w << 1) | prev_msb;
        runs += (w & !shifted).count_ones() as usize;
        prev_msb = w >> 63;
    }
    runs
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
    Mask {
        /// Packed little-endian 64-bit bitmask words.
        words: Vec<u64>,
        /// Total number of rows in the window.
        len: usize,
        /// Number of selected rows (`0 < selected < len`).
        selected: usize,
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
            Self::Mask {
                words,
                len,
                selected,
            }
        }
    }

    /// Builds a `WindowSelection` from an Arrow [`BooleanBuffer`].
    pub(crate) fn from_boolean_buffer(mask: &BooleanBuffer) -> Self {
        let len = mask.len();
        if len == 0 {
            return Self::None(0);
        }
        let selected = mask.count_set_bits();
        if selected == 0 {
            return Self::None(len);
        }
        if selected == len {
            return Self::All(len);
        }
        let chunks = mask.bit_chunks();
        let mut words = Vec::with_capacity(len.div_ceil(64));
        words.extend(chunks.iter());
        let rem = chunks.remainder_len();
        if rem > 0 {
            words.push(chunks.remainder_bits() & tail_mask(rem));
        }
        Self::Mask {
            words,
            len,
            selected,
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
                words, selected, ..
            } => {
                let runs = count_set_runs(words).max(1);
                *selected as f64 / runs as f64
            }
        }
    }

    /// Intersects `self` in-place with a window-local `mask` of length
    /// `self.len()`.
    pub(crate) fn and_mask(&mut self, mask: &BooleanBuffer) {
        assert_eq!(
            mask.len(),
            self.len(),
            "WindowSelection::and_mask length mismatch"
        );
        match self {
            Self::None(_) => {}
            Self::All(_) => {
                *self = Self::from_boolean_buffer(mask);
            }
            Self::Mask {
                words,
                len,
                selected,
            } => {
                let chunks = mask.bit_chunks();
                let mut new_selected = 0usize;
                for (w, m) in words.iter_mut().zip(chunks.iter()) {
                    *w &= m;
                    new_selected += w.count_ones() as usize;
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    let last = words.last_mut().expect("non-empty mask words");
                    *last &= chunks.remainder_bits() & tail_mask(rem);
                    new_selected += last.count_ones() as usize;
                }
                if new_selected == 0 {
                    *self = Self::None(*len);
                } else {
                    *selected = new_selected;
                }
            }
        }
    }

    /// Intersects `self` in-place with `relative`, where `relative` has length
    /// `self.selected_count()` and bit `k` corresponds to the `k`-th currently
    /// selected row of `self`.
    pub(crate) fn and_relative(&mut self, relative: &BooleanBuffer) {
        assert_eq!(
            relative.len(),
            self.selected_count(),
            "WindowSelection::and_relative length mismatch"
        );
        match self {
            Self::None(_) => {}
            Self::All(_) => {
                *self = Self::from_boolean_buffer(relative);
            }
            Self::Mask {
                words,
                len,
                selected,
            } => {
                let rel_selected = relative.count_set_bits();
                if rel_selected == 0 {
                    *self = Self::None(*len);
                    return;
                }
                if rel_selected == *selected {
                    return;
                }
                let mut rel_idx = 0usize;
                let mut new_selected = 0usize;
                for word in words.iter_mut() {
                    let mut w = *word;
                    if w == 0 {
                        continue;
                    }
                    let mut keep = 0u64;
                    while w != 0 {
                        let bit = w.trailing_zeros();
                        if relative.value(rel_idx) {
                            keep |= 1u64 << bit;
                            new_selected += 1;
                        }
                        rel_idx += 1;
                        w &= w - 1;
                    }
                    *word = keep;
                }
                debug_assert_eq!(rel_idx, *selected);
                debug_assert_eq!(new_selected, rel_selected);
                *selected = new_selected;
            }
        }
    }

    /// Returns the tightest window-local range `first..last + 1` enclosing all
    /// selected rows, or `None` when empty.
    pub(crate) fn selected_bounds(&self) -> Option<Range<usize>> {
        match self {
            Self::All(0) | Self::None(_) => None,
            Self::All(n) => Some(0..*n),
            Self::Mask { words, .. } => {
                let first_w = words.iter().position(|&w| w != 0)?;
                let last_w = words.iter().rposition(|&w| w != 0)?;
                let start = first_w * 64 + words[first_w].trailing_zeros() as usize;
                let end = last_w * 64 + (64 - words[last_w].leading_zeros() as usize);
                Some(start..end)
            }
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
            Self::Mask { words, .. } => {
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

    /// Converts this window selection into a [`BooleanBuffer`] of length
    /// `self.len()`.
    #[cfg(any(test, not(target_endian = "little")))]
    pub(crate) fn to_boolean_buffer(&self) -> BooleanBuffer {
        match self {
            Self::All(n) => BooleanBuffer::new_set(*n),
            Self::None(n) => BooleanBuffer::new_unset(*n),
            Self::Mask { words, len, .. } => {
                let mut bytes = Vec::with_capacity(words.len() * 8);
                for &w in words {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                BooleanBuffer::new(Buffer::from_vec(bytes), 0, *len)
            }
        }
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
            Self::Mask { words, .. } => {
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
            } => Some(MaskSlice {
                words,
                bit_offset: 0,
                len: *len,
                selected: *selected,
            }),
            Self::All(_) | Self::None(_) => None,
        }
    }
}

/// Zero-allocation bit-sliced view over a [`WindowSelection::Mask`]'s packed
/// 64-bit words for per-page selective decoding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MaskSlice<'a> {
    words: &'a [u64],
    bit_offset: usize,
    len: usize,
    selected: usize,
}

impl MaskSlice<'_> {
    /// Views these native words in Arrow's little-endian bit order.
    #[cfg(target_endian = "little")]
    #[inline]
    pub(crate) fn bit_chunks(&self) -> BitChunks<'_> {
        BitChunks::new(self.words.to_byte_slice(), self.bit_offset, self.len)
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
        debug_assert!(rel < self.len);
        let width = (self.len - rel).min(64);
        let abs = self.bit_offset + rel;
        let wi = abs / 64;
        let bi = abs % 64;
        let lo = self.words[wi] >> bi;
        let hi = if bi != 0 && wi + 1 < self.words.len() {
            self.words[wi + 1] << (64 - bi)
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

    /// Returns the subslice covering `offset..offset + len` (clamped).
    pub(crate) fn subslice(&self, offset: usize, len: usize) -> Self {
        let start = offset.min(self.len);
        let actual_len = len.min(self.len - start);
        if actual_len == 0 {
            return Self {
                words: self.words,
                bit_offset: self.bit_offset + start,
                len: 0,
                selected: 0,
            };
        }
        let mut s = Self {
            words: self.words,
            bit_offset: self.bit_offset + start,
            len: actual_len,
            selected: 0,
        };
        let mut count = 0usize;
        let mut pos = 0usize;
        while pos < actual_len {
            let (w, width) = s.word_at(pos);
            count += w.count_ones() as usize;
            pos += width;
        }
        s.selected = count;
        s
    }

    /// Tightest range `first..last + 1` enclosing all selected rows in this
    /// slice, or `None` if empty.
    pub(crate) fn selected_bounds(&self) -> Option<Range<usize>> {
        if self.selected == 0 {
            return None;
        }
        let mut first = None;
        let mut last = 0usize;
        let mut pos = 0usize;
        while pos < self.len {
            let (w, width) = self.word_at(pos);
            if w != 0 {
                if first.is_none() {
                    first = Some(pos + w.trailing_zeros() as usize);
                }
                last = pos + (64 - w.leading_zeros() as usize);
            }
            pos += width;
        }
        first.map(|s| s..last)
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
                let mut m = w;
                for _ in 1..left {
                    m &= m - 1;
                }
                return pos + m.trailing_zeros() as usize + 1;
            }
            left -= ones;
            pos += width;
        }
        self.len
    }

    /// Materializes this slice as a [`WindowSelection`] (used only on fallback
    /// compaction paths).
    pub(crate) fn to_window_selection(self) -> WindowSelection {
        if self.selected == 0 {
            return WindowSelection::None(self.len);
        }
        if self.selected == self.len {
            return WindowSelection::All(self.len);
        }
        let mut out_words = Vec::with_capacity(self.len.div_ceil(64));
        let mut pos = 0usize;
        while pos < self.len {
            let (w, width) = self.word_at(pos);
            out_words.push(w);
            pos += width;
        }
        WindowSelection::from_words(out_words, self.len, self.selected)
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

/// A forward streaming cursor advancing over a [`RowSelection`] in
/// row-group-local windows.
///
/// Tracks both the row-group-local coordinate of the next unconsumed row
/// (`orig_row_cursor`) and the count of selected rows already yielded before
/// that position (`selected_ordinal`).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "borrowed cursor variant; OwnedSelectionCursor drives RowGroupDecoder"
    )
)]
#[derive(Debug, Clone)]
pub(crate) struct SelectionCursor<'a> {
    runs: Runs<'a>,
    total_rows: usize,
    orig_row_cursor: usize,
    selected_ordinal: usize,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "borrowed cursor variant; OwnedSelectionCursor drives RowGroupDecoder"
    )
)]
impl<'a> SelectionCursor<'a> {
    /// Creates a cursor positioned at row 0 of `selection`.
    pub(crate) fn new(selection: &'a RowSelection) -> Self {
        Self {
            runs: Runs::new(&selection.selectors),
            total_rows: selection.total,
            orig_row_cursor: 0,
            selected_ordinal: 0,
        }
    }

    /// Row-group-local row index of the next row to be consumed.
    #[inline]
    pub(crate) fn orig_row_cursor(&self) -> usize {
        self.orig_row_cursor
    }

    /// Number of selected rows yielded before [`Self::orig_row_cursor`].
    #[inline]
    pub(crate) fn selected_ordinal(&self) -> usize {
        self.selected_ordinal
    }

    /// Number of row-group-local rows remaining to be consumed.
    #[inline]
    pub(crate) fn remaining_rows(&self) -> usize {
        self.total_rows - self.orig_row_cursor
    }

    /// Whether all rows of the underlying [`RowSelection`] have been consumed.
    #[inline]
    pub(crate) fn is_finished(&self) -> bool {
        self.orig_row_cursor == self.total_rows
    }

    /// Consumes up to `max_len` row-group-local rows and returns them as a
    /// [`WindowSelection`], advancing both `orig_row_cursor` and
    /// `selected_ordinal`.
    pub(crate) fn take_window(&mut self, max_len: usize) -> WindowSelection {
        let len = max_len.min(self.remaining_rows());
        if len == 0 {
            return WindowSelection::None(0);
        }
        // Fast path: the entire window lies inside a single uniform run.
        if self.runs.peek().is_some_and(|avail| avail >= len) {
            let (n, selected) = self.runs.take(len).expect("peek confirmed availability");
            debug_assert_eq!(n, len);
            self.orig_row_cursor += len;
            return if selected {
                self.selected_ordinal += len;
                WindowSelection::All(len)
            } else {
                WindowSelection::None(len)
            };
        }

        let mut words = vec![0u64; len.div_ceil(64)];
        let mut pos = 0usize;
        let mut selected = 0usize;
        while pos < len {
            let (n, is_sel) = self
                .runs
                .take(len - pos)
                .expect("remaining_rows tracks total run length");
            if is_sel {
                set_bit_range(&mut words, pos, n);
                selected += n;
            }
            pos += n;
        }
        self.orig_row_cursor += len;
        self.selected_ordinal += selected;
        WindowSelection::from_words(words, len, selected)
    }
}

/// Owned, `Send + 'static` forward streaming cursor advancing over a
/// [`RowSelection`] in row-group-local windows.
#[derive(Debug, Clone)]
pub(crate) struct OwnedSelectionCursor {
    selectors: Vec<RowSelector>,
    run_idx: usize,
    taken: usize,
    total_rows: usize,
    total_selected: usize,
    orig_row_cursor: usize,
    selected_ordinal: usize,
}

impl OwnedSelectionCursor {
    /// Creates a cursor positioned at row 0 of `selection`.
    pub(crate) fn new(selection: RowSelection) -> Self {
        Self {
            total_rows: selection.total,
            total_selected: selection.selected,
            selectors: selection.selectors,
            run_idx: 0,
            taken: 0,
            orig_row_cursor: 0,
            selected_ordinal: 0,
        }
    }

    /// Number of row-group-local rows remaining to be consumed.
    #[inline]
    pub(crate) fn remaining_rows(&self) -> usize {
        self.total_rows - self.orig_row_cursor
    }

    /// Number of selected rows remaining to be consumed.
    #[inline]
    pub(crate) fn remaining_selected(&self) -> usize {
        self.total_selected - self.selected_ordinal
    }

    /// Whether all rows of the underlying [`RowSelection`] have been consumed.
    #[inline]
    pub(crate) fn is_finished(&self) -> bool {
        self.orig_row_cursor == self.total_rows
    }

    /// Whether all remaining selected rows form a single contiguous run
    /// starting immediately at `orig_row_cursor` (followed only by skips, if
    /// any).
    #[inline]
    pub(crate) fn is_remaining_contiguous(&self) -> bool {
        let Some(first) = self.selectors.get(self.run_idx) else {
            return true;
        };
        if first.skip {
            return self.selectors[self.run_idx + 1..].iter().all(|r| r.skip);
        }
        self.selectors[self.run_idx + 1..].iter().all(|r| r.skip)
    }

    /// Marks the entire remaining selection as consumed in O(1) without
    /// allocating a bitmask.
    #[inline]
    pub(crate) fn finish(&mut self) {
        self.run_idx = self.selectors.len();
        self.taken = 0;
        self.orig_row_cursor = self.total_rows;
        self.selected_ordinal = self.total_selected;
    }

    /// Consumes up to `max_len` row-group-local rows and returns them as a
    /// [`WindowSelection`], advancing `orig_row_cursor` and `selected_ordinal`.
    pub(crate) fn take_window(&mut self, max_len: usize) -> WindowSelection {
        let len = max_len.min(self.remaining_rows());
        if len == 0 {
            return WindowSelection::None(0);
        }
        // Fast path: the entire window lies inside a single uniform run.
        if let Some(run) = self.selectors.get(self.run_idx) {
            let avail = run.count - self.taken;
            if avail >= len {
                let selected = !run.skip;
                self.taken += len;
                if self.taken == run.count {
                    self.run_idx += 1;
                    self.taken = 0;
                }
                self.orig_row_cursor += len;
                return if selected {
                    self.selected_ordinal += len;
                    WindowSelection::All(len)
                } else {
                    WindowSelection::None(len)
                };
            }
        }

        let mut words = vec![0u64; len.div_ceil(64)];
        let mut pos = 0usize;
        let mut selected = 0usize;
        while pos < len {
            let run = self.selectors[self.run_idx];
            let n = (run.count - self.taken).min(len - pos);
            self.taken += n;
            if self.taken == run.count {
                self.run_idx += 1;
                self.taken = 0;
            }
            if !run.skip {
                set_bit_range(&mut words, pos, n);
                selected += n;
            }
            pos += n;
        }
        self.orig_row_cursor += len;
        self.selected_ordinal += selected;
        WindowSelection::from_words(words, len, selected)
    }

    /// Consumes up to `max_len` row-group-local rows, stopping before any
    /// internal skipped run `gap_start..gap_end` for which `stop_at_skip`
    /// returns `true` (provided at least one row precedes that skip run).
    pub(crate) fn take_window_stopping_at(
        &mut self,
        max_len: usize,
        mut stop_at_skip: impl FnMut(Range<usize>) -> bool,
    ) -> WindowSelection {
        let mut cap = max_len.min(self.remaining_rows());
        if cap == 0 {
            return WindowSelection::None(0);
        }
        let mut idx = self.run_idx;
        let mut taken = self.taken;
        let mut pos = 0usize;
        while pos < cap
            && let Some(run) = self.selectors.get(idx)
        {
            let avail = run.count - taken;
            let rg_run_start = self.orig_row_cursor + pos;
            if run.skip && pos > 0 && stop_at_skip(rg_run_start..rg_run_start + avail) {
                cap = pos;
                break;
            }
            pos = pos.saturating_add(avail).min(cap);
            idx += 1;
            taken = 0;
        }
        self.take_window(cap)
    }

    /// Peeks the row-group-local bounding span of the next selected window of
    /// at most `max_len` rows without mutating cursor state, skipping leading
    /// unselected runs and stopping before any internal skipped run where
    /// `stop_at_skip` returns `true`.
    pub(crate) fn peek_next_selected_range(
        &self,
        max_len: usize,
        mut stop_at_skip: impl FnMut(Range<usize>) -> bool,
    ) -> Option<Range<usize>> {
        if max_len == 0 || self.is_finished() {
            return None;
        }
        let mut idx = self.run_idx;
        let mut taken = self.taken;
        let mut rg_pos = self.orig_row_cursor;

        // Skip leading unselected runs without mutating `self`.
        while let Some(run) = self.selectors.get(idx) {
            if !run.skip {
                break;
            }
            rg_pos += run.count - taken;
            idx += 1;
            taken = 0;
        }
        if idx >= self.selectors.len() {
            return None;
        }

        let start = rg_pos;
        let mut last_selected_end = start;
        let mut pos = 0usize;
        while pos < max_len
            && let Some(run) = self.selectors.get(idx)
        {
            let avail = run.count - taken;
            let rg_run_start = start + pos;
            if run.skip && pos > 0 && stop_at_skip(rg_run_start..rg_run_start + avail) {
                break;
            }
            let take = avail.min(max_len - pos);
            if !run.skip && take > 0 {
                last_selected_end = rg_run_start + take;
            }
            pos += take;
            idx += 1;
            taken = 0;
        }
        (last_selected_end > start).then_some(start..last_selected_end)
    }

    /// Advances the cursor past any leading skipped runs without allocating a
    /// bitmask, returning the number of skipped rows.
    pub(crate) fn take_leading_skip(&mut self) -> usize {
        let mut skipped = 0usize;
        while let Some(run) = self.selectors.get(self.run_idx) {
            if !run.skip {
                break;
            }
            let n = run.count - self.taken;
            self.run_idx += 1;
            self.taken = 0;
            self.orig_row_cursor += n;
            skipped += n;
        }
        skipped
    }

    /// Returns the row-group-local bounding span `[first_selected..last_selected_end)`
    /// of all selected rows in `selection`, or `0..0` if none are selected.
    pub(crate) fn selected_bounds(selection: &RowSelection) -> Range<usize> {
        let mut pos = 0usize;
        let mut start: Option<usize> = None;
        let mut end = 0usize;
        for sel in selection.selectors() {
            if !sel.skip && sel.count > 0 {
                if start.is_none() {
                    start = Some(pos);
                }
                end = pos + sel.count;
            }
            pos += sel.count;
        }
        start.map_or(0..0, |s| s..end)
    }
}
