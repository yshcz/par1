//! Borrowed word-aligned bitmask slice ([`MaskSlice`]) for page-level and
//! window-level selection queries.

use std::ops::Range;

use par1_ir::bit::BitChunks;
use par1_ir::column::Scalar;

use super::{WindowSelection, tail_mask};

/// Zero-allocation bit-sliced view over a [`WindowSelection::Mask`]'s packed
/// 64-bit words for per-page selective decoding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MaskSlice<'a> {
    pub(super) words: &'a [u64],
    pub(super) bit_offset: usize,
    pub(super) len: usize,
    pub(super) selected: usize,
}

impl MaskSlice<'_> {
    /// Borrows the words directly on targets where native byte order matches
    /// the little-endian bitmap layout.
    #[cfg(target_endian = "little")]
    #[inline]
    pub(crate) fn bit_chunks(&self) -> BitChunks<'_> {
        BitChunks::new(Scalar::as_bytes(self.words), self.bit_offset, self.len)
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
