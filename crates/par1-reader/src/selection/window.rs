//! Micro-level packed bitmask selection ([`WindowSelection`]) and index
//! iterators ([`WindowIndices`]) for row-window execution.

use std::ops::Range;

#[cfg(test)]
use arrow_buffer::BooleanBuffer;
use par1_ir::BitBuf;
use par1_ir::BitSlice;
use par1_ir::bit::{BitChunks, read_u64_le};
use par1_ir::bitmap::{BitBuilder, BitWriter, BitWriterOp};
use par1_kernel::dispatch::{CpuToken, KernelRunner, dispatch_tiers};

use super::mask::{MaskSlice, tail_mask};
use super::view::{SelectionRuns, SelectionView};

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

/// Reads at least `count` (`1 <= count <= 64`) LSB-first bits from `data`
/// starting at `bit_offset`; bits at positions `>= count` are unspecified.
///
/// Caller must ensure `bit_offset + count <= data.len() * 8`.
#[inline(always)]
fn read_unmasked_bits64(data: &[u8], bit_offset: usize, count: usize) -> u64 {
    debug_assert!((1..=64).contains(&count));
    debug_assert!(bit_offset + count <= data.len() * 8);
    let byte = bit_offset >> 3;
    let shift = (bit_offset & 7) as u32;
    if let Some(chunk) = data.get(byte..).and_then(<[u8]>::first_chunk::<8>) {
        let mut raw = u64::from_le_bytes(*chunk) >> shift;
        if shift as usize + count > 64 {
            raw |= u64::from(data[byte + 8]) << (64 - shift);
        }
        raw
    } else {
        read_u64_le(data, byte) >> shift
    }
}

struct AndMaskReturningRelative<'a> {
    words: &'a mut [u64],
    first_w: usize,
    prev_selected: usize,
    mask_bytes: &'a [u8],
    mask_offset: usize,
    span_len: usize,
    rel_bits: &'a mut BitBuilder,
}

#[inline(always)]
fn apply_and_mask_word<T: CpuToken>(
    token: T,
    w: &mut u64,
    m: u64,
    writer: &mut BitWriter<'_, true>,
) {
    let prev_w = *w;
    if prev_w == 0 {
        return;
    }
    let kept = prev_w & m;
    *w = kept;
    let prev_ones = prev_w.count_ones() as usize;
    if kept == prev_w {
        writer.push_ones(prev_ones);
    } else if kept == 0 {
        writer.push_zeros(prev_ones);
    } else {
        let rel_word = token.pext_u64(kept, prev_w);
        writer.push(rel_word, prev_ones);
    }
}

struct AndMaskRelOp<'a, T> {
    token: T,
    words: &'a mut [u64],
    mask_bytes: &'a [u8],
    mask_offset: usize,
    span_len: usize,
}

impl<T: CpuToken> BitWriterOp<true> for AndMaskRelOp<'_, T> {
    type Output = usize;
    type Error = par1_ir::IrError;

    #[inline(always)]
    fn run(self, writer: &mut BitWriter<'_, true>) -> par1_ir::Result<usize> {
        let chunks = BitChunks::new(self.mask_bytes, self.mask_offset, self.span_len);
        for (w, m) in self.words.iter_mut().zip(chunks.iter()) {
            apply_and_mask_word(self.token, w, m, writer);
        }
        let rem = chunks.remainder_len();
        if rem > 0 {
            let last = self.words.last_mut().expect("non-empty word span");
            apply_and_mask_word(
                self.token,
                last,
                chunks.remainder_bits() & tail_mask(rem),
                writer,
            );
        }
        Ok(writer.ones())
    }
}

impl KernelRunner for AndMaskReturningRelative<'_> {
    type Output = (usize, usize, usize);

    #[inline(always)]
    fn run<T: CpuToken>(self, token: T) -> (usize, usize, usize) {
        let new_selected = self.rel_bits.append_counted_op(
            self.prev_selected,
            AndMaskRelOp {
                token,
                words: &mut *self.words,
                mask_bytes: self.mask_bytes,
                mask_offset: self.mask_offset,
                span_len: self.span_len,
            },
        );
        if new_selected == 0 {
            (0, 0, 0)
        } else {
            let (rel_first, rel_last) = words_bounds(self.words);
            (
                new_selected,
                self.first_w * 64 + rel_first,
                self.first_w * 64 + rel_last,
            )
        }
    }
}

struct CompactMaskOp<'a, T> {
    token: T,
    words: &'a [u64],
    mask_bytes: &'a [u8],
    mask_offset: usize,
    span_len: usize,
}

#[inline(always)]
fn compact_mask_word<T: CpuToken>(token: T, sel_w: u64, m: u64, writer: &mut BitWriter<'_, true>) {
    if sel_w == 0 {
        return;
    }
    let kept = sel_w & m;
    let ones = sel_w.count_ones() as usize;
    if kept == sel_w {
        writer.push_ones(ones);
    } else if kept == 0 {
        writer.push_zeros(ones);
    } else {
        writer.push(token.pext_u64(kept, sel_w), ones);
    }
}

impl<T: CpuToken> BitWriterOp<true> for CompactMaskOp<'_, T> {
    type Output = ();
    type Error = par1_ir::IrError;

    #[inline(always)]
    fn run(self, writer: &mut BitWriter<'_, true>) -> par1_ir::Result<()> {
        let chunks = BitChunks::new(self.mask_bytes, self.mask_offset, self.span_len);
        for (&sel_w, m) in self.words.iter().zip(chunks.iter()) {
            compact_mask_word(self.token, sel_w, m, writer);
        }
        let rem = chunks.remainder_len();
        if rem > 0 {
            let last = *self.words.last().expect("non-empty word span");
            compact_mask_word(
                self.token,
                last,
                chunks.remainder_bits() & tail_mask(rem),
                writer,
            );
        }
        Ok(())
    }
}

struct CompactMask<'a> {
    words: &'a [u64],
    selected: usize,
    mask_bytes: &'a [u8],
    mask_offset: usize,
    span_len: usize,
    rel_bits: &'a mut BitBuilder,
}

impl KernelRunner for CompactMask<'_> {
    type Output = ();

    #[inline(always)]
    fn run<T: CpuToken>(self, token: T) {
        self.rel_bits.append_counted_op(
            self.selected,
            CompactMaskOp {
                token,
                words: self.words,
                mask_bytes: self.mask_bytes,
                mask_offset: self.mask_offset,
                span_len: self.span_len,
            },
        );
    }
}

struct AndRelative<'a> {
    words: &'a mut [u64],
    first_w: usize,
    rel_bytes: &'a [u8],
    rel_offset: usize,
}

impl KernelRunner for AndRelative<'_> {
    type Output = (usize, usize, usize);

    #[inline(always)]
    fn run<T: CpuToken>(self, token: T) -> (usize, usize, usize) {
        let mut rel_pos = self.rel_offset;
        for word in self.words.iter_mut() {
            let w = *word;
            if w == 0 {
                continue;
            }
            let ones = w.count_ones() as usize;
            let src = read_unmasked_bits64(self.rel_bytes, rel_pos, ones);
            rel_pos += ones;
            *word = if !T::HAS_FAST_BMI2 && w == u64::MAX {
                src
            } else {
                token.pdep_u64(src, w)
            };
        }
        let (rel_first, rel_last) = words_bounds(self.words);
        (
            self.first_w * 64 + rel_first,
            self.first_w * 64 + rel_last,
            rel_pos,
        )
    }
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
    pub(super) fn from_words(words: Vec<u64>, len: usize, selected: usize) -> Self {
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
            BitSlice::try_new(mask.values(), mask.offset(), mask.len())
                .expect("Arrow bitmap bounds"),
        )
    }

    /// Builds a window from the logical bits of a borrowed mask in a single
    /// pass, avoiding allocation when the mask is all-zero or all-one.
    pub(crate) fn from_mask(mask: BitSlice<'_>) -> Self {
        let len = mask.len();
        if len == 0 {
            return Self::None(0);
        }

        match mask.known_valid_count() {
            Some(0) => return Self::None(len),
            Some(n) if n == len => return Self::All(len),
            _ => {}
        }

        let chunks = BitChunks::new(mask.bytes(), mask.offset(), len);
        let num_words = len.div_ceil(64);
        let mut words: Option<Vec<u64>> = None;
        let mut prefix_all_ones: Option<bool> = None;
        let mut selected = 0usize;
        let mut first_set = usize::MAX;
        let mut last_set = 0usize;

        for (wi, w) in chunks.iter().enumerate() {
            if let Some(vec) = &mut words {
                if w != 0 {
                    if first_set == usize::MAX {
                        first_set = wi * 64 + w.trailing_zeros() as usize;
                    }
                    last_set = wi * 64 + (63 - w.leading_zeros() as usize);
                    selected += w.count_ones() as usize;
                }
                vec.push(w);
                continue;
            }
            let uniform = if w == 0 {
                Some(false)
            } else if w == u64::MAX {
                Some(true)
            } else {
                None
            };
            match (prefix_all_ones, uniform) {
                (None, Some(is_one)) => {
                    prefix_all_ones = Some(is_one);
                    if is_one {
                        selected += 64;
                        first_set = 0;
                        last_set = 63;
                    }
                }
                (Some(prev), Some(is_one)) if prev == is_one => {
                    if is_one {
                        selected += 64;
                        last_set = wi * 64 + 63;
                    }
                }
                _ => {
                    let mut vec = Vec::with_capacity(num_words);
                    let fill = if prefix_all_ones == Some(true) {
                        u64::MAX
                    } else {
                        0
                    };
                    vec.resize(wi, fill);
                    if w != 0 {
                        if first_set == usize::MAX {
                            first_set = wi * 64 + w.trailing_zeros() as usize;
                        }
                        last_set = wi * 64 + (63 - w.leading_zeros() as usize);
                        selected += w.count_ones() as usize;
                    }
                    vec.push(w);
                    words = Some(vec);
                }
            }
        }

        let rem = chunks.remainder_len();
        if rem > 0 {
            let full_rem = tail_mask(rem);
            let w = chunks.remainder_bits() & full_rem;
            let wi = num_words - 1;
            if let Some(vec) = &mut words {
                if w != 0 {
                    if first_set == usize::MAX {
                        first_set = wi * 64 + w.trailing_zeros() as usize;
                    }
                    last_set = wi * 64 + (63 - w.leading_zeros() as usize);
                    selected += w.count_ones() as usize;
                }
                vec.push(w);
            } else {
                let uniform = if w == 0 {
                    Some(false)
                } else if w == full_rem {
                    Some(true)
                } else {
                    None
                };
                match (prefix_all_ones, uniform) {
                    (None | Some(false), Some(false)) => return Self::None(len),
                    (None | Some(true), Some(true)) => return Self::All(len),
                    _ => {
                        let mut vec = Vec::with_capacity(num_words);
                        let fill = if prefix_all_ones == Some(true) {
                            u64::MAX
                        } else {
                            0
                        };
                        vec.resize(wi, fill);
                        if w != 0 {
                            if first_set == usize::MAX {
                                first_set = wi * 64 + w.trailing_zeros() as usize;
                            }
                            last_set = wi * 64 + (63 - w.leading_zeros() as usize);
                            selected += w.count_ones() as usize;
                        }
                        vec.push(w);
                        words = Some(vec);
                    }
                }
            }
        }

        match words {
            None => match prefix_all_ones {
                Some(true) => Self::All(len),
                _ => Self::None(len),
            },
            Some(words) => Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            },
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
        self.as_view().avg_run_len()
    }

    /// Intersects `self` in-place with a window-local `mask` of length
    /// `self.len()`.
    pub(crate) fn and_mask(&mut self, mask: BitSlice<'_>) {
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
    pub(crate) fn and_mask_returning_relative(&mut self, mask: BitSlice<'_>) -> Self {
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
                let mut rel_bits = BitBuilder::new(prev_selected);
                let first_w = *first_set / 64;
                let last_w = *last_set / 64;
                let span_len = (*len).min((last_w + 1) * 64) - first_w * 64;
                let (new_selected, new_first, new_last) = dispatch_tiers!(
                    AndMaskReturningRelative {
                        words: &mut words[first_w..=last_w],
                        first_w,
                        prev_selected,
                        mask_bytes: mask.bytes(),
                        mask_offset: mask.offset() + first_w * 64,
                        span_len,
                        rel_bits: &mut rel_bits,
                    };
                    Avx2FastBmi2, Popcnt, Baseline
                );
                if new_selected == 0 {
                    *self = Self::None(*len);
                    Self::None(prev_selected)
                } else if new_selected == prev_selected {
                    Self::All(prev_selected)
                } else {
                    *selected = new_selected;
                    *first_set = new_first;
                    *last_set = new_last;
                    Self::from_mask(rel_bits.finish_bit_buf().mask())
                }
            }
        }
    }

    /// Compacts a window-local `mask` (length `self.len()`) onto the selected
    /// rows of `self`, returning a relative [`BitBuf`] of length
    /// `self.selected_count()` without mutating `self`.
    pub(crate) fn compact_mask(&self, mask: BitSlice<'_>) -> BitBuf {
        assert_eq!(
            mask.len(),
            self.len(),
            "WindowSelection::compact_mask length mismatch"
        );
        match self {
            Self::None(_) => BitBuilder::new(0).finish_bit_buf(),
            Self::All(len) => {
                let mut bb = BitBuilder::new(*len);
                let chunks = BitChunks::new(mask.bytes(), mask.offset(), *len);
                for w in &chunks {
                    bb.append_word(w, 64);
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    bb.append_word(chunks.remainder_bits() & tail_mask(rem), rem);
                }
                bb.finish_bit_buf()
            }
            Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            } => {
                let first_w = *first_set / 64;
                let last_w = *last_set / 64;
                let span_len = (*len).min((last_w + 1) * 64) - first_w * 64;
                let mut rel_bits = BitBuilder::new(*selected);
                dispatch_tiers!(
                    CompactMask {
                        words: &words[first_w..=last_w],
                        selected: *selected,
                        mask_bytes: mask.bytes(),
                        mask_offset: mask.offset() + first_w * 64,
                        span_len,
                        rel_bits: &mut rel_bits,
                    };
                    Avx2FastBmi2, Popcnt, Baseline
                );
                rel_bits.finish_bit_buf()
            }
        }
    }

    /// Intersects `self` in-place with `relative`, where `relative` has length
    /// `self.selected_count()` and bit `k` corresponds to the `k`-th currently
    /// selected row of `self`.
    pub(crate) fn and_relative(&mut self, relative: BitSlice<'_>) {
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
                let first_w = *first_set / 64;
                let last_w = *last_set / 64;
                let (new_first, new_last, rel_end) = dispatch_tiers!(
                    AndRelative {
                        words: &mut words[first_w..=last_w],
                        first_w,
                        rel_bytes: relative.bytes(),
                        rel_offset: relative.offset(),
                    };
                    Avx2FastBmi2, Popcnt, Baseline
                );
                debug_assert_eq!(rel_end - relative.offset(), *selected);
                debug_assert_eq!(
                    words.iter().map(|w| w.count_ones() as usize).sum::<usize>(),
                    rel_selected
                );
                *selected = rel_selected;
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
        match self.as_view() {
            SelectionView::All(_) => true,
            SelectionView::Empty(_) => false,
            SelectionView::Mask(mask) => mask.any_in(start, end - start),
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
    pub(crate) fn iter_runs(&self) -> SelectionRuns<'_> {
        self.as_view().iter_runs()
    }

    /// Iterates selected runs within the first `rows` positions, without
    /// scanning or copying the rest of the selection bitmap.
    pub(crate) fn iter_runs_in_prefix(&self, rows: usize) -> SelectionRuns<'_> {
        self.as_view().iter_runs_in_prefix(rows)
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
    #[cfg(test)]
    pub(crate) fn to_mask(&self) -> BitBuf {
        let mut builder = BitBuilder::new(self.len());
        match self {
            Self::All(n) | Self::None(n) => {
                builder.append_n(*n, matches!(self, Self::All(_)));
            }
            Self::Mask { words, len, .. } => {
                builder
                    .try_append_words(words, *len)
                    .expect("window fits its bitmap");
            }
        }
        builder.finish_bit_buf()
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
        match self.as_view() {
            SelectionView::All(_) => set_bit_range(&mut words, skip_selected, keep),
            SelectionView::Mask(_) => {
                for idx in self.selected_indices().skip(skip_selected).take(keep) {
                    words[idx / 64] |= 1u64 << (idx % 64);
                }
            }
            SelectionView::Empty(_) => unreachable!("empty selection returned above"),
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

    /// Borrows this window as a normalized zero-allocation [`SelectionView`],
    /// folding `All(0)` into [`SelectionView::Empty`]`(0)`.
    #[inline]
    pub(crate) fn as_view(&self) -> SelectionView<'_> {
        match self {
            Self::All(n) => SelectionView::all(*n),
            Self::None(n) => SelectionView::Empty(*n),
            Self::Mask {
                words,
                len,
                selected,
                first_set,
                last_set,
            } => SelectionView::Mask(MaskSlice {
                words,
                bit_offset: 0,
                len: *len,
                selected: *selected,
                first_set: *first_set,
                last_set: *last_set,
            }),
        }
    }

    /// Borrows the packed bitmask as a zero-allocation [`MaskSlice`] when
    /// `self` is [`Self::Mask`], or `None` for [`Self::All`] / [`Self::None`].
    #[inline]
    pub(crate) fn as_mask_slice(&self) -> Option<MaskSlice<'_>> {
        match self.as_view() {
            SelectionView::Mask(mask) => Some(mask),
            SelectionView::Empty(_) | SelectionView::All(_) => None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use par1_ir::bit::{get_bit, set_bit};

    fn make_bits(flags: &[bool], bit_offset: usize) -> Vec<u8> {
        let mut bytes = vec![0xA5u8; (bit_offset + flags.len()).div_ceil(8) + 1];
        for (i, &b) in flags.iter().enumerate() {
            set_bit(&mut bytes, bit_offset + i, b);
        }
        bytes
    }

    #[test]
    fn and_relative_and_returning_relative_match_scalar_across_offsets() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_bool = |num: u64, den: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) % den < num
        };
        for len in [1usize, 7, 63, 64, 65, 128, 195, 321] {
            for bit_off in [0usize, 1, 7, 13, 63, 65] {
                for (lead_zero, trail_zero) in [(0, 0), (64.min(len / 2), 64.min(len / 2))] {
                    let base_flags: Vec<bool> = (0..len)
                        .map(|i| {
                            if i < lead_zero || i >= len - trail_zero {
                                false
                            } else if i / 64 == 1 && len > 192 {
                                true
                            } else {
                                next_bool(3, 7)
                            }
                        })
                        .collect();
                    let base_bytes = make_bits(&base_flags, bit_off);
                    let base_slice = BitSlice::try_new(&base_bytes, bit_off, len).unwrap();
                    let base_sel = WindowSelection::from_mask(base_slice);
                    let sel_count = base_sel.selected_count();

                    // Test and_relative.
                    let rel_flags: Vec<bool> = (0..sel_count).map(|_| next_bool(2, 5)).collect();
                    let rel_bytes = make_bits(&rel_flags, bit_off);
                    let rel_slice = BitSlice::try_new(&rel_bytes, bit_off, sel_count).unwrap();
                    let mut got = base_sel.clone();
                    got.and_relative(rel_slice);

                    let mut want_flags = vec![false; len];
                    let mut r = 0;
                    for i in 0..len {
                        if base_flags[i] {
                            want_flags[i] = rel_flags[r];
                            r += 1;
                        }
                    }
                    let want_bytes = make_bits(&want_flags, 0);
                    let want_sel =
                        WindowSelection::from_mask(BitSlice::try_new(&want_bytes, 0, len).unwrap());
                    assert_eq!(got, want_sel, "and_relative len={len} off={bit_off}");
                    if let Some(m) = got.as_mask_slice() {
                        for (i, &w) in want_flags.iter().enumerate() {
                            assert_eq!(m.bit(i), w);
                        }
                    }

                    // Test and_mask_returning_relative.
                    let other_flags: Vec<bool> = (0..len).map(|_| next_bool(3, 5)).collect();
                    let other_bytes = make_bits(&other_flags, bit_off);
                    let other_slice = BitSlice::try_new(&other_bytes, bit_off, len).unwrap();
                    let mut got_and = base_sel.clone();
                    let got_rel = got_and.and_mask_returning_relative(other_slice);

                    let want_and_flags: Vec<bool> =
                        (0..len).map(|i| base_flags[i] && other_flags[i]).collect();
                    let want_rel_flags: Vec<bool> = (0..len)
                        .filter(|&i| base_flags[i])
                        .map(|i| other_flags[i])
                        .collect();
                    let wa_bytes = make_bits(&want_and_flags, 0);
                    let wr_bytes = make_bits(&want_rel_flags, 0);
                    assert_eq!(
                        got_and,
                        WindowSelection::from_mask(BitSlice::try_new(&wa_bytes, 0, len).unwrap()),
                        "and_mask len={len} off={bit_off}"
                    );
                    assert_eq!(
                        got_rel,
                        WindowSelection::from_mask(
                            BitSlice::try_new(&wr_bytes, 0, want_rel_flags.len()).unwrap()
                        ),
                        "ret_rel len={len} off={bit_off}"
                    );
                    let got_compact = base_sel.compact_mask(other_slice);
                    assert_eq!(
                        WindowSelection::from_mask(got_compact.mask()),
                        WindowSelection::from_mask(
                            BitSlice::try_new(&wr_bytes, 0, want_rel_flags.len()).unwrap()
                        ),
                        "compact_mask len={len} off={bit_off}"
                    );
                    assert!(!get_bit(&[0], 0));
                }
            }
        }
    }
}
