//! Internal row-level selection masks ([`RowSelection`], [`SelectionCursor`],
//! [`WindowSelection`]) representing selected and skipped rows within a single
//! row group.

mod cursor;
mod mask;
mod nullable;
mod view;
mod window;

pub(crate) use cursor::SelectionCursor;
pub(crate) use mask::{MaskSlice, MaskSliceRuns};
pub(crate) use nullable::{
    NullableChunkOp, NullableFilterOp, NullableWord, for_each_nullable_chunk,
    for_each_nullable_filter_chunk,
};
pub(crate) use view::{SelectedIndexChunk, SelectionView};
pub(crate) use window::WindowSelection;

use std::ops::Range;
use std::sync::Arc;

use par1_ir::BitBuf;
#[cfg(test)]
use par1_ir::BitSlice;
use par1_ir::bit::{BitChunks, low_bits, select_nth_set};
use par1_ir::bitmap::{BitBuilder, BitWriter};

/// Representation-aware backing storage of [`RowSelection`].
///
/// Canonical invariants:
/// - `All(len)`: `len > 0` (zero-row selections normalize to `None(0)`).
/// - `None(len)`: any `len >= 0`.
/// - `Range { len, rows }`: `rows.start < rows.end <= len` and not covering `0..len`.
/// - `Ranges { len, rows }`: `rows.len() >= 2`, strictly ascending, non-empty,
///   non-adjacent (`rows[i].end < rows[i + 1].start`), and `rows.last().end <= len`.
/// - `Bitmap(buf)`: `buf.len() > 0`; may retain `BitCount::Unknown` so externally
///   supplied bitmaps are not eagerly scanned.
#[derive(Debug, Clone)]
pub(crate) enum SelectionRepr {
    All(usize),
    None(usize),
    Range {
        len: usize,
        rows: Range<usize>,
    },
    Ranges {
        len: usize,
        rows: Arc<[Range<usize>]>,
    },
    Bitmap(BitBuf),
}

impl Default for SelectionRepr {
    #[inline]
    fn default() -> Self {
        Self::None(0)
    }
}

/// Internal row-group-local selection covering [`total_rows`](Self::total_rows)
/// rows (row 0 is the row group's first row).
///
/// Two selections covering the same length and selecting the same rows compare
/// equal regardless of internal representation. Binary operations accept
/// selections of different lengths: a row past the end of a selection counts
/// as not selected. A selection of zero rows is [`none(0)`](Self::none), which
/// is also [`all(0)`](Self::all) and the default.
#[derive(Debug, Clone, Default)]
pub(crate) struct RowSelection {
    repr: SelectionRepr,
}

impl PartialEq for RowSelection {
    fn eq(&self, other: &Self) -> bool {
        let len = self.total_rows();
        if len != other.total_rows() {
            return false;
        }
        if len == 0 {
            return true;
        }
        match (&self.repr, &other.repr) {
            (SelectionRepr::All(_), SelectionRepr::All(_))
            | (SelectionRepr::None(_), SelectionRepr::None(_)) => true,
            (SelectionRepr::Range { rows: a, .. }, SelectionRepr::Range { rows: b, .. }) => a == b,
            (SelectionRepr::Ranges { rows: a, .. }, SelectionRepr::Ranges { rows: b, .. }) => {
                a == b
            }
            (SelectionRepr::Bitmap(a), SelectionRepr::Bitmap(b)) => bitmap_eq(a, b),
            (SelectionRepr::Bitmap(buf), SelectionRepr::All(_))
            | (SelectionRepr::All(_), SelectionRepr::Bitmap(buf)) => bitmap_all_set(buf, 0..len),
            (SelectionRepr::Bitmap(buf), SelectionRepr::None(_))
            | (SelectionRepr::None(_), SelectionRepr::Bitmap(buf)) => !bitmap_any_set(buf, 0..len),
            (SelectionRepr::Bitmap(buf), SelectionRepr::Range { rows, .. })
            | (SelectionRepr::Range { rows, .. }, SelectionRepr::Bitmap(buf)) => {
                bitmap_eq_ranges(buf, std::slice::from_ref(rows))
            }
            (SelectionRepr::Bitmap(buf), SelectionRepr::Ranges { rows, .. })
            | (SelectionRepr::Ranges { rows, .. }, SelectionRepr::Bitmap(buf)) => {
                bitmap_eq_ranges(buf, rows)
            }
            _ => false,
        }
    }
}

impl Eq for RowSelection {}

impl RowSelection {
    /// All of `num_rows` rows.
    #[inline]
    pub(crate) fn all(num_rows: usize) -> Self {
        if num_rows == 0 {
            Self::none(0)
        } else {
            Self {
                repr: SelectionRepr::All(num_rows),
            }
        }
    }

    /// None of `num_rows` rows.
    #[inline]
    pub(crate) fn none(num_rows: usize) -> Self {
        Self {
            repr: SelectionRepr::None(num_rows),
        }
    }

    /// The single range `range` out of `total_rows`, clamped to `0..total_rows`.
    #[inline]
    pub(crate) fn from_range(total_rows: usize, range: Range<usize>) -> Self {
        let start = range.start;
        let end = range.end.min(total_rows);
        if start >= end {
            Self::none(total_rows)
        } else if start == 0 && end == total_rows {
            Self::all(total_rows)
        } else {
            Self {
                repr: SelectionRepr::Range {
                    len: total_rows,
                    rows: start..end,
                },
            }
        }
    }

    /// Normalizes a pre-validated list of strictly ascending, non-empty,
    /// non-adjacent ranges inside `0..total_rows`.
    pub(crate) fn from_normalized_ranges(total_rows: usize, ranges: Vec<Range<usize>>) -> Self {
        debug_assert!(
            ranges
                .iter()
                .all(|r| r.start < r.end && r.end <= total_rows)
        );
        debug_assert!(ranges.windows(2).all(|w| w[0].end < w[1].start));
        match ranges.len() {
            0 => Self::none(total_rows),
            1 => Self::from_range(total_rows, ranges[0].clone()),
            _ => Self {
                repr: SelectionRepr::Ranges {
                    len: total_rows,
                    rows: Arc::from(ranges),
                },
            },
        }
    }

    /// Wraps an owned [`BitBuf`] without copying or eagerly popcounting.
    ///
    /// Collapses immediately to [`Self::none`] or [`Self::all`] when the
    /// bitmap is empty or already carries a verified all-zero / all-one count.
    #[inline]
    pub(crate) fn from_bit_buf(bits: BitBuf) -> Self {
        let len = bits.len();
        if len == 0 {
            return Self::none(0);
        }
        match bits.known_set_count() {
            Some(0) => Self::none(len),
            Some(n) if n == len => Self::all(len),
            _ => Self {
                repr: SelectionRepr::Bitmap(bits),
            },
        }
    }

    /// Selects every row whose bit in `excluded` is clear (`0`), respecting
    /// `excluded`'s bit offset and length.
    ///
    /// Scans `excluded` at most once and allocates no bitmap when every row
    /// survives (all-zero) or every row is excluded (all-one).
    pub(crate) fn from_excluded_bit_buf(excluded: &BitBuf) -> Self {
        let len = excluded.len();
        if len == 0 {
            return Self::none(0);
        }
        match excluded.known_set_count() {
            Some(0) => return Self::all(len),
            Some(n) if n == len => return Self::none(len),
            _ => {}
        }

        let chunks = BitChunks::new(excluded.bits().as_bytes(), excluded.offset(), len);
        let rem_len = chunks.remainder_len();
        let rem_bits = chunks.remainder_bits();
        let rem_all_ones = low_bits(rem_len as u32);
        let mut iter = chunks.iter();

        let Some(first) = iter.next() else {
            if rem_bits == 0 {
                return Self::all(len);
            }
            if rem_bits == rem_all_ones {
                return Self::none(len);
            }
            let mut builder = BitBuilder::new(len);
            builder.append_counted(len, |w| {
                w.push(!rem_bits, rem_len);
            });
            return Self::from_bit_buf(builder.finish_bit_buf());
        };

        // Fast path for uniform prefixes so all-zero (untouched) and all-one
        // (fully excluded) slices avoid allocating an inverted bitmap.
        let (prefix_fill, prefix_words, diverged_word) = if first == 0 {
            let mut words = 1usize;
            let mut found = None;
            for w in iter.by_ref() {
                if w != 0 {
                    found = Some(w);
                    break;
                }
                words += 1;
            }
            if found.is_none() && rem_bits == 0 {
                return Self::all(len);
            }
            (true, words, found)
        } else if first == u64::MAX {
            let mut words = 1usize;
            let mut found = None;
            for w in iter.by_ref() {
                if w != u64::MAX {
                    found = Some(w);
                    break;
                }
                words += 1;
            }
            if found.is_none() && rem_bits == rem_all_ones {
                return Self::none(len);
            }
            (false, words, found)
        } else {
            (false, 0, Some(first))
        };

        let mut builder = BitBuilder::new(len);
        builder.append_counted(len, |w| {
            if prefix_words > 0 {
                w.fill(prefix_fill, prefix_words * 64);
            }
            if let Some(word) = diverged_word {
                w.push_word(!word);
                for rest in iter {
                    w.push_word(!rest);
                }
            }
            if rem_len > 0 {
                w.push(!rem_bits, rem_len);
            }
        });
        Self::from_bit_buf(builder.finish_bit_buf())
    }

    /// Computes and caches the exact set-bit count of an unverified bitmap
    /// selection once, collapsing all-zero bitmaps to [`Self::none`] and
    /// all-one bitmaps to [`Self::all`] so downstream checks run in O(1).
    pub(crate) fn verify_bitmap(self) -> Self {
        match self.repr {
            SelectionRepr::Bitmap(bits) => Self::from_bit_buf(bits.verify()),
            repr => Self { repr },
        }
    }

    #[cfg(test)]
    pub(crate) fn is_unverified_bitmap(&self) -> bool {
        matches!(&self.repr, SelectionRepr::Bitmap(bits) if bits.known_set_count().is_none())
    }

    /// The rows of `ranges` out of `total_rows`. The ranges may come in any
    /// order and overlap; the parts past `total_rows` are dropped.
    pub(crate) fn from_ranges(
        total_rows: usize,
        ranges: impl IntoIterator<Item = Range<usize>>,
    ) -> Self {
        let ranges: Vec<Range<usize>> = ranges
            .into_iter()
            .map(|r| r.start..r.end.min(total_rows))
            .filter(|r| r.start < r.end)
            .collect();
        Self::from_ranges_vec(total_rows, ranges)
    }

    #[inline(never)]
    fn from_ranges_vec(total_rows: usize, mut ranges: Vec<Range<usize>>) -> Self {
        if ranges.is_empty() {
            return Self::none(total_rows);
        }
        if ranges.len() == 1 {
            return Self::from_range(total_rows, ranges[0].clone());
        }
        par1_ir::sort::sort_by(&mut ranges, |a, b| a.start < b.start);
        let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
        for r in ranges {
            if let Some(last) = merged.last_mut()
                && r.start <= last.end
            {
                last.end = last.end.max(r.end);
            } else {
                merged.push(r);
            }
        }
        Self::from_normalized_ranges(total_rows, merged)
    }

    /// Every row of `0..total_rows` not covered by `ranges`. The ranges may
    /// come in any order and overlap; empty, inverted, or out-of-bounds parts
    /// are ignored.
    pub(crate) fn from_excluded_ranges(
        total_rows: usize,
        ranges: impl IntoIterator<Item = Range<usize>>,
    ) -> Self {
        if total_rows == 0 {
            return Self::none(0);
        }
        let surviving = complement_ranges(ranges.into_iter().collect(), 0usize, total_rows);
        Self::from_normalized_ranges(total_rows, surviving)
    }

    /// Coalesces strictly ascending row-group-local `indices` (`< total_rows`)
    /// into a [`RowSelection`], switching directly to a `Bitmap` once the run
    /// count crosses the 16-byte-per-range vs 1-bit-per-row break-even
    /// (`runs > 1 && runs * 128 > total_rows`).
    pub(crate) fn from_sorted_indices(
        total_rows: usize,
        indices: impl Iterator<Item = usize>,
    ) -> Self {
        Self::from_sorted_indices_with_cap(total_rows, indices).0
    }

    /// Streaming implementation of [`Self::from_sorted_indices`] that also
    /// returns the peak temporary `Vec<Range<usize>>` capacity for tests.
    pub(crate) fn from_sorted_indices_with_cap(
        total_rows: usize,
        mut indices: impl Iterator<Item = usize>,
    ) -> (Self, usize) {
        // Equivalent to keeping `runs <= 1 || runs * 128 <= total_rows`: adding
        // a new disjoint run when `ranges.len() == max_ranges` yields
        // `runs = max_ranges + 1 > 1` with `runs * 128 > total_rows`.
        let max_ranges = (total_rows / 128).max(1);
        let mut ranges: Vec<Range<usize>> = Vec::new();
        while let Some(idx) = indices.next() {
            debug_assert!(idx < total_rows);
            if let Some(last) = ranges.last_mut()
                && last.end == idx
            {
                last.end = idx + 1;
                continue;
            }
            if ranges.len() == max_ranges {
                let max_ranges_cap = ranges.capacity();
                let mut builder = BitBuilder::new(total_rows);
                let mut at = 0usize;
                for r in ranges {
                    builder.append_n(r.start - at, false);
                    builder.append_n(r.len(), true);
                    at = r.end;
                }
                let mut run_start = idx;
                let mut run_end = idx + 1;
                for next_idx in indices {
                    debug_assert!(next_idx >= run_end && next_idx < total_rows);
                    if next_idx != run_end {
                        builder.append_n(run_start - at, false);
                        builder.append_n(run_end - run_start, true);
                        at = run_end;
                        run_start = next_idx;
                    }
                    run_end = next_idx + 1;
                }
                builder.append_n(run_start - at, false);
                builder.append_n(run_end - run_start, true);
                at = run_end;
                builder.append_n(total_rows - at, false);
                return (Self::from_bit_buf(builder.finish_bit_buf()), max_ranges_cap);
            }
            ranges.push(idx..idx + 1);
        }
        let max_ranges_cap = ranges.capacity();
        (
            Self::from_normalized_ranges(total_rows, ranges),
            max_ranges_cap,
        )
    }

    /// Complements strictly ascending row-group-local `excluded` indices
    /// (`< total_rows`) into a [`RowSelection`], switching directly to a
    /// `Bitmap` once the surviving run count crosses the 16-byte-per-range vs
    /// 1-bit-per-row break-even (`runs > 1 && runs * 128 > total_rows`).
    pub(crate) fn from_excluded_sorted_indices(
        total_rows: usize,
        excluded: impl Iterator<Item = usize>,
    ) -> Self {
        Self::from_excluded_sorted_indices_with_cap(total_rows, excluded).0
    }

    /// Streaming implementation of [`Self::from_excluded_sorted_indices`] that
    /// also returns the peak temporary `Vec<Range<usize>>` capacity for tests.
    pub(crate) fn from_excluded_sorted_indices_with_cap(
        total_rows: usize,
        mut excluded: impl Iterator<Item = usize>,
    ) -> (Self, usize) {
        if total_rows == 0 {
            return (Self::none(0), 0);
        }
        let max_ranges = (total_rows / 128).max(1);
        let mut ranges: Vec<Range<usize>> = Vec::new();
        let mut at = 0usize;
        while let Some(idx) = excluded.next() {
            debug_assert!(idx >= at && idx < total_rows);
            if idx > at {
                if ranges.len() == max_ranges {
                    return spill_excluded_to_bitmap(
                        total_rows,
                        ranges,
                        at..idx,
                        idx + 1,
                        excluded,
                    );
                }
                ranges.push(at..idx);
            }
            at = idx + 1;
        }
        if at < total_rows {
            if ranges.len() == max_ranges {
                return spill_excluded_to_bitmap(
                    total_rows,
                    ranges,
                    at..total_rows,
                    total_rows,
                    std::iter::empty(),
                );
            }
            ranges.push(at..total_rows);
        }
        let max_ranges_cap = ranges.capacity();
        (
            Self::from_normalized_ranges(total_rows, ranges),
            max_ranges_cap,
        )
    }

    /// The rows set in `mask`, in its logical bit window.
    #[cfg(test)]
    pub(crate) fn from_mask(mask: BitSlice<'_>) -> Self {
        let len = mask.len();
        if len == 0 {
            return Self::none(0);
        }
        match mask.known_valid_count() {
            Some(0) => return Self::none(len),
            Some(n) if n == len => return Self::all(len),
            _ => {}
        }
        let mut builder = BitBuilder::new(len);
        builder.append_mask(mask);
        Self::from_bit_buf(builder.finish_bit_buf())
    }

    /// Borrows the internal representation for crate-internal consumers.
    #[inline]
    pub(crate) fn repr(&self) -> &SelectionRepr {
        &self.repr
    }

    /// Consumes `self` and returns its internal representation.
    #[inline]
    pub(super) fn into_repr(self) -> SelectionRepr {
        self.repr
    }

    /// Whether at least one row in `range` is selected.
    pub(crate) fn any_selected_in(&self, range: Range<usize>) -> bool {
        let s = range.start;
        let e = range.end.min(self.total_rows());
        if s >= e {
            return false;
        }
        match &self.repr {
            SelectionRepr::None(_) => false,
            SelectionRepr::All(_) => true,
            SelectionRepr::Range { rows, .. } => s < rows.end && rows.start < e,
            SelectionRepr::Ranges { rows, .. } => {
                let idx = rows.partition_point(|r| r.end <= s);
                rows.get(idx).is_some_and(|r| r.start < e)
            }
            SelectionRepr::Bitmap(buf) => bitmap_any_set(buf, s..e),
        }
    }

    /// Whether `self` and `other` share at least one selected row without
    /// allocating an intersected selection.
    pub(crate) fn intersects(&self, other: &Self) -> bool {
        let common = self.total_rows().min(other.total_rows());
        if common == 0 {
            return false;
        }
        match (&self.repr, &other.repr) {
            (SelectionRepr::None(_), _) | (_, SelectionRepr::None(_)) => false,
            (SelectionRepr::All(la), _) => other.any_selected_in(0..*la),
            (_, SelectionRepr::All(lb)) => self.any_selected_in(0..*lb),
            (SelectionRepr::Range { rows, .. }, _) => other.any_selected_in(rows.clone()),
            (_, SelectionRepr::Range { rows, .. }) => self.any_selected_in(rows.clone()),
            (SelectionRepr::Ranges { rows: a, .. }, SelectionRepr::Ranges { rows: b, .. }) => {
                ranges_intersect(a, b)
            }
            (SelectionRepr::Bitmap(buf), SelectionRepr::Ranges { rows, .. })
            | (SelectionRepr::Ranges { rows, .. }, SelectionRepr::Bitmap(buf)) => {
                for r in rows.iter() {
                    if r.start >= buf.len() {
                        break;
                    }
                    let e = r.end.min(buf.len());
                    if bitmap_any_set(buf, r.start..e) {
                        return true;
                    }
                }
                false
            }
            (SelectionRepr::Bitmap(a), SelectionRepr::Bitmap(b)) => {
                let ca = BitChunks::new(a.bits().as_bytes(), a.offset(), common);
                let cb = BitChunks::new(b.bits().as_bytes(), b.offset(), common);
                for (wa, wb) in ca.iter().zip(cb.iter()) {
                    if (wa & wb) != 0 {
                        return true;
                    }
                }
                ca.remainder_len() > 0 && (ca.remainder_bits() & cb.remainder_bits()) != 0
            }
        }
    }

    /// The rows selected by both, over the longer of the two.
    pub(crate) fn intersect(&self, other: &Self) -> Self {
        let out_len = self.total_rows().max(other.total_rows());
        if out_len == 0 {
            return Self::none(0);
        }
        match (&self.repr, &other.repr) {
            (SelectionRepr::None(_), _) | (_, SelectionRepr::None(_)) => Self::none(out_len),
            (SelectionRepr::All(la), SelectionRepr::All(lb)) => {
                Self::from_range(out_len, 0..(*la).min(*lb))
            }
            (SelectionRepr::All(la), SelectionRepr::Range { len: lb, rows })
            | (SelectionRepr::Range { len: lb, rows }, SelectionRepr::All(la)) => {
                if *la >= *lb {
                    Self::from_range(*la, rows.clone())
                } else {
                    Self::from_range(*lb, rows.start..rows.end.min(*la))
                }
            }
            (SelectionRepr::All(la), SelectionRepr::Ranges { len: lb, rows })
            | (SelectionRepr::Ranges { len: lb, rows }, SelectionRepr::All(la)) => {
                if *la >= *lb {
                    Self {
                        repr: SelectionRepr::Ranges {
                            len: *la,
                            rows: Arc::clone(rows),
                        },
                    }
                } else {
                    intersect_range_with_ranges(*lb, 0..*la, rows)
                }
            }
            (SelectionRepr::All(la), SelectionRepr::Bitmap(buf))
            | (SelectionRepr::Bitmap(buf), SelectionRepr::All(la)) => match (*la).cmp(&buf.len()) {
                std::cmp::Ordering::Equal => Self::from_bit_buf(buf.clone()),
                std::cmp::Ordering::Greater => pad_bitmap(buf, *la),
                std::cmp::Ordering::Less => intersect_bitmap_with_range(buf, 0..*la, out_len),
            },
            (SelectionRepr::Range { rows: a, .. }, SelectionRepr::Range { rows: b, .. }) => {
                Self::from_range(out_len, a.start.max(b.start)..a.end.min(b.end))
            }
            (SelectionRepr::Range { rows: a, .. }, SelectionRepr::Ranges { rows: bs, .. })
            | (SelectionRepr::Ranges { rows: bs, .. }, SelectionRepr::Range { rows: a, .. }) => {
                intersect_range_with_ranges(out_len, a.clone(), bs)
            }
            (SelectionRepr::Ranges { rows: a, .. }, SelectionRepr::Ranges { rows: b, .. }) => {
                intersect_ranges_with_ranges(out_len, a, b)
            }
            (SelectionRepr::Bitmap(buf), SelectionRepr::Range { rows, .. })
            | (SelectionRepr::Range { rows, .. }, SelectionRepr::Bitmap(buf)) => {
                intersect_bitmap_with_range(buf, rows.clone(), out_len)
            }
            (SelectionRepr::Bitmap(buf), SelectionRepr::Ranges { rows, .. })
            | (SelectionRepr::Ranges { rows, .. }, SelectionRepr::Bitmap(buf)) => {
                intersect_bitmap_with_ranges(buf, rows, out_len)
            }
            (SelectionRepr::Bitmap(a), SelectionRepr::Bitmap(b)) => {
                intersect_bitmaps(a, b, out_len)
            }
        }
    }

    /// The rows selected by either, over the longer of the two.
    pub(crate) fn union(&self, other: &Self) -> Self {
        let out_len = self.total_rows().max(other.total_rows());
        if out_len == 0 {
            return Self::none(0);
        }
        match (&self.repr, &other.repr) {
            (SelectionRepr::None(_), _) => other.extend_len(out_len),
            (_, SelectionRepr::None(_)) => self.extend_len(out_len),
            (SelectionRepr::All(_), SelectionRepr::All(_)) => Self::all(out_len),
            (SelectionRepr::All(la), _) if *la >= other.total_rows() => Self::all(out_len),
            (_, SelectionRepr::All(lb)) if *lb >= self.total_rows() => Self::all(out_len),
            (SelectionRepr::All(la), SelectionRepr::Range { rows, .. })
            | (SelectionRepr::Range { rows, .. }, SelectionRepr::All(la)) => union_ranges(
                out_len,
                std::slice::from_ref(&(0..*la)),
                std::slice::from_ref(rows),
            ),
            (SelectionRepr::All(la), SelectionRepr::Ranges { rows, .. })
            | (SelectionRepr::Ranges { rows, .. }, SelectionRepr::All(la)) => {
                union_ranges(out_len, std::slice::from_ref(&(0..*la)), rows)
            }
            (SelectionRepr::All(la), SelectionRepr::Bitmap(buf))
            | (SelectionRepr::Bitmap(buf), SelectionRepr::All(la)) => {
                union_bitmap_with_ranges(buf, std::slice::from_ref(&(0..*la)), out_len)
            }
            (SelectionRepr::Range { rows: a, .. }, SelectionRepr::Range { rows: b, .. }) => {
                union_ranges(out_len, std::slice::from_ref(a), std::slice::from_ref(b))
            }
            (SelectionRepr::Range { rows: a, .. }, SelectionRepr::Ranges { rows: bs, .. })
            | (SelectionRepr::Ranges { rows: bs, .. }, SelectionRepr::Range { rows: a, .. }) => {
                union_ranges(out_len, std::slice::from_ref(a), bs)
            }
            (SelectionRepr::Ranges { rows: a, .. }, SelectionRepr::Ranges { rows: b, .. }) => {
                union_ranges(out_len, a, b)
            }
            (SelectionRepr::Bitmap(buf), SelectionRepr::Range { rows, .. })
            | (SelectionRepr::Range { rows, .. }, SelectionRepr::Bitmap(buf)) => {
                union_bitmap_with_ranges(buf, std::slice::from_ref(rows), out_len)
            }
            (SelectionRepr::Bitmap(buf), SelectionRepr::Ranges { rows, .. })
            | (SelectionRepr::Ranges { rows, .. }, SelectionRepr::Bitmap(buf)) => {
                union_bitmap_with_ranges(buf, rows, out_len)
            }
            (SelectionRepr::Bitmap(a), SelectionRepr::Bitmap(b)) => union_bitmaps(a, b, out_len),
        }
    }

    /// Extends `self`'s covered row space to `new_len >= self.total_rows()`,
    /// treating appended rows as unselected.
    fn extend_len(&self, new_len: usize) -> Self {
        let cur = self.total_rows();
        debug_assert!(new_len >= cur);
        if new_len == cur {
            return self.clone();
        }
        match &self.repr {
            SelectionRepr::None(_) => Self::none(new_len),
            SelectionRepr::All(len) => Self::from_range(new_len, 0..*len),
            SelectionRepr::Range { rows, .. } => Self::from_range(new_len, rows.clone()),
            SelectionRepr::Ranges { rows, .. } => Self {
                repr: SelectionRepr::Ranges {
                    len: new_len,
                    rows: Arc::clone(rows),
                },
            },
            SelectionRepr::Bitmap(buf) => pad_bitmap(buf, new_len),
        }
    }

    /// The rows of `self` that `relative` selects, where `relative` counts
    /// only the rows `self` selects (its row `i` is the `i`-th selected row
    /// of `self`). The result covers the rows of `self`. Rows of `relative`
    /// past [`self.selected_rows()`](Self::selected_rows) are ignored, and
    /// selected rows of `self` past the end of `relative` are not selected.
    #[cfg(test)]
    pub(crate) fn and_then(&self, relative: &Self) -> Self {
        let total = self.total_rows();
        if total == 0 || self.selects_none() || relative.selects_none() {
            return Self::none(total);
        }
        if let SelectionRepr::All(n) = relative.repr {
            return self.slice_selected(0, n);
        }
        if let SelectionRepr::All(n) = self.repr {
            return if relative.total_rows() >= n {
                relative.slice(0, n)
            } else {
                relative.extend_len(n)
            };
        }
        match (&self.repr, &relative.repr) {
            (SelectionRepr::Bitmap(sbuf), _) => and_then_bitmap(sbuf, relative),
            (SelectionRepr::Range { rows, .. }, SelectionRepr::Bitmap(rbuf)) => {
                and_then_ranges_with_bitmap(total, std::slice::from_ref(rows), rbuf)
            }
            (SelectionRepr::Ranges { rows, .. }, SelectionRepr::Bitmap(rbuf)) => {
                and_then_ranges_with_bitmap(total, rows, rbuf)
            }
            (SelectionRepr::Range { rows, .. }, _) => {
                and_then_ranges(total, std::slice::from_ref(rows), relative)
            }
            (SelectionRepr::Ranges { rows, .. }, _) => and_then_ranges(total, rows, relative),
            (SelectionRepr::None(_) | SelectionRepr::All(_), _) => unreachable!(),
        }
    }

    /// Rows `offset..offset + len` of the selection, as a selection that
    /// starts at row 0; cut short at the end of the selection.
    #[cfg(test)]
    pub(crate) fn slice(&self, offset: usize, len: usize) -> Self {
        let total = self.total_rows();
        if offset >= total || len == 0 {
            return Self::none(0);
        }
        let end = offset.saturating_add(len).min(total);
        let out_len = end - offset;
        match &self.repr {
            SelectionRepr::None(_) => Self::none(out_len),
            SelectionRepr::All(_) => Self::all(out_len),
            SelectionRepr::Range { rows, .. } => {
                let s = rows.start.max(offset);
                let e = rows.end.min(end);
                if s >= e {
                    Self::none(out_len)
                } else {
                    Self::from_range(out_len, (s - offset)..(e - offset))
                }
            }
            SelectionRepr::Ranges { rows, .. } => {
                let lo = rows.partition_point(|r| r.end <= offset);
                let mut out = Vec::new();
                for r in &rows[lo..] {
                    if r.start >= end {
                        break;
                    }
                    let s = r.start.max(offset) - offset;
                    let e = r.end.min(end) - offset;
                    if s < e {
                        out.push(s..e);
                    }
                }
                Self::from_normalized_ranges(out_len, out)
            }
            SelectionRepr::Bitmap(buf) => {
                Self::from_bit_buf(buf.slice(offset, out_len).expect("clamped bitmap slice"))
            }
        }
    }

    /// The number of rows selected.
    #[inline]
    pub(crate) fn selected_rows(&self) -> usize {
        match &self.repr {
            SelectionRepr::None(_) => 0,
            SelectionRepr::All(len) => *len,
            SelectionRepr::Range { rows, .. } => rows.len(),
            SelectionRepr::Ranges { rows, .. } => rows.iter().map(|r| r.len()).sum(),
            SelectionRepr::Bitmap(buf) => buf.count_set(),
        }
    }

    /// The number of rows covered, selected or not.
    #[inline]
    pub(crate) fn total_rows(&self) -> usize {
        match &self.repr {
            SelectionRepr::All(len)
            | SelectionRepr::None(len)
            | SelectionRepr::Range { len, .. }
            | SelectionRepr::Ranges { len, .. } => *len,
            SelectionRepr::Bitmap(buf) => buf.len(),
        }
    }

    /// Whether every row covered is selected (true of a zero-row selection).
    #[inline]
    pub(crate) fn selects_all(&self) -> bool {
        match &self.repr {
            SelectionRepr::All(_) => true,
            SelectionRepr::None(len) => *len == 0,
            SelectionRepr::Range { .. } | SelectionRepr::Ranges { .. } => false,
            SelectionRepr::Bitmap(buf) => bitmap_all_set(buf, 0..buf.len()),
        }
    }

    /// Tightest local `[start, end)` row span covering every selected row,
    /// or `None` when zero rows are selected.
    pub(crate) fn selected_bounds(&self) -> Option<Range<usize>> {
        match &self.repr {
            SelectionRepr::None(_) => None,
            SelectionRepr::All(len) => (*len > 0).then_some(0..*len),
            SelectionRepr::Range { rows, .. } => Some(rows.clone()),
            SelectionRepr::Ranges { rows, .. } => Some(rows.first()?.start..rows.last()?.end),
            SelectionRepr::Bitmap(buf) => bitmap_selected_bounds(buf),
        }
    }

    /// Whether no row is selected (true of a zero-row selection).
    #[inline]
    pub(crate) fn selects_none(&self) -> bool {
        match &self.repr {
            SelectionRepr::None(_) => true,
            SelectionRepr::All(_) | SelectionRepr::Range { .. } | SelectionRepr::Ranges { .. } => {
                false
            }
            SelectionRepr::Bitmap(buf) => !bitmap_any_set(buf, 0..buf.len()),
        }
    }

    /// Packs one bit per row covered, set where selected.
    #[cfg(test)]
    pub(crate) fn to_mask(&self) -> BitBuf {
        match &self.repr {
            SelectionRepr::Bitmap(buf) => buf.clone().verify(),
            SelectionRepr::None(len) => {
                let mut builder = BitBuilder::new(*len);
                builder.append_n(*len, false);
                builder.finish_bit_buf()
            }
            SelectionRepr::All(len) => {
                let mut builder = BitBuilder::new(*len);
                builder.append_n(*len, true);
                builder.finish_bit_buf()
            }
            SelectionRepr::Range { len, rows } => {
                let mut builder = BitBuilder::new(*len);
                builder.append_n(rows.start, false);
                builder.append_n(rows.len(), true);
                builder.append_n(len - rows.end, false);
                builder.finish_bit_buf()
            }
            SelectionRepr::Ranges { len, rows } => {
                let mut builder = BitBuilder::new(*len);
                let mut at = 0usize;
                for r in rows.iter() {
                    builder.append_n(r.start - at, false);
                    builder.append_n(r.len(), true);
                    at = r.end;
                }
                builder.append_n(len - at, false);
                builder.finish_bit_buf()
            }
        }
    }

    /// Keeps at most `take_selected` selected rows after skipping the first
    /// `skip_selected` selected rows, preserving [`Self::total_rows`] in
    /// row-group-local coordinates (dropped selected rows become skipped runs).
    pub(crate) fn slice_selected(&self, skip_selected: usize, take_selected: usize) -> Self {
        let len = self.total_rows();
        if take_selected == 0 {
            return Self::none(len);
        }
        match &self.repr {
            SelectionRepr::None(_) => Self::none(len),
            SelectionRepr::All(_) => {
                if skip_selected >= len {
                    Self::none(len)
                } else {
                    let end = len.min(skip_selected.saturating_add(take_selected));
                    Self::from_range(len, skip_selected..end)
                }
            }
            SelectionRepr::Range { rows, .. } => {
                let avail = rows.len();
                if skip_selected >= avail {
                    Self::none(len)
                } else {
                    let start = rows.start + skip_selected;
                    let end = rows.end.min(start.saturating_add(take_selected));
                    Self::from_range(len, start..end)
                }
            }
            SelectionRepr::Ranges { rows, .. } => {
                let mut skip_left = skip_selected;
                let mut take_left = take_selected;
                let mut out = Vec::new();
                for r in rows.iter() {
                    let rlen = r.len();
                    if skip_left >= rlen {
                        skip_left -= rlen;
                        continue;
                    }
                    let start = r.start + skip_left;
                    skip_left = 0;
                    let take = (r.end - start).min(take_left);
                    out.push(start..start + take);
                    take_left -= take;
                    if take_left == 0 {
                        break;
                    }
                }
                Self::from_normalized_ranges(len, out)
            }
            SelectionRepr::Bitmap(buf) => {
                if let Some(total_sel) = buf.known_set_count() {
                    if skip_selected >= total_sel {
                        return Self::none(len);
                    }
                    if skip_selected == 0 && take_selected >= total_sel {
                        return self.clone();
                    }
                } else if skip_selected == 0 && take_selected >= len {
                    return self.clone();
                }
                slice_selected_bitmap(buf, skip_selected, take_selected)
            }
        }
    }

    /// Maps page row ranges `(first_row_index, row_count)` and a parallel
    /// `keep` mask into a normalized `RowSelection` of length `total_rows`.
    ///
    /// Runs in O(pages) without sorting when `page_ranges` are ordered and
    /// non-overlapping (the standard `OffsetIndex` layout), and falls back to
    /// [`Self::from_ranges`] for unsorted or overlapping inputs.
    pub(crate) fn from_page_mask(
        total_rows: usize,
        page_ranges: &[(usize, usize)],
        keep: &[bool],
    ) -> Self {
        debug_assert_eq!(page_ranges.len(), keep.len());
        if total_rows == 0 {
            return Self::none(0);
        }
        let mut ranges: Vec<Range<usize>> = Vec::new();
        let mut at = 0usize;
        for (&(first, count), &kept) in page_ranges.iter().zip(keep) {
            if !kept || count == 0 || first >= total_rows {
                continue;
            }
            let end = first.saturating_add(count).min(total_rows);
            if first < at {
                // Out-of-order or overlapping pages: normalize via `from_ranges`.
                return Self::from_ranges(
                    total_rows,
                    page_ranges
                        .iter()
                        .zip(keep)
                        .filter(|&(_, &k)| k)
                        .map(|(&(f, c), _)| f..f.saturating_add(c)),
                );
            }
            if let Some(last) = ranges.last_mut()
                && last.end == first
            {
                last.end = end;
            } else {
                ranges.push(first..end);
            }
            at = end;
        }
        Self::from_normalized_ranges(total_rows, ranges)
    }
}

/// Returns sorted, non-empty, non-adjacent surviving ranges in `zero..total`
/// obtained by excluding `ranges` (clamped to `zero..total`; empty and
/// inverted ranges are ignored).
pub(crate) fn complement_ranges<T: Ord + Copy>(
    ranges: Vec<Range<T>>,
    zero: T,
    total: T,
) -> Vec<Range<T>> {
    if total <= zero {
        return Vec::new();
    }
    let mut clamped: Vec<Range<T>> = ranges
        .into_iter()
        .map(|r| r.start..r.end.min(total))
        .filter(|r| r.start < r.end)
        .collect();
    if clamped.is_empty() {
        return vec![zero..total];
    }
    if clamped.len() > 1 {
        clamped.sort_unstable_by_key(|r| r.start);
    }
    let mut surviving = Vec::new();
    let mut cursor = zero;
    for r in clamped {
        if r.start > cursor {
            surviving.push(cursor..r.start);
        }
        if r.end > cursor {
            cursor = r.end;
        }
    }
    if cursor < total {
        surviving.push(cursor..total);
    }
    surviving
}

fn spill_excluded_to_bitmap(
    total_rows: usize,
    ranges: Vec<Range<usize>>,
    first_run: Range<usize>,
    next_at: usize,
    rest: impl Iterator<Item = usize>,
) -> (RowSelection, usize) {
    let max_ranges_cap = ranges.capacity();
    let mut builder = BitBuilder::new(total_rows);
    let mut written = 0usize;
    for r in ranges {
        builder.append_n(r.start - written, false);
        builder.append_n(r.len(), true);
        written = r.end;
    }
    builder.append_n(first_run.start - written, false);
    builder.append_n(first_run.len(), true);
    written = first_run.end;
    let mut cur = next_at;
    for idx in rest {
        debug_assert!(idx >= cur && idx < total_rows);
        if idx > cur {
            builder.append_n(cur - written, false);
            builder.append_n(idx - cur, true);
            written = idx;
        }
        cur = idx + 1;
    }
    if cur < total_rows {
        builder.append_n(cur - written, false);
        builder.append_n(total_rows - cur, true);
    } else {
        builder.append_n(total_rows - written, false);
    }
    (
        RowSelection::from_bit_buf(builder.finish_bit_buf()),
        max_ranges_cap,
    )
}

/// Tightest local `[start, end)` span covering every set bit in `buf`, or
/// `None` when no bit is set.
fn bitmap_selected_bounds(buf: &BitBuf) -> Option<Range<usize>> {
    let len = buf.len();
    if len == 0 {
        return None;
    }
    match buf.known_set_count() {
        Some(0) => return None,
        Some(n) if n == len => return Some(0..len),
        _ => {}
    }
    let chunks = BitChunks::new(buf.bits().as_bytes(), buf.offset(), len);
    let mut first: Option<usize> = None;
    let mut last_end = 0usize;
    let mut bit_pos = 0usize;
    for (word, width) in chunks.iter_sized() {
        if word != 0 {
            if first.is_none() {
                first = Some(bit_pos + word.trailing_zeros() as usize);
            }
            last_end = bit_pos + (64 - word.leading_zeros() as usize);
        }
        bit_pos += width;
    }
    first.map(|start| start..last_end)
}

/// Whether `buf` has at least one set bit inside `range` (clamped by caller to `0..buf.len()`).
pub(super) fn bitmap_any_set(buf: &BitBuf, range: Range<usize>) -> bool {
    if range.start >= range.end {
        return false;
    }
    if let Some(count) = buf.known_set_count() {
        if count == 0 {
            return false;
        }
        if count == buf.len() {
            return true;
        }
    }
    let sub = buf
        .mask()
        .window(range.start, range.end - range.start)
        .expect("bitmap range within bounds");
    let chunks = sub.chunks();
    chunks.prefix().is_some_and(|w| w != 0)
        || chunks.chunks().iter().any(|&w| w != 0)
        || chunks.suffix().is_some_and(|w| w != 0)
}

/// Whether every bit of `buf` inside `range` (clamped by caller to `0..buf.len()`) is set.
pub(super) fn bitmap_all_set(buf: &BitBuf, range: Range<usize>) -> bool {
    if range.start >= range.end {
        return true;
    }
    if let Some(count) = buf.known_set_count() {
        if count == buf.len() {
            return true;
        }
        if count == 0 || count < range.len() {
            return false;
        }
    }
    let chunks = BitChunks::new(
        buf.bits().as_bytes(),
        buf.offset() + range.start,
        range.end - range.start,
    );
    if !chunks.iter().all(|w| w == u64::MAX) {
        return false;
    }
    let rem = chunks.remainder_len();
    rem == 0 || chunks.remainder_bits() == low_bits(rem as u32)
}

fn bitmap_eq(a: &BitBuf, b: &BitBuf) -> bool {
    debug_assert_eq!(a.len(), b.len());
    if let (Some(ca), Some(cb)) = (a.known_set_count(), b.known_set_count())
        && ca != cb
    {
        return false;
    }
    let ca = a.mask().bit_chunks();
    let cb = b.mask().bit_chunks();
    ca.iter().zip(cb.iter()).all(|(wa, wb)| wa == wb) && ca.remainder_bits() == cb.remainder_bits()
}

fn bitmap_eq_ranges(buf: &BitBuf, ranges: &[Range<usize>]) -> bool {
    let mut at = 0usize;
    for r in ranges {
        if bitmap_any_set(buf, at..r.start) || !bitmap_all_set(buf, r.clone()) {
            return false;
        }
        at = r.end;
    }
    !bitmap_any_set(buf, at..buf.len())
}

fn pad_bitmap(buf: &BitBuf, new_len: usize) -> RowSelection {
    debug_assert!(new_len > buf.len());
    let mut builder = BitBuilder::new(new_len);
    builder.append_counted(new_len, |w| {
        w.copy_bits(buf.bits().as_bytes(), buf.offset(), buf.len());
        w.fill(false, new_len - buf.len());
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

fn ranges_intersect(a: &[Range<usize>], b: &[Range<usize>]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let ra = &a[i];
        let rb = &b[j];
        if ra.start < rb.end && rb.start < ra.end {
            return true;
        }
        if ra.end <= rb.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

fn intersect_range_with_ranges(
    out_len: usize,
    range: Range<usize>,
    ranges: &[Range<usize>],
) -> RowSelection {
    let lo = ranges.partition_point(|r| r.end <= range.start);
    let mut out = Vec::new();
    for r in &ranges[lo..] {
        if r.start >= range.end {
            break;
        }
        let s = r.start.max(range.start);
        let e = r.end.min(range.end);
        if s < e {
            out.push(s..e);
        }
    }
    RowSelection::from_normalized_ranges(out_len, out)
}

fn intersect_ranges_with_ranges(
    out_len: usize,
    a: &[Range<usize>],
    b: &[Range<usize>],
) -> RowSelection {
    let (mut i, mut j) = (0usize, 0usize);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        let ra = &a[i];
        let rb = &b[j];
        let s = ra.start.max(rb.start);
        let e = ra.end.min(rb.end);
        if s < e {
            out.push(s..e);
        }
        if ra.end <= rb.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    RowSelection::from_normalized_ranges(out_len, out)
}

fn intersect_bitmap_with_range(buf: &BitBuf, range: Range<usize>, out_len: usize) -> RowSelection {
    let s = range.start.min(buf.len());
    let e = range.end.min(buf.len());
    if s >= e || !bitmap_any_set(buf, s..e) {
        return RowSelection::none(out_len);
    }
    if out_len == buf.len() && !bitmap_any_set(buf, 0..s) && !bitmap_any_set(buf, e..buf.len()) {
        return RowSelection::from_bit_buf(buf.clone());
    }
    let mut builder = BitBuilder::new(out_len);
    builder.append_counted(out_len, |w| {
        w.fill(false, s);
        w.copy_bits(buf.bits().as_bytes(), buf.offset() + s, e - s);
        w.fill(false, out_len - e);
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

fn intersect_bitmap_with_ranges(
    buf: &BitBuf,
    ranges: &[Range<usize>],
    out_len: usize,
) -> RowSelection {
    let any = ranges
        .iter()
        .any(|r| r.start < buf.len() && bitmap_any_set(buf, r.start..r.end.min(buf.len())));
    if !any {
        return RowSelection::none(out_len);
    }
    let bytes = buf.bits().as_bytes();
    let off = buf.offset();
    let buf_len = buf.len();
    let mut builder = BitBuilder::new(out_len);
    builder.append_counted(out_len, |w| {
        let mut at = 0usize;
        for r in ranges {
            if r.start >= buf_len {
                break;
            }
            let s = r.start;
            let e = r.end.min(buf_len);
            if s < e {
                w.fill(false, s - at);
                w.copy_bits(bytes, off + s, e - s);
                at = e;
            }
        }
        w.fill(false, out_len - at);
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

fn intersect_bitmaps(a: &BitBuf, b: &BitBuf, out_len: usize) -> RowSelection {
    let common = a.len().min(b.len());
    if common == 0 {
        return RowSelection::none(out_len);
    }
    if a.len() == b.len()
        && a.offset() == b.offset()
        && std::ptr::eq(a.bits().as_bytes(), b.bits().as_bytes())
    {
        return RowSelection::from_bit_buf(a.clone());
    }
    let ca = BitChunks::new(a.bits().as_bytes(), a.offset(), common);
    let cb = BitChunks::new(b.bits().as_bytes(), b.offset(), common);
    let mut builder = BitBuilder::new(out_len);
    builder.append_counted(out_len, |w| {
        for (wa, wb) in ca.iter().zip(cb.iter()) {
            w.push_word(wa & wb);
        }
        let rem = ca.remainder_len();
        if rem > 0 {
            w.push(ca.remainder_bits() & cb.remainder_bits(), rem);
        }
        if out_len > common {
            w.fill(false, out_len - common);
        }
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

fn union_ranges(out_len: usize, a: &[Range<usize>], b: &[Range<usize>]) -> RowSelection {
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    let push_range = |merged: &mut Vec<Range<usize>>, r: Range<usize>| {
        if r.start >= r.end {
            return;
        }
        if let Some(last) = merged.last_mut()
            && r.start <= last.end
        {
            last.end = last.end.max(r.end);
        } else {
            merged.push(r);
        }
    };
    while i < a.len() && j < b.len() {
        if a[i].start <= b[j].start {
            push_range(&mut merged, a[i].clone());
            i += 1;
        } else {
            push_range(&mut merged, b[j].clone());
            j += 1;
        }
    }
    for r in &a[i..] {
        push_range(&mut merged, r.clone());
    }
    for r in &b[j..] {
        push_range(&mut merged, r.clone());
    }
    RowSelection::from_normalized_ranges(out_len, merged)
}

fn copy_from_buf_padded(w: &mut BitWriter<'_, true>, buf: &BitBuf, start: usize, end: usize) {
    if start >= end {
        return;
    }
    let buf_s = start.min(buf.len());
    let buf_e = end.min(buf.len());
    if buf_s < buf_e {
        w.copy_bits(buf.bits().as_bytes(), buf.offset() + buf_s, buf_e - buf_s);
    }
    let tail_zeros = (end - start) - (buf_e - buf_s);
    if tail_zeros > 0 {
        w.fill(false, tail_zeros);
    }
}

fn union_bitmap_with_ranges(buf: &BitBuf, ranges: &[Range<usize>], out_len: usize) -> RowSelection {
    let mut builder = BitBuilder::new(out_len);
    builder.append_counted(out_len, |w| {
        let mut at = 0usize;
        for r in ranges {
            let s = r.start.min(out_len);
            let e = r.end.min(out_len);
            if s < e {
                copy_from_buf_padded(w, buf, at, s);
                w.fill(true, e - s);
                at = e;
            }
        }
        copy_from_buf_padded(w, buf, at, out_len);
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

fn union_bitmaps(a: &BitBuf, b: &BitBuf, out_len: usize) -> RowSelection {
    let common = a.len().min(b.len());
    if a.len() == b.len()
        && a.offset() == b.offset()
        && std::ptr::eq(a.bits().as_bytes(), b.bits().as_bytes())
    {
        return RowSelection::from_bit_buf(a.clone());
    }
    let ca = BitChunks::new(a.bits().as_bytes(), a.offset(), common);
    let cb = BitChunks::new(b.bits().as_bytes(), b.offset(), common);
    let mut builder = BitBuilder::new(out_len);
    builder.append_counted(out_len, |w| {
        for (wa, wb) in ca.iter().zip(cb.iter()) {
            w.push_word(wa | wb);
        }
        let rem = ca.remainder_len();
        if rem > 0 {
            w.push(ca.remainder_bits() | cb.remainder_bits(), rem);
        }
        if a.len() > common {
            w.copy_bits(a.bits().as_bytes(), a.offset() + common, a.len() - common);
        } else if b.len() > common {
            w.copy_bits(b.bits().as_bytes(), b.offset() + common, b.len() - common);
        }
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

fn slice_selected_bitmap(buf: &BitBuf, skip: usize, take: usize) -> RowSelection {
    let len = buf.len();
    let bytes = buf.bits().as_bytes();
    let off = buf.offset();
    let chunks = BitChunks::new(bytes, off, len);

    let mut seen_ones = 0usize;
    let mut bit_pos = 0usize;
    let mut start_bit: Option<usize> = None;
    let mut end_bit = 0usize;
    let mut kept_ones = 0usize;

    for (word, width) in chunks.iter_sized() {
        let ones = word.count_ones() as usize;
        if ones == 0 {
            bit_pos += width;
            continue;
        }
        if start_bit.is_none() {
            if seen_ones + ones > skip {
                let local_skip = (skip - seen_ones) as u32;
                let lo = select_nth_set(word, local_skip) as usize;
                start_bit = Some(bit_pos + lo);
                let avail = ones - local_skip as usize;
                if avail >= take {
                    let hi = select_nth_set(word, (local_skip as usize + take - 1) as u32) as usize;
                    end_bit = bit_pos + hi + 1;
                    kept_ones = take;
                    break;
                }
                kept_ones = avail;
                end_bit = bit_pos + (64 - word.leading_zeros() as usize);
            }
        } else {
            let need = take - kept_ones;
            if ones >= need {
                let hi = select_nth_set(word, (need - 1) as u32) as usize;
                end_bit = bit_pos + hi + 1;
                kept_ones = take;
                break;
            }
            kept_ones += ones;
            end_bit = bit_pos + (64 - word.leading_zeros() as usize);
        }
        seen_ones += ones;
        bit_pos += width;
    }

    let Some(start_bit) = start_bit else {
        return RowSelection::none(len);
    };
    if kept_ones == end_bit - start_bit {
        return RowSelection::from_range(len, start_bit..end_bit);
    }
    if skip == 0 && (kept_ones < take || end_bit == len) {
        return RowSelection::from_bit_buf(buf.clone());
    }

    let mut builder = BitBuilder::new(len);
    builder.append_counted(len, |w| {
        w.fill(false, start_bit);
        w.copy_bits(bytes, off + start_bit, end_bit - start_bit);
        w.fill(false, len - end_bit);
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

#[cfg(test)]
fn and_then_ranges_with_bitmap(
    total: usize,
    ranges: &[Range<usize>],
    rbuf: &BitBuf,
) -> RowSelection {
    let rbytes = rbuf.bits().as_bytes();
    let roff = rbuf.offset();
    let rlen = rbuf.len();
    let mut builder = BitBuilder::new(total);
    builder.append_counted(total, |w| {
        let mut at = 0usize;
        let mut rel_pos = 0usize;
        for r in ranges {
            w.fill(false, r.start - at);
            let span = r.len();
            let avail = rlen.saturating_sub(rel_pos).min(span);
            if avail > 0 {
                w.copy_bits(rbytes, roff + rel_pos, avail);
                rel_pos += avail;
            }
            if avail < span {
                w.fill(false, span - avail);
            }
            at = r.end;
        }
        w.fill(false, total - at);
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

#[cfg(test)]
fn and_then_ranges(total: usize, ranges: &[Range<usize>], relative: &RowSelection) -> RowSelection {
    let rel_ranges: &[Range<usize>] = match &relative.repr {
        SelectionRepr::Range { rows, .. } => std::slice::from_ref(rows),
        SelectionRepr::Ranges { rows, .. } => rows,
        SelectionRepr::All(_) | SelectionRepr::None(_) | SelectionRepr::Bitmap(_) => {
            unreachable!("handled by caller")
        }
    };
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut rel_idx = 0usize;
    let mut rel_off = 0usize;
    for r in ranges {
        let seg_start = rel_off;
        let seg_end = rel_off.saturating_add(r.len());
        while rel_idx < rel_ranges.len() && rel_ranges[rel_idx].end <= seg_start {
            rel_idx += 1;
        }
        let mut j = rel_idx;
        while j < rel_ranges.len() && rel_ranges[j].start < seg_end {
            let s = rel_ranges[j].start.max(seg_start) - seg_start;
            let e = rel_ranges[j].end.min(seg_end) - seg_start;
            if s < e {
                out.push((r.start + s)..(r.start + e));
            }
            if rel_ranges[j].end <= seg_end {
                j += 1;
            } else {
                break;
            }
        }
        rel_idx = j;
        rel_off = seg_end;
        if rel_idx >= rel_ranges.len() {
            break;
        }
    }
    RowSelection::from_normalized_ranges(total, out)
}

#[cfg(test)]
fn and_then_bitmap(sbuf: &BitBuf, relative: &RowSelection) -> RowSelection {
    let total = sbuf.len();
    let mut rel_pos = 0usize;
    let mut rel_range_idx = 0usize;
    let next_rel_bit = |pos: &mut usize, range_idx: &mut usize| -> bool {
        let p = *pos;
        *pos += 1;
        match &relative.repr {
            SelectionRepr::None(_) => false,
            SelectionRepr::All(len) => p < *len,
            SelectionRepr::Range { rows, .. } => rows.contains(&p),
            SelectionRepr::Ranges { rows, .. } => {
                while *range_idx < rows.len() && rows[*range_idx].end <= p {
                    *range_idx += 1;
                }
                rows.get(*range_idx).is_some_and(|r| r.start <= p)
            }
            SelectionRepr::Bitmap(rbuf) => rbuf.is_valid(p),
        }
    };

    let chunks = sbuf.mask().bit_chunks();
    let mut builder = BitBuilder::new(total);
    builder.append_counted(total, |w| {
        for (word, width) in chunks.iter_sized() {
            if word == 0 {
                w.push_zeros(width);
                continue;
            }
            let mut out_word = 0u64;
            let mut rem = word;
            while rem != 0 {
                let bit = rem.trailing_zeros();
                if next_rel_bit(&mut rel_pos, &mut rel_range_idx) {
                    out_word |= 1u64 << bit;
                }
                rem &= rem - 1;
            }
            w.push(out_word, width);
        }
    });
    RowSelection::from_bit_buf(builder.finish_bit_buf())
}

#[cfg(test)]
mod tests;
