//! Selects rows by their position in a file or within a row group.
//!
//! [`Rows`] uses file positions. [`RowsBuilder`] schedules groups in caller
//! order and accepts a separate [`GroupRows`] selection for each visit.

use std::ops::{
    Bound, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
};

use par1_ir::BitBuf;

/// Internal representation of a declarative [`Rows`] request.
#[derive(Debug, Clone, Default)]
pub(crate) enum RowsRepr {
    /// Every row of every row group in file order.
    #[default]
    All,
    /// No rows (empty plan).
    None,
    /// File-wide half-open or inclusive range bounds (clamped to `0..file_rows`).
    Range(Bound<u64>, Bound<u64>),
    /// File-wide row ranges (clamped, sorted, and merged on bind).
    Ranges(Vec<Range<u64>>),
    /// File-wide 0-based row indices (validated `< file_rows`, sorted, and deduplicated on bind).
    Indices(Vec<u64>),
    /// File-wide selection bitmap (length must equal `file_rows`).
    Mask(BitBuf),
    /// File-wide half-open or inclusive range bounds to exclude (clamped to
    /// `0..file_rows` and complemented on bind).
    ExcludeRange(Bound<u64>, Bound<u64>),
    /// File-wide row ranges to exclude (clamped, sorted, merged, and complemented on bind).
    ExcludeRanges(Vec<Range<u64>>),
    /// File-wide 0-based row indices to exclude (validated `< file_rows`, sorted,
    /// deduplicated, and complemented on bind).
    ExcludeIndices(Vec<u64>),
    /// File-wide exclusion bitmap (bit `i == true` excludes file row `i`; length
    /// must equal `file_rows`).
    ExcludeMask(BitBuf),
    /// Physical row groups in caller order (duplicates allowed), every row of each.
    RowGroups(Vec<usize>),
    /// Explicit row-group entries constructed via [`RowsBuilder`].
    Entries(Vec<GroupEntry>),
}

/// One scheduled row-group entry inside [`RowsBuilder`].
#[derive(Debug, Clone)]
pub(crate) struct GroupEntry {
    pub(crate) row_group: usize,
    pub(crate) rows: GroupRows,
    pub(crate) apply_filters: bool,
}

/// Internal representation of row-group-local [`GroupRows`].
#[derive(Debug, Clone, Default)]
pub(crate) enum GroupRowsRepr {
    #[default]
    All,
    None,
    Range(Bound<usize>, Bound<usize>),
    Ranges(Vec<Range<usize>>),
    Indices(Vec<usize>),
    Mask(BitBuf),
    ExcludeRange(Bound<usize>, Bound<usize>),
    ExcludeRanges(Vec<Range<usize>>),
    ExcludeIndices(Vec<usize>),
    ExcludeMask(BitBuf),
}

/// Selects rows before the scan applies filters, offset, and limit.
/// Pass the selection to [`ScanOptions::with_rows`](crate::ScanOptions::with_rows).
///
/// Use file positions to read rows in their original order. Positions
/// start at zero and count across row group boundaries. Each `exclude_*`
/// method keeps the rows its inclusion counterpart would drop.
///
/// - [`Self::range`] and [`Self::ranges`] clip ranges to the file.
/// - [`Self::indices`] sorts positions and removes duplicates.
/// - [`Self::mask`] takes one bit per row. A set bit selects the row.
///
/// Use [`Self::row_groups`] to read groups in a different order or read
/// the same group twice. Use [`Self::builder`] with [`GroupRows`] to
/// select rows within each group.
///
/// [`ParquetFile::scan`](crate::ParquetFile::scan) rejects invalid row or group
/// indices and masks of the wrong length with
/// [`InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
/// This applies to exclusions too.
///
/// The reader plans selections from footer row counts alone. When you
/// select or exclude file rows by range, index, or mask, groups with no
/// selected rows produce no [`RowGroupSkipped`](crate::ScanPoll::RowGroupSkipped)
/// event. Scheduling a group explicitly keeps it in the plan even when
/// its selection is empty. The scan reports [`SkipReason::Empty`](crate::SkipReason::Empty)
/// for that occurrence.
///
/// # Example
///
/// ```
/// use par1_reader::Rows;
///
/// let file_slice = Rows::range(800..1200);
/// let deleted = Rows::exclude_indices([5, 42, 10_000]);
/// let groups = Rows::row_groups([2, 0, 2]);
/// let per_group = Rows::builder()
///     .row_group(0, ..)
///     .row_group(2, 100..200)
///     .row_group(2, [0..10, 20..30])
///     .row_group_unfiltered(5, ..)
///     .build();
/// # let _ = (file_slice, deleted, groups, per_group);
/// ```
#[derive(Debug, Clone, Default)]
pub struct Rows {
    repr: RowsRepr,
}

impl Rows {
    /// Every row of every row group in file order (the default).
    #[inline]
    pub fn all() -> Self {
        Self {
            repr: RowsRepr::All,
        }
    }

    /// No rows (produces an empty read).
    #[inline]
    pub fn none() -> Self {
        Self {
            repr: RowsRepr::None,
        }
    }

    /// Selects the part of `range` that falls within the file.
    /// An empty or inverted range selects no rows.
    pub fn range(range: impl RangeBounds<u64>) -> Self {
        Self {
            repr: RowsRepr::Range(range.start_bound().cloned(), range.end_bound().cloned()),
        }
    }

    /// Selects rows in any of the given ranges. The reader clips ranges
    /// to the file, sorts them, and merges overlaps.
    pub fn ranges(ranges: impl IntoIterator<Item = Range<u64>>) -> Self {
        Self {
            repr: RowsRepr::Ranges(ranges.into_iter().collect()),
        }
    }

    /// Selects the given zero-based positions in file order. Duplicates
    /// have no effect. An index outside the file causes scan creation to
    /// fail with `InvalidInput`.
    pub fn indices(indices: impl IntoIterator<Item = u64>) -> Self {
        Self {
            repr: RowsRepr::Indices(indices.into_iter().collect()),
        }
    }

    /// Selects each row whose bit is `true`. The mask must contain one
    /// bit per row in the file.
    #[inline]
    pub fn mask(mask: BitBuf) -> Self {
        Self {
            repr: RowsRepr::Mask(mask),
        }
    }

    /// Excludes the part of `range` that falls within the file.
    ///
    /// In a file of ten rows, `8..15` excludes rows `8` and `9`.
    /// An empty or inverted range excludes nothing. `..` excludes every row.
    pub fn exclude_range(range: impl RangeBounds<u64>) -> Self {
        Self {
            repr: RowsRepr::ExcludeRange(range.start_bound().cloned(), range.end_bound().cloned()),
        }
    }

    /// Excludes rows in any of the given ranges.
    ///
    /// The reader clips ranges to the file, merges overlaps, and
    /// ignores empty or inverted ranges.
    pub fn exclude_ranges(ranges: impl IntoIterator<Item = Range<u64>>) -> Self {
        Self {
            repr: RowsRepr::ExcludeRanges(ranges.into_iter().collect()),
        }
    }

    /// Excludes the given zero-based positions in the file.
    ///
    /// Duplicates have no effect. An index outside the file causes
    /// scan creation to fail with `InvalidInput`. Sparse exclusions
    /// do not require a bitmap the size of the file.
    pub fn exclude_indices(indices: impl IntoIterator<Item = u64>) -> Self {
        Self {
            repr: RowsRepr::ExcludeIndices(indices.into_iter().collect()),
        }
    }

    /// Excludes each row whose bit is `true`.
    ///
    /// The mask must contain one bit per file row. The reader respects
    /// the bit offset of a sliced mask.
    #[inline]
    pub fn exclude_mask(mask: BitBuf) -> Self {
        Self {
            repr: RowsRepr::ExcludeMask(mask),
        }
    }

    /// Every row of a single physical `row_group`. Fails
    /// [`ParquetFile::scan`](crate::ParquetFile::scan) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `row_group` is out of bounds.
    #[inline]
    pub fn row_group(row_group: usize) -> Self {
        Self {
            repr: RowsRepr::RowGroups(vec![row_group]),
        }
    }

    /// Every row of each physical row group in `row_groups`, preserving order
    /// and allowing repeats. Fails
    /// [`ParquetFile::scan`](crate::ParquetFile::scan) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if any row-group index is out of bounds.
    pub fn row_groups(row_groups: impl IntoIterator<Item = usize>) -> Self {
        Self {
            repr: RowsRepr::RowGroups(row_groups.into_iter().collect()),
        }
    }

    /// Starts a [`RowsBuilder`] for per-row-group selections and filter
    /// overrides.
    #[inline]
    pub fn builder() -> RowsBuilder {
        RowsBuilder::new()
    }

    /// Moves out the internal representation during read-plan binding.
    #[inline]
    pub(crate) fn into_repr(self) -> RowsRepr {
        self.repr
    }
}

/// Builds a [`Rows`] selection one row group at a time.
///
/// The scan visits groups in the order you add them. You can read the
/// same group more than once with different selections or filters.
/// An invalid group index causes scan creation to fail with `InvalidInput`.
///
/// # Example
///
/// ```
/// use par1_ir::BitBuilder;
/// use par1_reader::{GroupRows, Rows};
///
/// let mut mask = BitBuilder::new(4);
/// mask.append(true);
/// mask.append(false);
/// mask.append(true);
/// mask.append(false);
///
/// let mut builder = Rows::builder();
/// for rg in [0, 2] {
///     builder.push_row_group(rg, GroupRows::indices([0, 3]));
/// }
/// builder.push_row_group_unfiltered(1, GroupRows::mask(mask.finish_bit_buf()));
/// let _rows = builder.build();
/// ```
#[derive(Debug, Clone, Default)]
pub struct RowsBuilder {
    entries: Vec<GroupEntry>,
}

impl RowsBuilder {
    /// Creates an empty row-group plan builder.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `row_group` selecting `rows` in row-group-local coordinates,
    /// with the read's row filters applied.
    pub fn row_group(mut self, row_group: usize, rows: impl IntoGroupRows) -> Self {
        self.push_row_group(row_group, rows);
        self
    }

    /// Reads the selected rows of this group without applying any filters.
    ///
    /// Use this when you already know that every selected row passes all
    /// filters. This bypasses dynamic filters, tests on virtual columns, and
    /// custom callbacks for this occurrence only. The scan offset and limit
    /// still apply.
    pub fn row_group_unfiltered(mut self, row_group: usize, rows: impl IntoGroupRows) -> Self {
        self.push_row_group_unfiltered(row_group, rows);
        self
    }

    /// Appends a filtered `row_group` entry in place.
    pub fn push_row_group(&mut self, row_group: usize, rows: impl IntoGroupRows) -> &mut Self {
        self.entries.push(GroupEntry {
            row_group,
            rows: rows.into_group_rows(),
            apply_filters: true,
        });
        self
    }

    /// Adds a group in place with the same behavior as [`Self::row_group_unfiltered`].
    pub fn push_row_group_unfiltered(
        &mut self,
        row_group: usize,
        rows: impl IntoGroupRows,
    ) -> &mut Self {
        self.entries.push(GroupEntry {
            row_group,
            rows: rows.into_group_rows(),
            apply_filters: false,
        });
        self
    }

    /// Finalizes the plan into [`Rows`].
    #[inline]
    pub fn build(self) -> Rows {
        Rows {
            repr: RowsRepr::Entries(self.entries),
        }
    }
}

/// Selects rows within one row group. Position zero is the first row
/// of that group, even if earlier groups contain rows.
///
/// For example, `Rows::builder().row_group(2, GroupRows::exclude_indices([0]))`
/// keeps all but the first row of the third group. Both [`RowsBuilder::row_group`]
/// and [`RowsBuilder::row_group_unfiltered`] also accept ranges and masks
/// directly through [`IntoGroupRows`].
#[derive(Debug, Clone, Default)]
pub struct GroupRows {
    repr: GroupRowsRepr,
}

impl GroupRows {
    /// Every row of the row group (equivalent to `..`).
    #[inline]
    pub fn all() -> Self {
        Self {
            repr: GroupRowsRepr::All,
        }
    }

    /// No rows of the row group: reports [`SkipReason::Empty`](crate::SkipReason::Empty)
    /// for empty explicit selections and zero-row groups (unless skipped by
    /// the caller).
    #[inline]
    pub fn none() -> Self {
        Self {
            repr: GroupRowsRepr::None,
        }
    }

    /// Selects the part of `range` that falls within the group.
    /// An empty or inverted range selects no rows.
    pub fn range(range: impl RangeBounds<usize>) -> Self {
        Self {
            repr: GroupRowsRepr::Range(range.start_bound().cloned(), range.end_bound().cloned()),
        }
    }

    /// Selects rows in any of the given ranges. The reader clips ranges
    /// to the group, sorts them, and merges overlaps.
    pub fn ranges(ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        Self {
            repr: GroupRowsRepr::Ranges(ranges.into_iter().collect()),
        }
    }

    /// Selects the given zero-based positions in group order. Duplicates
    /// have no effect. An index outside the group causes scan creation to
    /// fail with `InvalidInput`.
    pub fn indices(indices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            repr: GroupRowsRepr::Indices(indices.into_iter().collect()),
        }
    }

    /// Selects each row whose bit is `true`. The mask must contain one
    /// bit per row in the group.
    #[inline]
    pub fn mask(mask: BitBuf) -> Self {
        Self {
            repr: GroupRowsRepr::Mask(mask),
        }
    }

    /// Excludes the part of `range` that falls within the group.
    ///
    /// In a group of ten rows, `8..15` excludes rows `8` and `9`.
    /// An empty or inverted range excludes nothing. `..` excludes every row.
    pub fn exclude_range(range: impl RangeBounds<usize>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeRange(
                range.start_bound().cloned(),
                range.end_bound().cloned(),
            ),
        }
    }

    /// Excludes rows in any of the given ranges.
    ///
    /// The reader clips ranges to the group, merges overlaps, and
    /// ignores empty or inverted ranges.
    pub fn exclude_ranges(ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeRanges(ranges.into_iter().collect()),
        }
    }

    /// Excludes the given zero-based positions in the group.
    ///
    /// Duplicates have no effect. An index outside the group causes
    /// scan creation to fail with `InvalidInput`.
    pub fn exclude_indices(indices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeIndices(indices.into_iter().collect()),
        }
    }

    /// Excludes each row whose bit is `true`.
    ///
    /// The mask must contain one bit per group row. The reader respects
    /// the bit offset of a sliced mask.
    #[inline]
    pub fn exclude_mask(mask: BitBuf) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeMask(mask),
        }
    }

    /// Moves out the internal representation during read-plan binding.
    #[inline]
    pub(crate) fn into_repr(self) -> GroupRowsRepr {
        self.repr
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Sealed conversion into row-group-local [`GroupRows`] accepted by
/// [`RowsBuilder::row_group`] and [`RowsBuilder::row_group_unfiltered`].
///
/// Implemented for [`GroupRows`], standard `usize` range types (`..`,
/// `a..b`, `a..`, `..b`, `a..=b`, `..=b`, `(Bound<usize>, Bound<usize>)`),
/// arrays/vectors/slices of `Range<usize>`, and [`BitBuf`]. Intentionally not
/// implemented for [`Rows`] so row-group plans cannot be nested.
pub trait IntoGroupRows: sealed::Sealed {
    /// Converts `self` into row-group-local [`GroupRows`].
    fn into_group_rows(self) -> GroupRows;
}

impl sealed::Sealed for GroupRows {}
impl IntoGroupRows for GroupRows {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        self
    }
}

impl sealed::Sealed for RangeFull {}
impl IntoGroupRows for RangeFull {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::all()
    }
}

impl sealed::Sealed for Range<usize> {}
impl IntoGroupRows for Range<usize> {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::range(self)
    }
}

impl sealed::Sealed for RangeFrom<usize> {}
impl IntoGroupRows for RangeFrom<usize> {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::range(self)
    }
}

impl sealed::Sealed for RangeTo<usize> {}
impl IntoGroupRows for RangeTo<usize> {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::range(self)
    }
}

impl sealed::Sealed for RangeInclusive<usize> {}
impl IntoGroupRows for RangeInclusive<usize> {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::range(self)
    }
}

impl sealed::Sealed for RangeToInclusive<usize> {}
impl IntoGroupRows for RangeToInclusive<usize> {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::range(self)
    }
}

impl sealed::Sealed for (Bound<usize>, Bound<usize>) {}
impl IntoGroupRows for (Bound<usize>, Bound<usize>) {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::range(self)
    }
}

impl<const N: usize> sealed::Sealed for [Range<usize>; N] {}
impl<const N: usize> IntoGroupRows for [Range<usize>; N] {
    fn into_group_rows(self) -> GroupRows {
        if N == 0 {
            GroupRows::none()
        } else {
            GroupRows::ranges(self)
        }
    }
}

impl sealed::Sealed for Vec<Range<usize>> {}
impl IntoGroupRows for Vec<Range<usize>> {
    fn into_group_rows(self) -> GroupRows {
        if self.is_empty() {
            GroupRows::none()
        } else {
            GroupRows::ranges(self)
        }
    }
}

impl sealed::Sealed for &[Range<usize>] {}
impl IntoGroupRows for &[Range<usize>] {
    fn into_group_rows(self) -> GroupRows {
        if self.is_empty() {
            GroupRows::none()
        } else {
            GroupRows::ranges(self.iter().cloned())
        }
    }
}

impl sealed::Sealed for BitBuf {}
impl IntoGroupRows for BitBuf {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::mask(self)
    }
}

#[cfg(test)]
mod tests {
    use par1_ir::BitBuilder;

    use super::*;

    #[test]
    fn exclude_constructors_store_expected_representations() {
        assert!(matches!(
            Rows::exclude_range(10..=20).into_repr(),
            RowsRepr::ExcludeRange(Bound::Included(10), Bound::Included(20))
        ));
        assert!(matches!(
            Rows::exclude_range(..5).into_repr(),
            RowsRepr::ExcludeRange(Bound::Unbounded, Bound::Excluded(5))
        ));
        assert!(matches!(
            Rows::exclude_indices([5, 1, 5]).into_repr(),
            RowsRepr::ExcludeIndices(v) if v == vec![5, 1, 5]
        ));
        assert!(matches!(
            Rows::exclude_ranges([10..20, 0..3]).into_repr(),
            RowsRepr::ExcludeRanges(v) if v == vec![10..20, 0..3]
        ));
        let mut b = BitBuilder::new(4);
        b.append_slice(&[true, false, true, false]);
        let buf = b.finish_bit_buf();
        assert!(matches!(
            Rows::exclude_mask(buf.clone()).into_repr(),
            RowsRepr::ExcludeMask(m) if m.len() == 4
        ));

        assert!(matches!(
            GroupRows::exclude_range(2..).into_repr(),
            GroupRowsRepr::ExcludeRange(Bound::Included(2), Bound::Unbounded)
        ));
        assert!(matches!(
            GroupRows::exclude_range(..).into_repr(),
            GroupRowsRepr::ExcludeRange(Bound::Unbounded, Bound::Unbounded)
        ));
        assert!(matches!(
            GroupRows::exclude_indices([3, 0, 3]).into_repr(),
            GroupRowsRepr::ExcludeIndices(v) if v == vec![3, 0, 3]
        ));
        assert!(matches!(
            GroupRows::exclude_ranges([2..5, 8..9]).into_repr(),
            GroupRowsRepr::ExcludeRanges(v) if v == vec![2..5, 8..9]
        ));
        assert!(matches!(
            GroupRows::exclude_mask(buf).into_repr(),
            GroupRowsRepr::ExcludeMask(m) if m.len() == 4
        ));

        let built = Rows::builder()
            .row_group(0, GroupRows::exclude_indices([1, 2]))
            .row_group_unfiltered(1, GroupRows::exclude_ranges(std::iter::once(0..4)))
            .build();
        let RowsRepr::Entries(entries) = built.into_repr() else {
            panic!("expected RowsRepr::Entries");
        };
        assert_eq!(entries.len(), 2);
        assert!(entries[0].apply_filters);
        assert!(!entries[1].apply_filters);
        assert!(matches!(
            entries[0].rows.clone().into_repr(),
            GroupRowsRepr::ExcludeIndices(_)
        ));
        assert!(matches!(
            entries[1].rows.clone().into_repr(),
            GroupRowsRepr::ExcludeRanges(_)
        ));
    }
}
