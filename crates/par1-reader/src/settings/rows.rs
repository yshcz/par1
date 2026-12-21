//! Row selection requests ([`Rows`], [`RowsBuilder`], [`GroupRows`],
//! [`IntoGroupRows`]) passed to
//! [`ScanOptions::with_rows`](crate::ScanOptions::with_rows).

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

/// The rows of a Parquet file to read, passed to
/// [`ScanOptions::with_rows`](crate::ScanOptions::with_rows).
///
/// Row selection runs before [`Filter`](crate::Filter) predicates,
/// [`ScanOptions::with_offset`](crate::ScanOptions::with_offset), and
/// [`ScanOptions::with_limit`](crate::ScanOptions::with_limit). Binding a
/// `Rows` request inside [`ParquetFile::scan`](crate::ParquetFile::scan)
/// reads only row-group row counts from the footer (decoding zero column
/// chunks under [`FooterMode::Lazy`](crate::FooterMode::Lazy)).
///
/// Constructors fall into two models:
///
/// - **File-coordinate selection** ([`Self::range`], [`Self::ranges`],
///   [`Self::indices`], [`Self::mask`], [`Self::exclude_range`],
///   [`Self::exclude_ranges`], [`Self::exclude_indices`],
///   [`Self::exclude_mask`]): addresses 0-based
///   original file rows in file order. Exclusion constructors select the
///   complement of the named rows and compile sparse exclusions directly into
///   surviving runs without allocating a file-sized bitmap. Row groups with
///   zero surviving rows are omitted from the plan (they decode zero column
///   chunks and do not emit [`ScanPoll::RowGroupSkipped`](crate::ScanPoll::RowGroupSkipped)).
///   Ranges past the end of the file are clamped, while out-of-bounds
///   `indices`/`exclude_indices` or a mismatched `mask`/`exclude_mask` length
///   fail [`ParquetFile::scan`](crate::ParquetFile::scan) with
///   [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
/// - **Explicit row-group scheduling** ([`Self::row_group`],
///   [`Self::row_groups`], [`Self::builder`]): schedules physical row-group
///   occurrences in caller order, allowing repeats. Out-of-bounds row-group
///   indices fail [`ParquetFile::scan`](crate::ParquetFile::scan) with
///   [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput),
///   and explicit empty [`RowsBuilder`] entries remain in the plan and report
///   [`SkipReason::Empty`](crate::SkipReason::Empty).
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

    /// Original file rows falling inside `range`, clamped to the file's row
    /// count. Empty or inverted ranges select zero rows.
    pub fn range(range: impl RangeBounds<u64>) -> Self {
        Self {
            repr: RowsRepr::Range(range.start_bound().cloned(), range.end_bound().cloned()),
        }
    }

    /// Union of original file row ranges `ranges`, clamped to the file's row
    /// count, sorted, and merged on bind. Empty or inverted ranges are ignored.
    pub fn ranges(ranges: impl IntoIterator<Item = Range<u64>>) -> Self {
        Self {
            repr: RowsRepr::Ranges(ranges.into_iter().collect()),
        }
    }

    /// Original 0-based file row indices `indices`, sorted and deduplicated in
    /// file order on bind. Any index outside `0..file_rows` fails
    /// [`ParquetFile::scan`](crate::ParquetFile::scan) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn indices(indices: impl IntoIterator<Item = u64>) -> Self {
        Self {
            repr: RowsRepr::Indices(indices.into_iter().collect()),
        }
    }

    /// Original file rows selected by `mask` (bit `i` corresponds to file row
    /// `i`). Its length must match the file's total row count; otherwise
    /// [`ParquetFile::scan`](crate::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    #[inline]
    pub fn mask(mask: BitBuf) -> Self {
        Self {
            repr: RowsRepr::Mask(mask),
        }
    }

    /// All original file rows except those falling inside `range`, clamped to
    /// `0..file_rows`.
    ///
    /// Empty, inverted, or out-of-bounds ranges exclude zero rows (selecting
    /// all rows); an unbounded range (`..`) excludes every row. Completely
    /// excluded row groups are omitted from the scan plan without decoding
    /// column chunks.
    pub fn exclude_range(range: impl RangeBounds<u64>) -> Self {
        Self {
            repr: RowsRepr::ExcludeRange(range.start_bound().cloned(), range.end_bound().cloned()),
        }
    }

    /// All original file rows except those falling inside any range of `ranges`.
    ///
    /// Excluded ranges are clamped to `0..file_rows`, sorted, and merged on bind;
    /// empty or inverted ranges are ignored. Completely excluded row groups are
    /// omitted from the scan plan without decoding column chunks.
    pub fn exclude_ranges(ranges: impl IntoIterator<Item = Range<u64>>) -> Self {
        Self {
            repr: RowsRepr::ExcludeRanges(ranges.into_iter().collect()),
        }
    }

    /// All original file rows except the 0-based file row indices in `indices`.
    ///
    /// Indices are sorted, deduplicated, and complemented into surviving runs on
    /// bind without allocating a file-sized bitmap. Completely excluded row
    /// groups are omitted from the scan plan without decoding column chunks. Any
    /// index `>= file_rows` fails [`ParquetFile::scan`](crate::ParquetFile::scan)
    /// with [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn exclude_indices(indices: impl IntoIterator<Item = u64>) -> Self {
        Self {
            repr: RowsRepr::ExcludeIndices(indices.into_iter().collect()),
        }
    }

    /// All original file rows whose bit in `mask` is `false` (bit `i == true`
    /// excludes file row `i`).
    ///
    /// Respects any bit offset on `mask`. Completely excluded row groups are
    /// omitted from the scan plan without decoding column chunks. The mask
    /// length must equal the file's total row count; otherwise
    /// [`ParquetFile::scan`](crate::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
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

/// Builds a [`Rows`] plan with explicit per-row-group selections and optional
/// per-entry filter bypass.
///
/// Each [`row_group`](Self::row_group) or
/// [`row_group_unfiltered`](Self::row_group_unfiltered) call appends one plan
/// entry in order; the same physical row group may appear multiple times with
/// independent selections. Any out-of-bounds row-group index fails
/// [`ParquetFile::scan`](crate::ParquetFile::scan) with
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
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

    /// Appends `row_group` selecting `rows` in row-group-local coordinates,
    /// bypassing all registered row filters for this entry.
    ///
    /// Bypassing filters skips **every** filter registered on the scan for
    /// this row group — including [`Filter::Dynamic`](crate::Filter::Dynamic),
    /// virtual-column filters (`row_number`, `row_group_index`, or registered
    /// [`VirtualColumn`](crate::VirtualColumn) predicates), and physical
    /// column/batch filters. Use only when external pruning guarantees every
    /// selected row in this entry passes all configured filters; global
    /// `OFFSET` ([`ScanOptions::with_offset`](crate::ScanOptions::with_offset))
    /// and `LIMIT` ([`ScanOptions::with_limit`](crate::ScanOptions::with_limit))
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

    /// Appends an unfiltered `row_group` entry in place, bypassing all
    /// registered filters (including [`Filter::Dynamic`](crate::Filter::Dynamic)
    /// and virtual-column filters) as in [`Self::row_group_unfiltered`].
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

/// Row selection within a single row group, in 0-based row-group-local
/// coordinates.
///
/// Supports both inclusion constructors ([`Self::all`], [`Self::none`],
/// [`Self::range`], [`Self::ranges`], [`Self::indices`], [`Self::mask`]) and
/// exclusion constructors ([`Self::exclude_range`], [`Self::exclude_ranges`],
/// [`Self::exclude_indices`], [`Self::exclude_mask`]). Pass directly or via
/// [`IntoGroupRows`] (`..`, `10..20`, `[0..10, 20..30]`, or a [`BitBuf`]) to
/// [`RowsBuilder::row_group`] or [`RowsBuilder::row_group_unfiltered`].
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

    /// Row-group-local rows falling inside `range`, clamped to `0..rg_rows`.
    /// Empty or inverted ranges select zero rows.
    pub fn range(range: impl RangeBounds<usize>) -> Self {
        Self {
            repr: GroupRowsRepr::Range(range.start_bound().cloned(), range.end_bound().cloned()),
        }
    }

    /// Union of row-group-local ranges, clamped to `0..rg_rows`, sorted, and
    /// merged on bind. Empty or inverted ranges are ignored.
    pub fn ranges(ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        Self {
            repr: GroupRowsRepr::Ranges(ranges.into_iter().collect()),
        }
    }

    /// Row-group-local 0-based indices, sorted and deduplicated on bind. Any
    /// index `>= rg_rows` fails [`ParquetFile::scan`](crate::ParquetFile::scan)
    /// with [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn indices(indices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            repr: GroupRowsRepr::Indices(indices.into_iter().collect()),
        }
    }

    /// Row-group-local selection bitmap whose length must match `rg_rows`;
    /// otherwise [`ParquetFile::scan`](crate::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    #[inline]
    pub fn mask(mask: BitBuf) -> Self {
        Self {
            repr: GroupRowsRepr::Mask(mask),
        }
    }

    /// All rows in the row group except those falling inside the 0-based
    /// row-group-local `range`, clamped to `0..rg_rows`.
    ///
    /// Empty, inverted, or out-of-bounds ranges exclude zero rows (selecting
    /// all rows); an unbounded range (`..`) excludes every row. An explicit
    /// entry whose rows are all excluded reports
    /// [`SkipReason::Empty`](crate::SkipReason::Empty).
    pub fn exclude_range(range: impl RangeBounds<usize>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeRange(
                range.start_bound().cloned(),
                range.end_bound().cloned(),
            ),
        }
    }

    /// All rows in the row group except those falling inside any 0-based
    /// row-group-local range of `ranges`.
    ///
    /// Excluded ranges are clamped to `0..rg_rows`, sorted, and merged on bind;
    /// empty or inverted ranges are ignored. An explicit entry whose rows are
    /// all excluded reports [`SkipReason::Empty`](crate::SkipReason::Empty).
    pub fn exclude_ranges(ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeRanges(ranges.into_iter().collect()),
        }
    }

    /// All rows in the row group except the 0-based row-group-local `indices`.
    ///
    /// Indices are sorted, deduplicated, and complemented into surviving runs on
    /// bind. Any index `>= rg_rows` fails [`ParquetFile::scan`](crate::ParquetFile::scan)
    /// with [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    /// An explicit entry whose rows are all excluded reports
    /// [`SkipReason::Empty`](crate::SkipReason::Empty).
    pub fn exclude_indices(indices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeIndices(indices.into_iter().collect()),
        }
    }

    /// All rows in the row group whose bit in `mask` is `false` (bit
    /// `i == true` excludes row-group-local row `i`).
    ///
    /// Respects any bit offset on `mask`. Its length must match `rg_rows`;
    /// otherwise [`ParquetFile::scan`](crate::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    /// An explicit entry whose rows are all excluded reports
    /// [`SkipReason::Empty`](crate::SkipReason::Empty).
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
