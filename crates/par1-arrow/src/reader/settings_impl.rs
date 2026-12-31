//! Arrow-specific read options and callback types.

use std::ops::{
    Bound, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
};
use std::{fmt, sync::Arc};

use crate::convert::boolean_buffer_to_bitmap;
use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field, FieldRef};
use par1_ir::schema::{IrField, IrType};

use super::virtual_type::{ParsedVirtualColumn, is_virtual_column, parse_virtual_column_field};
use super::{
    Collation, ColumnPredicate, ColumnSelector, Columns, DynamicPredicate, DynamicPredicateSource,
    FilterExpr, FloatComparison, ParquetError, PredicateSemantics, Result, filter_adapter,
};

/// Opaque single-column filter hook evaluated over an Arrow array or its
/// dictionary values.
///
/// For dictionary-encoded columns, the reader may pass the dictionary values
/// array to [`Self::filter`] once per dictionary page and cache the resulting
/// bitmask across all rows referencing that dictionary, combining it with
/// [`Self::passes_null`] for null keys. Implementations must therefore
/// evaluate each element independently of row position or batch length and
/// agree with [`Self::passes_null`] on NULL entries. When targeting a virtual
/// column ([`row_number`](super::row_number),
/// [`row_group_index`](super::row_group_index), or a registered
/// [`VirtualColumn`]), `values` is a non-null
/// [`Int64Array`](arrow_array::Int64Array).
/// Any `Fn(&dyn Array) -> Result<BooleanArray> + Send + Sync` closure
/// implements `ColumnFilter` with the default [`Self::passes_null`] (`false`).
/// Implement this trait on a named type when you need [`Self::passes_null`] to
/// return `true`.
pub trait ColumnFilter: Send + Sync {
    /// Returns one bit per input element; a NULL entry in the returned mask
    /// does not pass.
    fn filter(&self, values: &dyn Array) -> Result<BooleanArray>;

    /// Whether a logically NULL input value passes (defaults to `false`).
    fn passes_null(&self) -> bool {
        false
    }
}

impl<F> ColumnFilter for F
where
    F: Fn(&dyn Array) -> Result<BooleanArray> + Send + Sync,
{
    fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
        self(values)
    }
}

/// Tests rows in an Arrow [`RecordBatch`] containing the requested columns.
///
/// For example, `Columns::from([col("id"), row_number()])` supplies the
/// stored ID followed by the original row number. File columns come first
/// in schema order, then distinct virtual columns in selection order.
///
/// Any `Fn(&RecordBatch) -> Result<BooleanArray> + Send + Sync` closure
/// can serve as a batch filter.
pub trait BatchFilter: Send + Sync {
    /// Returns one bit per input row; a NULL entry in the returned mask does
    /// not pass.
    fn filter(&self, batch: &RecordBatch) -> Result<BooleanArray>;
}

impl<F> BatchFilter for F
where
    F: Fn(&RecordBatch) -> Result<BooleanArray> + Send + Sync,
{
    fn filter(&self, batch: &RecordBatch) -> Result<BooleanArray> {
        self(batch)
    }
}

/// A condition on the rows returned by a scan. Each row must pass every
/// filter enabled for its row group.
///
/// - Use [`Self::Expr`] (or convert a [`ColumnPredicate`] directly via `From`)
///   for a comparison such as `col("id").eq(42i64)` or a compound boolean
///   expression. Use [`Self::Dynamic`] when the condition can tighten during a
///   scan. Both can rule out rows before the reader fetches column data.
/// - Use [`Self::Column`] for a custom test on one column.
/// - Use [`Self::Batch`] for lists, maps, or a test involving several
///   columns. Request virtual columns explicitly. `Columns::All` gives
///   the filter only the file columns.
///
/// Single-column filters accept a primitive column, a non-repeated leaf
/// inside a struct, or a virtual column. Use a path, leaf index, or field
/// ID to select a nested leaf.
///
/// [`row_number`](super::row_number) and [`row_group_index`](super::row_group_index)
/// use zero-based file positions even when the output omits them. To test
/// a shifted row number, use `col("line")` with a virtual column registered
/// as `"line"`. If a file column has the same name, that lookup fails with
/// `InvalidInput`.
///
/// ```
/// use par1_arrow::reader::{ScanOptions, col, row_group_index, row_number};
///
/// let _options = ScanOptions::new()
///     .with_filter(col("id").eq(42i64))
///     .with_filter(row_number().between(0i64, 999i64))
///     .with_filter(row_group_index().is_in([0i64, 2i64]));
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub enum ScanFilter {
    /// A structured predicate or compound boolean expression combining
    /// [`ColumnPredicate`]s with `AND`, `OR`, and `NOT` under SQL three-valued
    /// logic.
    Expr(FilterExpr),
    /// A predicate on one column that can tighten during the read.
    Dynamic(DynamicPredicate),
    /// A custom test on one column.
    Column {
        /// The column.
        column: ColumnSelector,
        /// The filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// A custom test on a batch of selected columns.
    ///
    /// The batch contains file columns in schema order, then each virtual
    /// column once in the order first selected. Use [`Columns::Names`] or
    /// [`Columns::Selectors`] to include virtual columns.
    Batch {
        /// The columns supplied to the hook.
        columns: Columns,
        /// The filter hook.
        filter: Arc<dyn BatchFilter>,
    },
}

impl From<ColumnPredicate> for ScanFilter {
    fn from(predicate: ColumnPredicate) -> Self {
        Self::Expr(FilterExpr::from(predicate))
    }
}

impl From<FilterExpr> for ScanFilter {
    fn from(expr: FilterExpr) -> Self {
        Self::Expr(expr)
    }
}

impl From<DynamicPredicate> for ScanFilter {
    fn from(cond: DynamicPredicate) -> Self {
        Self::Dynamic(cond)
    }
}

impl ScanFilter {
    /// Builds a structured filter from a [`ColumnPredicate`] or [`FilterExpr`].
    #[must_use]
    pub fn expr(expr: impl Into<FilterExpr>) -> Self {
        Self::Expr(expr.into())
    }

    /// Builds a dynamically tightening single-column predicate filter.
    #[must_use]
    pub fn dynamic(
        column: impl Into<ColumnSelector>,
        source: Arc<dyn DynamicPredicateSource>,
    ) -> Self {
        Self::Dynamic(DynamicPredicate::new(column, source))
    }

    /// Builds an opaque single-column callback filter.
    #[must_use]
    pub fn column(column: impl Into<ColumnSelector>, filter: Arc<dyn ColumnFilter>) -> Self {
        Self::Column {
            column: column.into(),
            filter,
        }
    }

    /// Builds an opaque multi-column batch callback filter.
    #[must_use]
    pub fn batch(columns: Columns, filter: Arc<dyn BatchFilter>) -> Self {
        Self::Batch { columns, filter }
    }

    /// Replaces the comparison overrides on a [`ScanFilter::Expr`] or
    /// [`ScanFilter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_semantics(self, semantics: PredicateSemantics) -> Self {
        match self {
            Self::Expr(expr) => Self::Expr(expr.with_semantics(semantics)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_semantics(semantics)),
            other => other,
        }
    }

    /// Overrides floating-point comparisons on a [`ScanFilter::Expr`] or
    /// [`ScanFilter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_float_comparison(self, mode: FloatComparison) -> Self {
        match self {
            Self::Expr(expr) => Self::Expr(expr.with_float_comparison(mode)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_float_comparison(mode)),
            other => other,
        }
    }

    /// Overrides UTF-8 collation on a [`ScanFilter::Expr`] or
    /// [`ScanFilter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_collation(self, collation: Collation) -> Self {
        match self {
            Self::Expr(expr) => Self::Expr(expr.with_collation(collation)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_collation(collation)),
            other => other,
        }
    }

    /// Applies comparison defaults to rules not already overridden on a
    /// [`ScanFilter::Expr`] or [`ScanFilter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_default_semantics(self, defaults: PredicateSemantics) -> Self {
        match self {
            Self::Expr(expr) => Self::Expr(expr.with_default_semantics(defaults)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_default_semantics(defaults)),
            other => other,
        }
    }

    /// Applies a floating-point comparison default to rules not already
    /// overridden on a [`ScanFilter::Expr`] or [`ScanFilter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_default_float_comparison(self, mode: FloatComparison) -> Self {
        match self {
            Self::Expr(expr) => Self::Expr(expr.with_default_float_comparison(mode)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_default_float_comparison(mode)),
            other => other,
        }
    }

    /// Applies a UTF-8 collation default to rules not already overridden on a
    /// [`ScanFilter::Expr`] or [`ScanFilter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_default_collation(self, collation: Collation) -> Self {
        match self {
            Self::Expr(expr) => Self::Expr(expr.with_default_collation(collation)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_default_collation(collation)),
            other => other,
        }
    }

    // Keep native hooks private: their input must come from the decoder.
    pub(super) fn into_native(
        self,
        key_value_metadata: Option<Arc<[par1_format::metadata::KeyValue]>>,
    ) -> par1_reader::filter::ScanFilter {
        use par1_reader::filter::ScanFilter as Native;
        match self {
            ScanFilter::Expr(expr) => Native::Expr(expr),
            ScanFilter::Dynamic(cond) => Native::Dynamic(cond),
            ScanFilter::Column { column, filter } => Native::Column {
                column,
                filter: filter_adapter::column_filter(filter),
            },
            ScanFilter::Batch { columns, filter } => Native::Batch {
                columns,
                filter: filter_adapter::batch_filter(filter, key_value_metadata),
            },
        }
    }
}

impl fmt::Debug for ScanFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expr(expr) => f.debug_tuple("Expr").field(expr).finish(),
            Self::Dynamic(cond) => f.debug_tuple("Dynamic").field(cond).finish(),
            Self::Column { column, .. } => f
                .debug_struct("Column")
                .field("column", column)
                .finish_non_exhaustive(),
            Self::Batch { columns, .. } => f
                .debug_struct("Batch")
                .field("columns", columns)
                .finish_non_exhaustive(),
        }
    }
}

/// A column the reader computes from a row's position in the file.
///
/// - [`Self::row_number`] counts rows from zero across all row groups.
/// - [`Self::row_group_index`] counts row groups from zero. Every row in
///   the same group gets the same value.
///
/// Add columns with [`ScanOptions::with_virtual_column`](super::ScanOptions::with_virtual_column).
/// They follow the projected file columns in the order you add them.
/// Selecting, filtering, or reordering row groups preserves the original
/// positions. Reading a group twice gives the same values both times.
///
/// For one-based numbering, use [`Self::row_number_with_offset`] with
/// offset `1`. For a column named `"line"`, `col("line")` then sees `1`
/// on the first row, while `row_number()` and [`Rows`] still use `0`.
/// Offsets can be negative. Every selected value must fit in `i64`.
///
/// The field must have type [`DataType::Int64`]. The reader preserves its name,
/// nullability, and metadata, and always produces non-null values.
///
/// The constructors create plain fields, so [`is_virtual_column`] returns
/// `false` for them. To preserve an Arrow extension, convert an annotated
/// field with `VirtualColumn::try_from(&field_ref)`. The extension must
/// match the kind of virtual column.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VirtualColumn {
    /// The file-global row number (`DataType::Int64`), shifted by `offset`
    /// (`0` yields 0-based file-global row indices).
    RowNumber {
        /// Output Arrow schema field (must have [`DataType::Int64`]).
        field: FieldRef,
        /// Signed starting offset added to every 0-based file row index.
        offset: i64,
    },
    /// The file-global 0-based row group index ([`DataType::Int64`]).
    RowGroupIndex {
        /// Output Arrow schema field (must have [`DataType::Int64`]).
        field: FieldRef,
    },
}

impl VirtualColumn {
    /// Creates a plain `Int64` column of zero-based row numbers in the file.
    pub fn row_number(name: impl Into<String>) -> Self {
        Self::row_number_with_offset(name, 0)
    }

    /// Adds `offset` to each original row number. Use `1` to number rows
    /// from one. The scan offset still counts rows to skip after filtering.
    pub fn row_number_with_offset(name: impl Into<String>, offset: i64) -> Self {
        Self::RowNumber {
            field: Arc::new(Field::new(name, DataType::Int64, false)),
            offset,
        }
    }

    /// Creates a plain `Int64` column with the zero-based index of each
    /// row's group in the file.
    pub fn row_group_index(name: impl Into<String>) -> Self {
        Self::RowGroupIndex {
            field: Arc::new(Field::new(name, DataType::Int64, false)),
        }
    }

    /// Returns the output schema field declared for this virtual column.
    #[inline]
    pub fn field(&self) -> &FieldRef {
        match self {
            Self::RowNumber { field, .. } | Self::RowGroupIndex { field } => field,
        }
    }

    /// Returns the starting offset for [`Self::RowNumber`], or `None` for
    /// [`Self::RowGroupIndex`].
    #[inline]
    pub const fn row_number_offset(&self) -> Option<i64> {
        match self {
            Self::RowNumber { offset, .. } => Some(*offset),
            Self::RowGroupIndex { .. } => None,
        }
    }
}

impl TryFrom<&FieldRef> for VirtualColumn {
    type Error = ParquetError;

    fn try_from(field: &FieldRef) -> Result<Self> {
        match parse_virtual_column_field(field.as_ref())? {
            ParsedVirtualColumn::RowNumber => Ok(Self::RowNumber {
                field: Arc::clone(field),
                offset: 0,
            }),
            ParsedVirtualColumn::RowGroupIndex => Ok(Self::RowGroupIndex {
                field: Arc::clone(field),
            }),
        }
    }
}

impl TryFrom<VirtualColumn> for par1_reader::settings::VirtualColumn {
    type Error = ParquetError;

    fn try_from(value: VirtualColumn) -> Result<Self> {
        let checked = |field: &Field, expected: ParsedVirtualColumn, variant: &str| {
            if is_virtual_column(field) {
                let parsed = parse_virtual_column_field(field)?;
                if parsed != expected {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "VirtualColumn::{variant} field {:?} has mismatched extension type {:?}",
                        field.name(),
                        field.extension_type_name().unwrap_or_default(),
                    )));
                }
            } else if *field.data_type() != DataType::Int64 {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "VirtualColumn::{variant} field {:?} must have type Int64, got {}",
                    field.name(),
                    field.data_type()
                )));
            }
            Ok(
                IrField::new(field.name(), IrType::Int64, field.is_nullable())
                    .with_metadata(field.metadata().clone()),
            )
        };
        match value {
            VirtualColumn::RowNumber { field, offset } => Ok(Self::RowNumber {
                field: checked(&field, ParsedVirtualColumn::RowNumber, "RowNumber")?,
                offset,
            }),
            VirtualColumn::RowGroupIndex { field } => Ok(Self::RowGroupIndex {
                field: checked(&field, ParsedVirtualColumn::RowGroupIndex, "RowGroupIndex")?,
            }),
        }
    }
}

#[derive(Debug, Clone, Default)]
enum RowsRepr {
    #[default]
    All,
    None,
    Range(Bound<u64>, Bound<u64>),
    Ranges(Vec<Range<u64>>),
    Indices(Vec<u64>),
    Mask(BooleanBuffer),
    ExcludeRange(Bound<u64>, Bound<u64>),
    ExcludeRanges(Vec<Range<u64>>),
    ExcludeIndices(Vec<u64>),
    ExcludeMask(BooleanBuffer),
    RowGroups(Vec<usize>),
    Entries(Vec<GroupEntry>),
}

#[derive(Debug, Clone)]
struct GroupEntry {
    row_group: usize,
    rows: GroupRows,
    apply_filters: bool,
}

#[derive(Debug, Clone, Default)]
enum GroupRowsRepr {
    #[default]
    All,
    None,
    Range(Bound<usize>, Bound<usize>),
    Ranges(Vec<Range<usize>>),
    Indices(Vec<usize>),
    Mask(BooleanBuffer),
    ExcludeRange(Bound<usize>, Bound<usize>),
    ExcludeRanges(Vec<Range<usize>>),
    ExcludeIndices(Vec<usize>),
    ExcludeMask(BooleanBuffer),
}

/// Selects rows before the scan applies filters, offset, and limit.
/// Pass the selection to [`ScanOptions::with_rows`](super::ScanOptions::with_rows).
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
/// [`ParquetFile::scan`](super::ParquetFile::scan) rejects invalid row or group
/// indices and masks of the wrong length with
/// [`InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
/// This applies to exclusions too.
///
/// The reader plans selections from footer row counts alone. When you
/// select or exclude file rows by range, index, or mask, groups with no
/// selected rows produce no [`RowGroupSkipped`](super::ScanPoll::RowGroupSkipped)
/// event. Scheduling a group explicitly keeps it in the plan even when
/// its selection is empty. The scan reports [`SkipReason::Empty`](super::SkipReason::Empty)
/// for that occurrence.
///
/// # Example
///
/// ```
/// use arrow_buffer::BooleanBuffer;
/// use par1_arrow::reader::{GroupRows, Rows};
///
/// let file_slice = Rows::range(800..1200);
/// let deleted = Rows::exclude_indices([5, 42, 10_000]);
/// let groups = Rows::row_groups([2, 0, 2]);
/// let rg_mask = BooleanBuffer::from(vec![true, false, true, false]);
/// let per_group = Rows::builder()
///     .row_group(0, ..)
///     .row_group(1, rg_mask)
///     .row_group(2, 100..200)
///     .row_group(2, [0..10, 20..30])
///     .row_group(3, GroupRows::exclude_indices([0, 7]))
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
    /// bit per row in the file. The reader shares the Arrow buffer
    /// and respects the bit offset of a sliced mask.
    #[inline]
    pub fn mask(mask: BooleanBuffer) -> Self {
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
    /// The mask must contain one bit per file row. The reader shares the
    /// Arrow buffer and respects the bit offset of a sliced mask.
    #[inline]
    pub fn exclude_mask(mask: BooleanBuffer) -> Self {
        Self {
            repr: RowsRepr::ExcludeMask(mask),
        }
    }

    /// Every row of a single physical `row_group`. Fails
    /// [`ParquetFile::scan`](super::ParquetFile::scan) with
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
    /// [`ParquetFile::scan`](super::ParquetFile::scan) with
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

    pub(super) fn try_into_native(self) -> Result<par1_reader::Rows> {
        Ok(match self.repr {
            RowsRepr::All => par1_reader::Rows::all(),
            RowsRepr::None => par1_reader::Rows::none(),
            RowsRepr::Range(s, e) => par1_reader::Rows::range((s, e)),
            RowsRepr::Ranges(rs) => par1_reader::Rows::ranges(rs),
            RowsRepr::Indices(idxs) => par1_reader::Rows::indices(idxs),
            RowsRepr::Mask(buf) => par1_reader::Rows::mask(boolean_buffer_to_bitmap(&buf)?),
            RowsRepr::ExcludeRange(s, e) => par1_reader::Rows::exclude_range((s, e)),
            RowsRepr::ExcludeRanges(rs) => par1_reader::Rows::exclude_ranges(rs),
            RowsRepr::ExcludeIndices(idxs) => par1_reader::Rows::exclude_indices(idxs),
            RowsRepr::ExcludeMask(buf) => {
                par1_reader::Rows::exclude_mask(boolean_buffer_to_bitmap(&buf)?)
            }
            RowsRepr::RowGroups(rgs) => par1_reader::Rows::row_groups(rgs),
            RowsRepr::Entries(entries) => {
                let mut builder = par1_reader::Rows::builder();
                for entry in entries {
                    let group = entry.rows.try_into_native()?;
                    if entry.apply_filters {
                        builder.push_row_group(entry.row_group, group);
                    } else {
                        builder.push_row_group_unfiltered(entry.row_group, group);
                    }
                }
                builder.build()
            }
        })
    }
}

/// Builds a [`Rows`] selection one row group at a time.
///
/// The scan visits groups in the order you add them. You can read the
/// same group more than once with different selections or filters.
/// An invalid group index causes scan creation to fail with `InvalidInput`.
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

    /// No rows of the row group: reports
    /// [`SkipReason::Empty`](super::SkipReason::Empty) for empty explicit
    /// selections and zero-row groups (unless skipped by the caller).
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
    /// bit per row in the group. The reader shares the Arrow buffer
    /// and respects the bit offset of a sliced mask.
    #[inline]
    pub fn mask(mask: BooleanBuffer) -> Self {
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
    /// The mask must contain one bit per group row. The reader shares the
    /// Arrow buffer and respects the bit offset of a sliced mask.
    #[inline]
    pub fn exclude_mask(mask: BooleanBuffer) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeMask(mask),
        }
    }

    fn try_into_native(self) -> Result<par1_reader::GroupRows> {
        Ok(match self.repr {
            GroupRowsRepr::All => par1_reader::GroupRows::all(),
            GroupRowsRepr::None => par1_reader::GroupRows::none(),
            GroupRowsRepr::Range(s, e) => par1_reader::GroupRows::range((s, e)),
            GroupRowsRepr::Ranges(rs) => par1_reader::GroupRows::ranges(rs),
            GroupRowsRepr::Indices(idxs) => par1_reader::GroupRows::indices(idxs),
            GroupRowsRepr::Mask(buf) => {
                par1_reader::GroupRows::mask(boolean_buffer_to_bitmap(&buf)?)
            }
            GroupRowsRepr::ExcludeRange(s, e) => par1_reader::GroupRows::exclude_range((s, e)),
            GroupRowsRepr::ExcludeRanges(rs) => par1_reader::GroupRows::exclude_ranges(rs),
            GroupRowsRepr::ExcludeIndices(idxs) => par1_reader::GroupRows::exclude_indices(idxs),
            GroupRowsRepr::ExcludeMask(buf) => {
                par1_reader::GroupRows::exclude_mask(boolean_buffer_to_bitmap(&buf)?)
            }
        })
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
/// arrays/vectors/slices of `Range<usize>`, and Arrow [`BooleanBuffer`].
/// Intentionally not implemented for [`Rows`] so row-group plans cannot be
/// nested.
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

impl sealed::Sealed for BooleanBuffer {}
impl IntoGroupRows for BooleanBuffer {
    #[inline]
    fn into_group_rows(self) -> GroupRows {
        GroupRows::mask(self)
    }
}
