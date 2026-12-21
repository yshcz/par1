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
    ColumnCondition, ColumnSelector, Columns, DynamicFilter, ParquetError, Predicate, Result,
    filter_adapter,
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
pub trait ArrayFilter: Send + Sync {
    /// Returns one bit per input element; a NULL entry in the returned mask
    /// does not pass.
    fn filter(&self, values: &dyn Array) -> Result<BooleanArray>;

    /// Whether a logically NULL input value passes (defaults to `false`).
    fn passes_null(&self) -> bool {
        false
    }
}

/// Opaque multi-column filter hook evaluated over a projected Arrow
/// [`RecordBatch`].
///
/// Selected physical columns appear first in read-schema order, followed by
/// any selected virtual columns (from [`Columns::names`] or
/// [`Columns::Selectors`], such as `Columns::from([col("id"), row_number()])`)
/// in first-appearance selection order. Any closure
/// `Fn(&RecordBatch) -> Result<BooleanArray> + Send + Sync` implements
/// `BatchFilter` via the blanket implementation below.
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

/// Pushdown filter registered on an Arrow read; a row is returned only if it
/// passes every registered filter.
///
/// Register filters with
/// [`ScanOptions::with_filter`](super::ScanOptions::with_filter) or
/// [`ScanOptions::with_filters`](super::ScanOptions::with_filters). Structured
/// [`Filter::Pred`] and [`Filter::Dynamic`] predicates participate in metadata
/// pruning (row-group statistics, Bloom filters, page indexes, and zero-I/O
/// virtual-column pruning) and page-level evaluation; [`Filter::Column`] and
/// [`Filter::Batch`] run opaque Arrow hooks during row-window evaluation.
///
/// Filters may target physical columns (`col("score")`,
/// [`ColumnSelector::path`], [`ColumnSelector::field_id`],
/// [`ColumnSelector::leaf`]) or virtual columns via
/// [`row_number`](super::row_number),
/// [`row_group_index`](super::row_group_index), or a registered
/// [`VirtualColumn`]'s name. Explicit [`row_number`](super::row_number) always
/// addresses 0-based file coordinates, whereas `col(name)` on a registered
/// [`VirtualColumn::RowNumber`] applies its configured `offset` (ambiguous
/// names matching both a physical and virtual column fail scan construction).
/// In [`Filter::Batch`], [`Columns::All`] remains physical-only, while
/// [`Columns::names`] and [`Columns::Selectors`] may select pure-virtual or
/// mixed physical and virtual columns.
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
pub enum Filter {
    /// A structured predicate on one column.
    Pred {
        /// The column.
        column: ColumnSelector,
        /// The predicate.
        pred: Predicate,
        /// Whether NULL values also pass.
        null_allowed: bool,
    },
    /// A predicate on one column that can tighten during the read.
    Dynamic {
        /// The column.
        column: ColumnSelector,
        /// The predicate source.
        source: Arc<dyn DynamicFilter>,
    },
    /// An opaque filter hook on one column.
    Column {
        /// The column.
        column: ColumnSelector,
        /// The filter hook.
        filter: Arc<dyn ArrayFilter>,
    },
    /// An opaque filter hook over selected columns.
    Batch {
        /// The columns supplied to the hook.
        columns: Columns,
        /// The filter hook.
        filter: Arc<dyn BatchFilter>,
    },
}

impl From<ColumnCondition> for Filter {
    fn from(cond: ColumnCondition) -> Self {
        Self::Pred {
            column: cond.column,
            pred: cond.pred,
            null_allowed: cond.null_allowed,
        }
    }
}

impl Filter {
    // Keep native hooks private: their input must come from the decoder.
    pub(super) fn into_native(self) -> par1_reader::filter::Filter {
        use par1_reader::filter::Filter as Native;
        match self {
            Filter::Pred {
                column,
                pred,
                null_allowed,
            } => Native::Pred {
                column,
                pred,
                null_allowed,
            },
            Filter::Dynamic { column, source } => Native::Dynamic { column, source },
            Filter::Column { column, filter } => Native::Column {
                column,
                filter: filter_adapter::column_filter(filter),
            },
            Filter::Batch { columns, filter } => Native::Batch {
                columns,
                filter: filter_adapter::batch_filter(filter),
            },
        }
    }
}

impl fmt::Debug for Filter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pred {
                column,
                pred,
                null_allowed,
            } => f
                .debug_struct("Pred")
                .field("column", column)
                .field("pred", pred)
                .field("null_allowed", null_allowed)
                .finish(),
            Self::Dynamic { column, source } => f
                .debug_struct("Dynamic")
                .field("column", column)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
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

/// A column synthesized by the reader instead of read from Parquet column
/// chunks, appended in registration order after the projected physical
/// columns via
/// [`ScanOptions::with_virtual_column`](super::ScanOptions::with_virtual_column)
/// or
/// [`ScanOptions::with_virtual_columns`](super::ScanOptions::with_virtual_columns).
///
/// Underlying coordinates are file-global and 0-based, derived from the file's
/// row-group metadata regardless of pruning, [`Rows`] subsetting or reordering,
/// or row selections. For [`Self::RowNumber`], `offset` shifts only the
/// materialized row-number values (`offset + file_row_offset + row_in_group`),
/// while [`Rows`] and
/// [`ParquetScan::planned_row_range`](super::ParquetScan::planned_row_range)
/// coordinates remain 0-based. Any signed `i64` `offset` (including negative
/// values) is permitted as long as every planned selected row's shifted value
/// stays within `i64::MIN..=i64::MAX`.
///
/// Values are always non-null; the field's name, nullability flag, and metadata
/// (such as `parquet.virtual.*` extension metadata or `PARQUET:field_id`) are
/// preserved in the output schema, while its [`DataType`] must be
/// [`DataType::Int64`] for both [`Self::RowNumber`] and
/// [`Self::RowGroupIndex`]. If the field carries a `parquet.virtual.*`
/// extension type name ([`is_virtual_column`](super::is_virtual_column) is
/// `true`), its extension metadata is validated strictly and must match the
/// `VirtualColumn` variant.
///
/// The convenience constructors ([`Self::row_number`],
/// [`Self::row_number_with_offset`], and [`Self::row_group_index`]) build plain
/// [`DataType::Int64`] fields without `parquet.virtual.*` extension metadata
/// (so [`is_virtual_column`](super::is_virtual_column) returns `false` on
/// `vc.field()`). Fields annotated with
/// [`.with_extension_type(RowNumber)`](super::RowNumber) or
/// [`.with_extension_type(RowGroupIndex)`](super::RowGroupIndex) satisfy
/// [`is_virtual_column`](super::is_virtual_column), convert directly via
/// `VirtualColumn::try_from(&field_ref)`, and retain their extension metadata
/// in output schemas. Registered virtual columns can also be filtered by name
/// via [`col`](super::col) (applying any configured `offset`), or unprojected
/// via [`row_number`](super::row_number) and
/// [`row_group_index`](super::row_group_index).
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
    /// Names a non-null 0-based virtual row-number column (`DataType::Int64`).
    ///
    /// Produces a plain [`DataType::Int64`] [`Field`] without
    /// `parquet.virtual.*` extension metadata (so
    /// [`is_virtual_column`](super::is_virtual_column) is `false` for
    /// `vc.field()`). To carry `parquet.virtual.row_number` extension metadata,
    /// annotate a [`Field`] with `.with_extension_type(RowNumber)` and convert
    /// it via `VirtualColumn::try_from(&field)` (or construct
    /// [`Self::RowNumber`] directly).
    pub fn row_number(name: impl Into<String>) -> Self {
        Self::row_number_with_offset(name, 0)
    }

    /// Names a non-null virtual row-number column (`DataType::Int64`) shifted
    /// by signed `offset` (`offset + file_row_index`).
    ///
    /// Produces a plain [`DataType::Int64`] [`Field`] without
    /// `parquet.virtual.*` extension metadata (so
    /// [`is_virtual_column`](super::is_virtual_column) is `false` for
    /// `vc.field()`).
    pub fn row_number_with_offset(name: impl Into<String>, offset: i64) -> Self {
        Self::RowNumber {
            field: Arc::new(Field::new(name, DataType::Int64, false)),
            offset,
        }
    }

    /// Names a non-null virtual row-group index column (`DataType::Int64`).
    ///
    /// Produces a plain [`DataType::Int64`] [`Field`] without
    /// `parquet.virtual.*` extension metadata (so
    /// [`is_virtual_column`](super::is_virtual_column) is `false` for
    /// `vc.field()`). To carry `parquet.virtual.row_group_index` extension
    /// metadata, annotate a [`Field`] with
    /// `.with_extension_type(RowGroupIndex)` and convert it via
    /// `VirtualColumn::try_from(&field)` (or construct [`Self::RowGroupIndex`]
    /// directly).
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

/// The rows of a Parquet file to read, passed to
/// [`ScanOptions::with_rows`](super::ScanOptions::with_rows).
///
/// Row selection runs before [`Filter`] predicates,
/// [`ScanOptions::with_offset`](super::ScanOptions::with_offset), and
/// [`ScanOptions::with_limit`](super::ScanOptions::with_limit). Binding a
/// `Rows` request inside [`ParquetFile::scan`](super::ParquetFile::scan)
/// reads only row-group row counts from the footer (decoding zero column
/// chunks under [`FooterMode::Lazy`](super::FooterMode::Lazy)).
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
///   chunks and do not emit
///   [`ScanPoll::RowGroupSkipped`](super::ScanPoll::RowGroupSkipped)). Ranges
///   past the end of the file are clamped, while out-of-bounds
///   `indices`/`exclude_indices` or a mismatched `mask`/`exclude_mask` length
///   fail [`ParquetFile::scan`](super::ParquetFile::scan) with
///   [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
///   [`BooleanBuffer`] masks share their underlying Arrow buffer without
///   copying, including sliced views with non-zero bit offsets.
/// - **Explicit row-group scheduling** ([`Self::row_group`],
///   [`Self::row_groups`], [`Self::builder`]): schedules physical row-group
///   occurrences in caller order, allowing repeats. Out-of-bounds row-group
///   indices fail [`ParquetFile::scan`](super::ParquetFile::scan) with
///   [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput),
///   and explicit empty [`RowsBuilder`] entries remain in the plan and report
///   [`SkipReason::Empty`](super::SkipReason::Empty).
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
    /// [`ParquetFile::scan`](super::ParquetFile::scan) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn indices(indices: impl IntoIterator<Item = u64>) -> Self {
        Self {
            repr: RowsRepr::Indices(indices.into_iter().collect()),
        }
    }

    /// Original file rows selected by `mask` (bit `i` corresponds to file row
    /// `i`), sharing its underlying Arrow buffer without copying (including
    /// sliced views with non-zero bit offsets). Its length must match the
    /// file's total row count; otherwise
    /// [`ParquetFile::scan`](super::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    #[inline]
    pub fn mask(mask: BooleanBuffer) -> Self {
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

    /// All original file rows except those falling inside any range of
    /// `ranges`.
    ///
    /// Excluded ranges are clamped to `0..file_rows`, sorted, and merged on
    /// bind; empty or inverted ranges are ignored. Completely excluded row
    /// groups are omitted from the scan plan without decoding column chunks.
    pub fn exclude_ranges(ranges: impl IntoIterator<Item = Range<u64>>) -> Self {
        Self {
            repr: RowsRepr::ExcludeRanges(ranges.into_iter().collect()),
        }
    }

    /// All original file rows except the 0-based file row indices in
    /// `indices`.
    ///
    /// Indices are sorted, deduplicated, and complemented into surviving runs
    /// on bind without allocating a file-sized bitmap. Completely excluded row
    /// groups are omitted from the scan plan without decoding column chunks.
    /// Any index `>= file_rows` fails
    /// [`ParquetFile::scan`](super::ParquetFile::scan) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn exclude_indices(indices: impl IntoIterator<Item = u64>) -> Self {
        Self {
            repr: RowsRepr::ExcludeIndices(indices.into_iter().collect()),
        }
    }

    /// All original file rows whose bit in `mask` is `false` (bit `i == true`
    /// excludes file row `i`), sharing its underlying Arrow buffer without
    /// copying (including sliced views with non-zero bit offsets).
    ///
    /// Completely excluded row groups are omitted from the scan plan without
    /// decoding column chunks. The mask length must equal the file's total row
    /// count; otherwise [`ParquetFile::scan`](super::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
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

/// Builds an Arrow [`Rows`] plan with explicit per-row-group selections and
/// optional per-entry filter bypass.
///
/// Each [`row_group`](Self::row_group) or
/// [`row_group_unfiltered`](Self::row_group_unfiltered) call appends one plan
/// entry in order; the same physical row group may appear multiple times with
/// independent selections. Any out-of-bounds row-group index fails
/// [`ParquetFile::scan`](super::ParquetFile::scan) with
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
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
    /// this row group — including [`Filter::Dynamic`], virtual-column filters
    /// (`row_number`, `row_group_index`, or registered [`VirtualColumn`]
    /// predicates), and physical column/batch filters. Use only when external
    /// pruning guarantees every selected row in this entry passes all
    /// configured filters; global `OFFSET`
    /// ([`ScanOptions::with_offset`](super::ScanOptions::with_offset)) and
    /// `LIMIT` ([`ScanOptions::with_limit`](super::ScanOptions::with_limit))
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
    /// registered filters (including [`Filter::Dynamic`] and virtual-column
    /// filters) as in [`Self::row_group_unfiltered`].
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
/// [`IntoGroupRows`] (`..`, `10..20`, `[0..10, 20..30]`, or a
/// [`BooleanBuffer`]) to [`RowsBuilder::row_group`] or
/// [`RowsBuilder::row_group_unfiltered`].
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
    /// index `>= rg_rows` fails
    /// [`ParquetFile::scan`](super::ParquetFile::scan) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn indices(indices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            repr: GroupRowsRepr::Indices(indices.into_iter().collect()),
        }
    }

    /// Row-group-local selection bitmap sharing its underlying Arrow buffer
    /// without copying (including sliced views with non-zero bit offsets). Its
    /// length must match `rg_rows`; otherwise
    /// [`ParquetFile::scan`](super::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    #[inline]
    pub fn mask(mask: BooleanBuffer) -> Self {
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
    /// [`SkipReason::Empty`](super::SkipReason::Empty).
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
    /// Excluded ranges are clamped to `0..rg_rows`, sorted, and merged on
    /// bind; empty or inverted ranges are ignored. An explicit entry whose
    /// rows are all excluded reports
    /// [`SkipReason::Empty`](super::SkipReason::Empty).
    pub fn exclude_ranges(ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeRanges(ranges.into_iter().collect()),
        }
    }

    /// All rows in the row group except the 0-based row-group-local `indices`.
    ///
    /// Indices are sorted, deduplicated, and complemented into surviving runs
    /// on bind. Any index `>= rg_rows` fails
    /// [`ParquetFile::scan`](super::ParquetFile::scan) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    /// An explicit entry whose rows are all excluded reports
    /// [`SkipReason::Empty`](super::SkipReason::Empty).
    pub fn exclude_indices(indices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            repr: GroupRowsRepr::ExcludeIndices(indices.into_iter().collect()),
        }
    }

    /// All rows in the row group whose bit in `mask` is `false` (bit
    /// `i == true` excludes row-group-local row `i`), sharing its underlying
    /// Arrow buffer without copying (including sliced views with non-zero bit
    /// offsets).
    ///
    /// Its length must match `rg_rows`; otherwise
    /// [`ParquetFile::scan`](super::ParquetFile::scan) returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    /// An explicit entry whose rows are all excluded reports
    /// [`SkipReason::Empty`](super::SkipReason::Empty).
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
