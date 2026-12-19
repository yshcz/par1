//! Arrow-specific read options and callback types.

use std::{fmt, ops::Range, sync::Arc};

use crate::convert::{bitmap_to_boolean_buffer, boolean_buffer_to_bitmap};
use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field, FieldRef};
use par1_ir::schema::{IrField, IrType};

use super::{
    ColumnCondition, ColumnSelector, DynamicFilter, Predicate, Projection, Result, RowSelector,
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
/// agree with [`Self::passes_null`] on NULL entries.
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
/// [`RecordBatch`] whose columns are ordered according to the read schema.
///
/// Any closure `Fn(&RecordBatch) -> Result<BooleanArray> + Send + Sync`
/// implements `BatchFilter` via the blanket implementation below.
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
/// pruning (statistics, Bloom filters, and page indexes) and page-level
/// evaluation; [`Filter::Column`] and [`Filter::Batch`] run opaque Arrow hooks
/// during row-window evaluation.
///
/// ```
/// use par1_arrow::reader::{ScanOptions, col};
///
/// let _options = ScanOptions::new().with_filter(col("id").eq(42i64));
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
    /// An opaque filter hook over a projection.
    Batch {
        /// The columns supplied to the hook.
        projection: Projection,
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
    // Keep native hooks private: their input must come from the scan.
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
            Filter::Batch { projection, filter } => Native::Batch {
                projection,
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
            Self::Batch { projection, .. } => f
                .debug_struct("Batch")
                .field("projection", projection)
                .finish_non_exhaustive(),
        }
    }
}

/// A column supplied by the reader rather than read from the file.
///
/// Not implemented yet: configuring virtual columns on
/// [`ScanOptions::with_virtual_columns`](super::ScanOptions::with_virtual_columns)
/// currently returns
/// [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VirtualColumn {
    /// The 0-based row number in the file, a non-null `Int64` column.
    RowNumber(FieldRef),
    /// The 0-based row group index, a non-null `Int32` column.
    RowGroupIndex(FieldRef),
}

impl VirtualColumn {
    /// Names a virtual row-number column.
    pub fn row_number(name: impl Into<String>) -> Self {
        Self::RowNumber(Arc::new(Field::new(name, DataType::Int64, false)))
    }

    /// Names a virtual row-group index column.
    pub fn row_group_index(name: impl Into<String>) -> Self {
        Self::RowGroupIndex(Arc::new(Field::new(name, DataType::Int32, false)))
    }
}

impl From<VirtualColumn> for par1_reader::settings::VirtualColumn {
    fn from(value: VirtualColumn) -> Self {
        // The two virtual columns have fixed physical types; retain the
        // caller's name, nullability and extension metadata.
        let field = |field: &Field, ty| {
            IrField::new(field.name(), ty, field.is_nullable())
                .with_metadata(field.metadata().clone())
        };
        match value {
            VirtualColumn::RowNumber(arrow) => Self::RowNumber(field(&arrow, IrType::Int64)),
            VirtualColumn::RowGroupIndex(arrow) => {
                Self::RowGroupIndex(field(&arrow, IrType::Int32))
            }
        }
    }
}

/// Run-length encoded row selection with Arrow [`BooleanBuffer`] conversions.
///
/// Stores an ordered sequence of alternating select and skip [`RowSelector`]
/// runs covering [`Self::total_rows`] rows, normalized so empty runs are
/// dropped and adjacent runs of the same kind are merged. Supports set
/// algebra ([`Self::intersect`], [`Self::union`], [`Self::and_then`],
/// [`Self::slice`]) and bitmap interop via [`Self::from_mask`] and
/// [`Self::to_mask`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RowSelection(pub(super) par1_reader::RowSelection);

impl RowSelection {
    /// All of `num_rows` rows.
    pub fn all(num_rows: usize) -> Self {
        Self(par1_reader::RowSelection::all(num_rows))
    }

    /// None of `num_rows` rows.
    pub fn none(num_rows: usize) -> Self {
        Self(par1_reader::RowSelection::none(num_rows))
    }

    /// The selection of these runs, in order. Empty runs are dropped and
    /// neighbouring runs of the same kind are merged.
    pub fn from_selectors(selectors: Vec<RowSelector>) -> Self {
        Self(par1_reader::RowSelection::from_selectors(selectors))
    }

    /// The rows of `ranges` out of `total_rows`. The ranges may come in any
    /// order and overlap; the parts past `total_rows` are dropped.
    pub fn from_ranges(total_rows: usize, ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        Self(par1_reader::RowSelection::from_ranges(total_rows, ranges))
    }

    /// The rows selected by both, over the longer of the two.
    pub fn intersect(&self, other: &Self) -> Self {
        Self(self.0.intersect(&other.0))
    }

    /// The rows selected by either, over the longer of the two.
    pub fn union(&self, other: &Self) -> Self {
        Self(self.0.union(&other.0))
    }

    /// The rows of `self` that `relative` selects, where `relative` counts
    /// only the rows `self` selects (its row `i` is the `i`-th selected row
    /// of `self`). The result covers the rows of `self`. Rows of `relative`
    /// past [`self.selected_rows()`](Self::selected_rows) are ignored, and
    /// selected rows of `self` past the end of `relative` are not selected.
    pub fn and_then(&self, relative: &Self) -> Self {
        Self(self.0.and_then(&relative.0))
    }

    /// Rows `offset..offset + len` of the selection, as a selection that
    /// starts at row 0; cut short at the end of the selection.
    pub fn slice(&self, offset: usize, len: usize) -> Self {
        Self(self.0.slice(offset, len))
    }

    /// The number of rows selected.
    pub fn selected_rows(&self) -> usize {
        self.0.selected_rows()
    }

    /// The number of rows covered, selected or not.
    pub fn total_rows(&self) -> usize {
        self.0.total_rows()
    }

    /// Whether every row covered is selected (true of a zero-row selection).
    pub fn selects_all(&self) -> bool {
        self.0.selects_all()
    }

    /// Whether no row is selected (true of a zero-row selection).
    pub fn selects_none(&self) -> bool {
        self.0.selects_none()
    }

    /// The runs of the selection, in row order: none is empty, and
    /// neighbouring runs differ.
    pub fn selectors(&self) -> impl ExactSizeIterator<Item = RowSelector> + '_ {
        self.0.selectors()
    }

    /// Selects the rows set in `mask`, sharing its backing buffer and bit offset
    /// without copying.
    pub fn from_mask(mask: BooleanBuffer) -> Self {
        let bits = boolean_buffer_to_bitmap(&mask).expect("Arrow bitmap bounds");
        Self(par1_reader::RowSelection::from_bit_buf(bits))
    }

    /// One bit per row, set where selected.
    pub fn to_mask(&self) -> BooleanBuffer {
        bitmap_to_boolean_buffer(self.0.to_mask())
    }
}

impl From<RowGroupSpec> for par1_reader::RowGroupSpec {
    fn from(spec: RowGroupSpec) -> Self {
        let mut native = Self::all(spec.row_group).with_apply_filters(spec.apply_filters);
        native.selection = spec.selection.map(|s| s.0);
        native
    }
}

/// One row group of a read's plan. The order of the specs is the order the
/// row groups are read in.
///
/// ```
/// # use par1_arrow::reader::{RowGroupSpec, RowSelection};
/// let spec = RowGroupSpec::all(2)
///     .with_selection(RowSelection::from_ranges(1000, [0..10]))
///     .with_apply_filters(false);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RowGroupSpec {
    /// The row group.
    pub row_group: usize,
    /// The rows to read, in row-group-local coordinates; `None` reads all.
    /// Its [`total_rows`](RowSelection::total_rows) must be the row group's.
    pub selection: Option<RowSelection>,
    /// Whether the read's row filters apply. A caller whose own pruning
    /// proved that every row passes sets `false`.
    pub apply_filters: bool,
}

impl RowGroupSpec {
    /// Every row of `row_group`, with the filters applied.
    pub fn all(row_group: usize) -> Self {
        Self {
            row_group,
            selection: None,
            apply_filters: true,
        }
    }

    /// The same spec, reading the rows of `selection` only.
    pub fn with_selection(mut self, selection: RowSelection) -> Self {
        self.selection = Some(selection);
        self
    }

    /// The same spec, with the read's row filters applied or not.
    pub fn with_apply_filters(mut self, apply_filters: bool) -> Self {
        self.apply_filters = apply_filters;
        self
    }
}
