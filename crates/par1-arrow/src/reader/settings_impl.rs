//! Arrow-specific read options and callback types.

use std::{fmt, ops::Range, sync::Arc};

use crate::convert::bitmap_to_boolean_buffer;
use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field, FieldRef};
use par1_ir::schema::{DataType as IrType, Field as IrField};

use super::{
    ColumnPredicate, ColumnTarget, DynamicColumnFilter, Projection, Result, RowSelector, eval,
};

/// An opaque predicate over an Arrow column or its dictionary values.
pub trait ArrayEvaluator: Send + Sync {
    /// Returns one bit per input row; a NULL mask entry does not pass.
    fn evaluate(&self, values: &dyn Array) -> Result<BooleanArray>;

    /// Whether a NULL input value passes. Defaults to false.
    fn null_matches(&self) -> bool {
        false
    }
}

/// An opaque predicate over projected Arrow columns in schema order.
pub trait BatchEvaluator: Send + Sync {
    /// Returns one bit per input row; a NULL mask entry does not pass.
    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray>;
}

impl<F> BatchEvaluator for F
where
    F: Fn(&RecordBatch) -> Result<BooleanArray> + Send + Sync,
{
    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray> {
        self(batch)
    }
}

/// An Arrow caller's filter. A row must pass all registered filters.
///
/// Register it with [`FileDecoderBuilder::with_filter`](super::FileDecoderBuilder::with_filter).
/// The callbacks are not available through a native filter:
///
/// ```compile_fail
/// fn convert(filter: par1_arrow::reader::Filter) -> par1_reader::Filter {
///     filter.into()
/// }
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub enum Filter {
    /// A structured predicate on one column.
    Column {
        /// The column.
        target: ColumnTarget,
        /// The predicate.
        predicate: ColumnPredicate,
        /// Whether NULL values also pass.
        null_allowed: bool,
    },
    /// An opaque predicate on one column.
    ColumnEval {
        /// The column.
        target: ColumnTarget,
        /// The predicate.
        evaluator: Arc<dyn ArrayEvaluator>,
    },
    /// A predicate on one column that can tighten during the read.
    DynamicColumn {
        /// The column.
        target: ColumnTarget,
        /// The predicate source.
        source: Arc<dyn DynamicColumnFilter>,
    },
    /// An opaque predicate over a projection.
    Batch {
        /// The columns supplied to the evaluator.
        projection: Projection,
        /// The predicate.
        evaluator: Arc<dyn BatchEvaluator>,
    },
}

impl Filter {
    // Keep native callbacks private: their input must come from the decoder.
    pub(super) fn into_native(self) -> par1_reader::filter::Filter {
        use par1_reader::filter::Filter as Native;
        match self {
            Filter::Column {
                target,
                predicate,
                null_allowed,
            } => Native::Column {
                target,
                predicate,
                null_allowed,
            },
            Filter::ColumnEval { target, evaluator } => Native::ColumnEval {
                target,
                evaluator: eval::column_evaluator(evaluator),
            },
            Filter::DynamicColumn { target, source } => Native::DynamicColumn { target, source },
            Filter::Batch {
                projection,
                evaluator,
            } => Native::Batch {
                projection,
                evaluator: eval::batch_evaluator(evaluator),
            },
        }
    }
}

impl fmt::Debug for Filter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Column {
                target,
                predicate,
                null_allowed,
            } => f
                .debug_struct("Column")
                .field("target", target)
                .field("predicate", predicate)
                .field("null_allowed", null_allowed)
                .finish(),
            Self::ColumnEval { target, .. } => f
                .debug_struct("ColumnEval")
                .field("target", target)
                .finish_non_exhaustive(),
            Self::DynamicColumn { target, source } => f
                .debug_struct("DynamicColumn")
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::Batch { projection, .. } => f
                .debug_struct("Batch")
                .field("projection", projection)
                .finish_non_exhaustive(),
        }
    }
}

/// A column supplied by the reader rather than read from the file.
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

/// A row selection with Arrow bitmap helpers.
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
    /// Selects the rows set in `mask`, including non-zero bit offsets.
    pub fn from_mask(mask: BooleanBuffer) -> Self {
        let mask = par1_ir::Mask::new(mask.values(), mask.offset(), mask.len())
            .expect("Arrow bitmap bounds");
        Self(par1_reader::RowSelection::from_mask(mask))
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
