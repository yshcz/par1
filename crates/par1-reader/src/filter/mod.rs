//! Pushdown row filter primitives, organized in three tiers by how early the
//! reader can evaluate them.
//!
//! 1. **Structured single-column predicates** ([`ColumnPredicate`]) —
//!    inspected for statistics, page-index, bloom-filter, and dictionary
//!    pruning as well as decode-time filtering.
//! 2. **Opaque single-column evaluators** ([`ArrayEvaluator`]) — evaluated per
//!    decoded column array.
//! 3. **Multi-column evaluators** ([`BatchEvaluator`]) — evaluated over
//!    assembled record batches.
//!
//! [`DynamicColumnFilter`] adds single-column predicates that tighten during a
//! read (for example, top-K or hash-join pushdown). Query engines translate
//! their own expressions into these `Send + Sync` evaluators so one filter
//! instance can be shared across [`RowGroupDecoder`](crate::RowGroupDecoder)s.

mod arrow_eval;
pub(crate) mod compile;
#[cfg(test)]
mod eval;
pub(crate) mod native_eval;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, RecordBatch};
use bytes::Bytes;
use par1_format::errors::Result;
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrBatch, IrColumn};

use crate::settings::Projection;

/// The leaf column a single-column filter applies to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColumnTarget {
    /// A Parquet leaf column by index.
    Leaf(usize),
    /// A flat top-level column by its name in the Arrow schema of the read
    /// (the Parquet name, unless a requested schema renamed it), as
    /// [`LeafMapping::leaf_for_name`](crate::LeafMapping::leaf_for_name)
    /// finds it.
    Name(String),
    /// A leaf column by Parquet path, one Parquet name per level.
    Path(Vec<String>),
    /// A leaf column by Parquet `field_id`.
    FieldId(i32),
}

/// A literal in the domain of a column.
///
/// Floats compare as SQL does: `-0.0 == +0.0`, and NaN satisfies neither
/// [`ColumnPredicate::Eq`] nor [`ColumnPredicate::Range`]. Decimals are
/// their unscaled value: `Int32`, `Int64` or `Int128`, or big-endian
/// `Bytes`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ScalarValue {
    /// A `BOOLEAN`.
    Bool(bool),
    /// An `INT32`, or a logical type stored as one.
    Int32(i32),
    /// An `INT64`, or a logical type stored as one.
    Int64(i64),
    /// A `FLOAT`.
    Float32(f32),
    /// A `DOUBLE`.
    Float64(f64),
    /// A decimal's unscaled value.
    Int128(i128),
    /// A `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`.
    Bytes(Bytes),
}

/// A single-column predicate the reader understands, so that it can prune
/// by statistics, page index and bloom filters, evaluate once per
/// dictionary entry, and evaluate during the decode.
///
/// A NULL value satisfies only [`Self::IsNull`] (see
/// [`Filter::Column::null_allowed`](Filter::Column)).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ColumnPredicate {
    /// The value is NULL.
    IsNull,
    /// The value is not NULL.
    IsNotNull,
    /// The value equals this.
    Eq(ScalarValue),
    /// The value differs from this.
    NotEq(ScalarValue),
    /// The value lies between the bounds; `true` makes a bound inclusive.
    Range {
        /// The lower bound, if any.
        lower: Option<(ScalarValue, bool)>,
        /// The upper bound, if any.
        upper: Option<(ScalarValue, bool)>,
    },
    /// The value is one of these.
    In(Arc<[ScalarValue]>),
    /// The value is none of these.
    NotIn(Arc<[ScalarValue]>),
    /// The bytes of the value start with these.
    StartsWith(Bytes),
    /// The bytes of the value end with these.
    EndsWith(Bytes),
}

/// An opaque predicate on one column (a regular expression, a UDF).
///
/// On a dictionary-encoded column chunk the reader evaluates it once on the
/// dictionary and maps the keys through the result, and skips pages none of
/// whose keys pass. Dyn-compatible.
pub trait ArrayEvaluator: Send + Sync {
    /// Evaluates the predicate on `values`; the mask has `values.len()`
    /// entries, and a NULL entry counts as `false`.
    fn evaluate(&self, values: &dyn Array) -> Result<BooleanArray>;

    /// Whether a NULL value passes; the default is `false`, as in SQL.
    fn null_matches(&self) -> bool {
        false
    }
}

/// An opaque predicate on several columns, evaluated on each decoded window
/// of rows before the other columns are decoded. Dyn-compatible.
///
/// Implemented for closures of the same signature.
pub trait BatchEvaluator: Send + Sync {
    /// Evaluates the predicate on `batch`, which holds the columns of the
    /// filter's projection in schema order; the mask has
    /// `batch.num_rows()` entries, and a NULL entry counts as `false`.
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

/// An opaque predicate on a native column. The type is the resolved field
/// type, including logical metadata not carried by the buffers themselves.
pub trait IrColumnEvaluator: Send + Sync {
    /// Evaluates the predicate; the result has one pass bit per input row.
    fn evaluate(&self, values: &IrColumn, data_type: &DataType) -> Result<Bitmap>;

    /// Whether a logically null input row passes. Defaults to false.
    fn null_matches(&self) -> bool {
        false
    }
}

impl<F> IrColumnEvaluator for F
where
    F: Fn(&IrColumn, &DataType) -> Result<Bitmap> + Send + Sync,
{
    fn evaluate(&self, values: &IrColumn, data_type: &DataType) -> Result<Bitmap> {
        self(values, data_type)
    }
}

/// An opaque predicate on a native batch of a filter's projected columns.
pub trait IrBatchEvaluator: Send + Sync {
    /// Evaluates the predicate; the result has one pass bit per input row.
    fn evaluate(&self, batch: &IrBatch) -> Result<Bitmap>;
}

impl<F> IrBatchEvaluator for F
where
    F: Fn(&IrBatch) -> Result<Bitmap> + Send + Sync,
{
    fn evaluate(&self, batch: &IrBatch) -> Result<Bitmap> {
        self(batch)
    }
}

/// A single-column predicate that may tighten during the read (a top-N
/// bound, the keys of a hash join's build side).
///
/// For metadata pruning to be sound, each snapshot from [`Self::current`]
/// during a read must accept the same rows as, or a subset of, every earlier
/// snapshot, including rows with null values. `None` accepts all rows.
///
/// Residual evaluation may sample a fresh [`Self::current`] snapshot for each
/// row window. Dyn-compatible.
pub trait DynamicColumnFilter: Send + Sync {
    /// A version that grows whenever the predicate changes.
    ///
    /// Changes invalidate adaptive filter-ordering feedback. Separate calls to
    /// [`Self::generation`] and [`Self::current`] are not an atomic snapshot.
    fn generation(&self) -> u64;

    /// The predicate as it is now; `None` lets every row pass.
    fn current(&self) -> Option<ColumnPredicate>;
}

/// One filter of a read; a row is returned if it passes every filter.
#[derive(Clone)]
#[non_exhaustive]
pub enum Filter {
    /// A predicate the reader understands on one column.
    Column {
        /// The column.
        target: ColumnTarget,
        /// The predicate.
        predicate: ColumnPredicate,
        /// Whether a NULL value passes too (`x IS NULL OR ...`).
        null_allowed: bool,
    },
    /// An opaque predicate on one column.
    ColumnEval {
        /// The column.
        target: ColumnTarget,
        /// The predicate.
        evaluator: Arc<dyn ArrayEvaluator>,
    },
    /// A predicate on one column that changes during the read.
    DynamicColumn {
        /// The column.
        target: ColumnTarget,
        /// The predicate's source.
        source: Arc<dyn DynamicColumnFilter>,
    },
    /// An opaque predicate on several columns.
    Batch {
        /// The columns the evaluator sees.
        projection: Projection,
        /// The predicate.
        evaluator: Arc<dyn BatchEvaluator>,
    },
    #[doc(hidden)]
    IrColumnEval {
        target: ColumnTarget,
        evaluator: Arc<dyn IrColumnEvaluator>,
    },
    #[doc(hidden)]
    IrBatch {
        projection: Projection,
        evaluator: Arc<dyn IrBatchEvaluator>,
    },
}

/// One filter producing native bitmap results. All registered filters are
/// combined, regardless of whether they were registered through Arrow or IR.
#[derive(Clone)]
#[non_exhaustive]
pub enum IrFilter {
    /// A structured predicate eligible for reader pushdown.
    Column {
        /// The column.
        target: ColumnTarget,
        /// The predicate.
        predicate: ColumnPredicate,
        /// Whether nulls also pass.
        null_allowed: bool,
    },
    /// An opaque native predicate on one column.
    ColumnEval {
        /// The column.
        target: ColumnTarget,
        /// The predicate.
        evaluator: Arc<dyn IrColumnEvaluator>,
    },
    /// A structured predicate that can tighten while reading.
    DynamicColumn {
        /// The column.
        target: ColumnTarget,
        /// The current predicate source.
        source: Arc<dyn DynamicColumnFilter>,
    },
    /// An opaque native predicate over a projection.
    Batch {
        /// The columns the evaluator sees.
        projection: Projection,
        /// The predicate.
        evaluator: Arc<dyn IrBatchEvaluator>,
    },
}

impl From<IrFilter> for Filter {
    fn from(filter: IrFilter) -> Self {
        match filter {
            IrFilter::Column {
                target,
                predicate,
                null_allowed,
            } => Self::Column {
                target,
                predicate,
                null_allowed,
            },
            IrFilter::ColumnEval { target, evaluator } => Self::IrColumnEval { target, evaluator },
            IrFilter::DynamicColumn { target, source } => Self::DynamicColumn { target, source },
            IrFilter::Batch {
                projection,
                evaluator,
            } => Self::IrBatch {
                projection,
                evaluator,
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
            Self::ColumnEval { target, .. } | Self::IrColumnEval { target, .. } => f
                .debug_struct("ColumnEval")
                .field("target", target)
                .finish_non_exhaustive(),
            Self::DynamicColumn { target, source } => f
                .debug_struct("DynamicColumn")
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::Batch { projection, .. } | Self::IrBatch { projection, .. } => f
                .debug_struct("Batch")
                .field("projection", projection)
                .finish_non_exhaustive(),
        }
    }
}

/// The order a read evaluates its filters in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilterOrder {
    /// Starts from a static cost heuristic (nullability predicates,
    /// dictionary-encoded columns, fixed-width columns, variable-width columns,
    /// single-column evaluators, then batch evaluators, breaking ties by
    /// compressed chunk size and registration order) and reorders filters by
    /// measured evaluation cost per row dropped within and across row groups.
    #[default]
    Adaptive,
    /// Strict caller registration order, never reordered.
    Fixed,
}
