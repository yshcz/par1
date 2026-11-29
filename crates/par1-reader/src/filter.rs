//! Row filters, in three tiers the reader can do increasingly little with:
//! a closed set of single-column predicates ([`ColumnPredicate`]), opaque
//! single-column predicates ([`ArrayEvaluator`]), and opaque multi-column
//! predicates ([`BatchEvaluator`]); plus single-column predicates that
//! change during the read ([`DynamicColumnFilter`]).
//!
//! There is no expression language: an engine translates its own
//! expressions into these. Every evaluator takes `&self` and is
//! `Send + Sync`, so that one instance serves decode tasks on many threads.

use std::fmt;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, RecordBatch};
use bytes::Bytes;
use par1_format::errors::Result;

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

/// A single-column predicate that may tighten during the read (a top-N
/// bound, the keys of a hash join's build side).
///
/// The reader checks it at row group and window boundaries, and reads
/// [`Self::current`] again only when [`Self::generation`] has changed.
/// Dyn-compatible.
pub trait DynamicColumnFilter: Send + Sync {
    /// A version that grows whenever the predicate changes.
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

/// The order a read evaluates its filters in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilterOrder {
    /// The reader orders them by their measured cost per row dropped.
    #[default]
    Adaptive,
    /// The order they were given in.
    Fixed,
}
