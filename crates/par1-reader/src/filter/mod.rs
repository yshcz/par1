//! Pushdown row filters organized into three execution tiers:
//!
//! 1. **Structured single-column predicates** ([`ColumnPred`]) — inspected for
//!    statistics, page-index, and bloom-filter pruning, cached per dictionary
//!    page, and offloaded directly onto `PLAIN` and dictionary page buffers.
//! 2. **Opaque single-column filters** ([`ColumnFilter`]) — run per column
//!    (and cached over dictionary pages when the column is dictionary-encoded).
//! 3. **Multi-column batch filters** ([`BatchFilter`]) — run over assembled
//!    projected batches.
//!
//! [`DynamicFilter`] adds structured single-column predicates that tighten
//! during a read (for example top-K bounds or hash-join semi-join keys). All
//! filter types are `Send + Sync` so one filter set can be shared across
//! [`RowGroupDecoder`](crate::RowGroupDecoder)s.

pub(crate) mod compile;
pub(crate) mod pattern;
pub(crate) mod run;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::Result;
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrBatch, IrColumn};

use crate::settings::Projection;

/// Identifies the leaf column targeted by a single-column filter.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColumnTarget {
    /// A Parquet leaf column by index.
    Leaf(usize),
    /// A flat top-level column by its name in the output schema of the read
    /// (the Parquet name, unless a requested schema renamed it), as
    /// [`LeafMapping::leaf_for_name`](crate::LeafMapping::leaf_for_name)
    /// finds it.
    Name(String),
    /// A leaf column by Parquet path, one Parquet name per level.
    Path(Vec<String>),
    /// A leaf column by Parquet `field_id`.
    FieldId(i32),
}

/// A typed literal in the domain of a column.
///
/// Floats compare with SQL semantics: `-0.0 == +0.0`, and `NaN` satisfies
/// neither [`ColumnPred::Eq`] nor [`ColumnPred::Range`]. Decimals carry their
/// unscaled integer value (`Int32`, `Int64`, or `Int128`) or big-endian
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

/// A structured single-column predicate understood by the reader across every
/// tier: metadata pruning (statistics, page index, bloom filters), dictionary
/// mask caching, and raw-buffer page offload.
///
/// A NULL value satisfies only [`Self::IsNull`] unless `null_allowed` is set
/// on [`Filter::Pred`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ColumnPred {
    /// The value is NULL.
    IsNull,
    /// The value is not NULL.
    IsNotNull,
    /// The value equals this literal.
    Eq(ScalarValue),
    /// The value differs from this literal.
    NotEq(ScalarValue),
    /// The value lies between optional bounds; `true` makes a bound inclusive.
    Range {
        /// Optional lower bound and inclusivity flag.
        lower: Option<(ScalarValue, bool)>,
        /// Optional upper bound and inclusivity flag.
        upper: Option<(ScalarValue, bool)>,
    },
    /// The value belongs to this set.
    In(Arc<[ScalarValue]>),
    /// The value does not belong to this set.
    NotIn(Arc<[ScalarValue]>),
    /// The byte representation starts with this prefix.
    StartsWith(Bytes),
    /// The byte representation ends with this suffix.
    EndsWith(Bytes),
    /// The byte representation contains this substring.
    Contains(Bytes),
    /// The byte representation does not contain this substring.
    NotContains(Bytes),
    /// Matches (or, when `negated`, rejects) a SQL `LIKE` pattern where `%`
    /// matches zero or more elements, `_` matches one Unicode scalar value on
    /// UTF-8 columns or one byte on binary columns, and an optional `escape`
    /// byte quotes the following element.
    ///
    /// UTF-8 columns require an ASCII `escape` byte (`< 0x80`); binary columns
    /// accept any byte. A trailing `escape` byte matches itself literally.
    Like {
        /// Raw pattern bytes.
        pattern: Bytes,
        /// Optional escape byte (for example, `Some(b'\\')`).
        escape: Option<u8>,
        /// Whether the match result is inverted (`NOT LIKE`).
        negated: bool,
    },
}

/// Opaque single-column filter hook over a native [`IrColumn`].
///
/// `data_type` supplies the resolved logical type not carried by raw buffers.
pub trait ColumnFilter: Send + Sync {
    /// Runs the filter and returns one pass bit per input row.
    fn filter(&self, values: &IrColumn, data_type: &DataType) -> Result<Bitmap>;

    /// Whether a logically NULL input row passes. Defaults to `false`.
    fn passes_null(&self) -> bool {
        false
    }
}

impl<F> ColumnFilter for F
where
    F: Fn(&IrColumn, &DataType) -> Result<Bitmap> + Send + Sync,
{
    fn filter(&self, values: &IrColumn, data_type: &DataType) -> Result<Bitmap> {
        self(values, data_type)
    }
}

/// Opaque multi-column filter hook over a projected native [`IrBatch`].
pub trait BatchFilter: Send + Sync {
    /// Runs the filter and returns one pass bit per input row.
    fn filter(&self, batch: &IrBatch) -> Result<Bitmap>;
}

impl<F> BatchFilter for F
where
    F: Fn(&IrBatch) -> Result<Bitmap> + Send + Sync,
{
    fn filter(&self, batch: &IrBatch) -> Result<Bitmap> {
        self(batch)
    }
}

/// Single-column predicate source that may tighten monotonically during a read
/// (for example top-N bounds or hash-join build keys).
///
/// For metadata pruning to remain sound, each snapshot returned by
/// [`Self::current`] must accept the same rows as, or a subset of, every
/// earlier snapshot, including NULL rows. `None` accepts all rows.
///
/// Row-window execution may sample a fresh [`Self::current`] snapshot at each
/// window boundary. Dyn-compatible.
pub trait DynamicFilter: Send + Sync {
    /// Monotonically increasing version bumped whenever the predicate tightens.
    ///
    /// A generation change invalidates adaptive ordering feedback. Calls to
    /// [`Self::generation`] and [`Self::current`] need not be atomic together.
    fn generation(&self) -> u64;

    /// Current predicate snapshot, or `None` when every row passes.
    fn current(&self) -> Option<ColumnPred>;
}

/// One conjunctive filter registered on a read; a row must pass all filters.
#[derive(Clone)]
#[non_exhaustive]
pub enum Filter {
    /// Structured single-column predicate eligible for pruning and page offload.
    Pred {
        /// Target leaf column.
        target: ColumnTarget,
        /// Structured predicate.
        pred: ColumnPred,
        /// Whether logically NULL rows also pass.
        null_allowed: bool,
    },
    /// Dynamically tightening single-column predicate.
    Dynamic {
        /// Target leaf column.
        target: ColumnTarget,
        /// Dynamic predicate source.
        source: Arc<dyn DynamicFilter>,
    },
    /// Opaque single-column filter hook.
    Column {
        /// Target leaf column.
        target: ColumnTarget,
        /// Filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// Opaque multi-column filter hook over a projection.
    Batch {
        /// Columns supplied to the hook.
        projection: Projection,
        /// Filter hook.
        filter: Arc<dyn BatchFilter>,
    },
}

impl fmt::Debug for Filter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pred {
                target,
                pred,
                null_allowed,
            } => f
                .debug_struct("Pred")
                .field("target", target)
                .field("pred", pred)
                .field("null_allowed", null_allowed)
                .finish(),
            Self::Dynamic { target, source } => f
                .debug_struct("Dynamic")
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::Column { target, .. } => f
                .debug_struct("Column")
                .field("target", target)
                .finish_non_exhaustive(),
            Self::Batch { projection, .. } => f
                .debug_struct("Batch")
                .field("projection", projection)
                .finish_non_exhaustive(),
        }
    }
}

/// Order in which a read runs its registered filter chain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilterOrder {
    /// Starts from a static cost tier (nullability predicates, dictionary
    /// columns, fixed-width columns, variable-width columns, column hooks, then
    /// batch hooks, breaking ties by compressed chunk size and registration
    /// order) and dynamically reorders by measured runtime cost per dropped row
    /// within and across row groups.
    #[default]
    Adaptive,
    /// Strict caller registration order, never reordered.
    Fixed,
}
