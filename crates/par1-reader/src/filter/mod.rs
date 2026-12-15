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

use par1_format::errors::Result;
use par1_ir::schema::IrType;
use par1_ir::{Bitmap, IrBatch, IrColumn};
pub use par1_row::{ColFilter, ColumnPred, ColumnTarget, ScalarValue};

use crate::settings::Projection;

/// Opaque single-column filter hook over a native [`IrColumn`].
///
/// `data_type` supplies the resolved logical type not carried by raw buffers.
pub trait ColumnFilter: Send + Sync {
    /// Runs the filter and returns one pass bit per input row.
    fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<Bitmap>;

    /// Whether a logically NULL input row passes. Defaults to `false`.
    fn passes_null(&self) -> bool {
        false
    }
}

impl<F> ColumnFilter for F
where
    F: Fn(&IrColumn, &IrType) -> Result<Bitmap> + Send + Sync,
{
    fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<Bitmap> {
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

impl Filter {
    /// Allows logically NULL rows to pass a [`Filter::Pred`] predicate.
    ///
    /// Leaves non-predicate filter variants unchanged.
    #[must_use]
    pub fn or_null(self) -> Self {
        match self {
            Self::Pred { target, pred, .. } => Self::Pred {
                target,
                pred,
                null_allowed: true,
            },
            other => other,
        }
    }
}

impl From<ColFilter> for Filter {
    fn from(filter: ColFilter) -> Self {
        Self::Pred {
            target: filter.target,
            pred: filter.pred,
            null_allowed: filter.null_allowed,
        }
    }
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
