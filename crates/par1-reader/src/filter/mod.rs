//! Pushdown row filters evaluated conjunctively across metadata pruning, page
//! offload, and host-side decode.
//!
//! All [`Filter`]s registered on [`ScanOptions`](crate::ScanOptions) combine
//! with logical AND: a row survives only if it passes every filter. Execution
//! falls into three tiers:
//!
//! 1. Structured single-column predicates ([`Filter::Pred`] / [`Predicate`]
//!    and [`Filter::Dynamic`] / [`DynamicFilter`]): inspected for row-group
//!    statistics, bloom-filter, and page-index pruning, cached per dictionary
//!    page (for static predicates), and offloaded directly onto `PLAIN` and
//!    dictionary page buffers.
//! 2. Opaque single-column hooks ([`Filter::Column`] / [`ColumnFilter`]): run
//!    per column and cached over dictionary pages when dictionary-encoded.
//! 3. Opaque multi-column hooks ([`Filter::Batch`] / [`BatchFilter`]): run
//!    over assembled projected [`IrBatch`]es (and handle repeated `List`/`Map`
//!    columns).
//!
//! Single-column filters target flat primitive columns, non-repeated
//! (`max_rep_level == 0`) leaves inside structs (addressed by
//! [`ColumnSelector::Path`], [`ColumnSelector::Leaf`], or
//! [`ColumnSelector::FieldId`]), or virtual columns ([`row_number`],
//! [`row_group_index`], or a registered [`VirtualColumn`](crate::VirtualColumn)
//! name via [`col`]). [`DynamicFilter`] adds single-column predicates that
//! tighten monotonically during a read, such as top-K bounds or hash-join
//! semi-join keys. All filter types are `Send + Sync` so one filter set can be
//! shared across concurrent [`ParquetScan`](crate::ParquetScan)s.

pub(crate) mod compile;
pub(crate) mod pattern;
pub(crate) mod run;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use par1_format::errors::Result;
pub use par1_ir::pred::{
    ColumnCondition, ColumnSelector, ColumnStep, Predicate, ScalarValue, col, row_group_index,
    row_number,
};
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, IrBatch, IrColumn};

use crate::settings::Columns;

/// Opaque single-column filter hook over a borrowed validated [`IrColumn`].
///
/// Any `Fn(&IrColumn, &IrType) -> Result<BitBuf> + Send + Sync` closure
/// implements `ColumnFilter` with the default [`Self::passes_null`] (`false`).
/// Implement this trait on a named type when you need [`Self::passes_null`] to
/// return `true`.
///
/// Logically NULL rows (including rows made NULL by an enclosing struct's
/// validity) are resolved according to [`Self::passes_null`] regardless of the
/// bit written at those positions by [`Self::filter`].
pub trait ColumnFilter: Send + Sync {
    /// Runs the filter and returns one pass bit per input row.
    ///
    /// The returned [`BitBuf::len`] must equal `values.len()`; otherwise the
    /// read fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<BitBuf>;

    /// Whether a logically NULL input row passes. Defaults to `false`.
    ///
    /// Override to return `true` when NULL rows should pass (including when
    /// cached over dictionary pages).
    fn passes_null(&self) -> bool {
        false
    }
}

impl<F> ColumnFilter for F
where
    F: Fn(&IrColumn, &IrType) -> Result<BitBuf> + Send + Sync,
{
    fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<BitBuf> {
        self(values, data_type)
    }
}

/// Opaque multi-column filter hook over a projected native [`IrBatch`].
///
/// Use [`Filter::Batch`] for predicates spanning multiple columns or targeting
/// repeated (`List` / `Map`) columns. Any
/// `Fn(&IrBatch) -> Result<BitBuf> + Send + Sync` closure implements
/// `BatchFilter` directly.
pub trait BatchFilter: Send + Sync {
    /// Runs the filter and returns one pass bit per input row.
    ///
    /// The returned [`BitBuf::len`] must equal `batch.num_rows()`; otherwise
    /// the read fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    fn filter(&self, batch: &IrBatch) -> Result<BitBuf>;
}

impl<F> BatchFilter for F
where
    F: Fn(&IrBatch) -> Result<BitBuf> + Send + Sync,
{
    fn filter(&self, batch: &IrBatch) -> Result<BitBuf> {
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
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
/// use par1_reader::ScanOptions;
/// use par1_reader::filter::{DynamicFilter, Filter, Predicate, ScalarValue, col};
///
/// struct MinBound {
///     min_exclusive: AtomicI64,
///     generation: AtomicU64,
/// }
///
/// impl MinBound {
///     fn tighten(&self, new_min: i64) {
///         let prev = self.min_exclusive.fetch_max(new_min, Ordering::AcqRel);
///         if new_min > prev {
///             self.generation.fetch_add(1, Ordering::Release);
///         }
///     }
/// }
///
/// impl DynamicFilter for MinBound {
///     fn generation(&self) -> u64 {
///         self.generation.load(Ordering::Acquire)
///     }
///
///     fn current(&self) -> Option<Predicate> {
///         let bound = self.min_exclusive.load(Ordering::Acquire);
///         (bound > i64::MIN).then(|| Predicate::Range {
///             lower: Some((ScalarValue::Int64(bound), false)),
///             upper: None,
///         })
///     }
/// }
///
/// let bound = Arc::new(MinBound {
///     min_exclusive: AtomicI64::new(i64::MIN),
///     generation: AtomicU64::new(0),
/// });
/// assert!(bound.current().is_none());
/// bound.tighten(100);
/// assert_eq!(bound.generation(), 1);
/// assert!(bound.current().is_some());
///
/// let _options = ScanOptions::new().with_filter(Filter::Dynamic {
///     column: col("score"),
///     source: bound,
/// });
/// ```
pub trait DynamicFilter: Send + Sync {
    /// Monotonically increasing version bumped whenever the predicate tightens.
    ///
    /// A generation change invalidates adaptive ordering feedback. Calls to
    /// [`Self::generation`] and [`Self::current`] need not be atomic together.
    fn generation(&self) -> u64;

    /// Current predicate snapshot, or `None` when every row passes.
    fn current(&self) -> Option<Predicate>;
}

/// One conjunctive filter registered on a read; a row passes only if it
/// satisfies every registered filter.
///
/// Single-column variants ([`Self::Pred`], [`Self::Dynamic`], [`Self::Column`])
/// support flat primitive columns, non-repeated (`max_rep_level == 0`) struct
/// leaves (select struct leaves via [`ColumnSelector::Path`],
/// [`ColumnSelector::Leaf`], or [`ColumnSelector::FieldId`];
/// [`ColumnSelector::Name`] matches top-level flat fields only), and virtual
/// columns ([`row_number`], [`row_group_index`], or a virtual column registered
/// on [`ScanOptions::with_virtual_columns`](crate::ScanOptions::with_virtual_columns)
/// referenced by name via [`col`]).
///
/// # Virtual column coordinates
///
/// [`row_number`] ([`ColumnSelector::RowNumber`]) always evaluates against
/// 0-based file-global row positions, regardless of any
/// [`VirtualColumn::RowNumber`](crate::VirtualColumn::RowNumber) offset
/// configured on the scan. Referencing a registered
/// [`VirtualColumn::RowNumber`](crate::VirtualColumn::RowNumber) by name with
/// [`col`] applies that virtual column's signed `offset`
/// (`offset + file_row_index`). [`ColumnSelector::Name`] fails with
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if a physical column and a registered virtual column share the same name.
///
/// For `List` or `Map` columns, or predicates spanning multiple columns
/// (including mixtures of physical and virtual columns), use [`Self::Batch`].
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use par1_ir::{BitBuf, BitBuilder, IrColumn, IrType};
/// use par1_reader::filter::{Filter, col};
/// use par1_reader::{ScanOptions, Result};
///
/// let age = col("age").ge(18i32);
/// let country = col("country").eq("US");
/// let even_ids = Filter::Column {
///     column: col("id"),
///     filter: Arc::new(|values: &IrColumn, _ty: &IrType| -> Result<BitBuf> {
///         let mut bits = BitBuilder::new(values.len());
///         if let Some(vals) = values.data().as_scalar_slice::<i64>() {
///             for &v in vals {
///                 bits.append(v % 2 == 0);
///             }
///         } else {
///             bits.append_n(values.len(), false);
///         }
///         Ok(bits.finish_bit_buf())
///     }),
/// };
///
/// let _options = ScanOptions::new()
///     .with_filter(age)
///     .with_filter(country)
///     .with_filter(even_ids);
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub enum Filter {
    /// Structured single-column predicate eligible for pruning and page offload.
    ///
    /// Targets either a physical non-repeated leaf or a virtual column
    /// ([`row_number`], [`row_group_index`], or a registered virtual column
    /// name via [`col`]). Virtual columns are always non-null `Int64` (so
    /// `null_allowed` has no effect on virtual targets), and structured virtual
    /// predicates prune row groups and row selections with zero storage I/O.
    Pred {
        /// Target physical leaf or virtual column.
        column: ColumnSelector,
        /// Structured predicate.
        pred: Predicate,
        /// Whether logically NULL rows also pass (no effect on non-null virtual columns).
        null_allowed: bool,
    },
    /// Dynamically tightening single-column predicate.
    ///
    /// Targets either a physical non-repeated leaf or a virtual column
    /// ([`row_number`], [`row_group_index`], or a registered virtual column
    /// name via [`col`]). Virtual dynamic filters prune row groups and row
    /// selections with zero storage I/O and re-sample snapshots at each row
    /// window.
    Dynamic {
        /// Target physical leaf or virtual column.
        column: ColumnSelector,
        /// Dynamic predicate source.
        source: Arc<dyn DynamicFilter>,
    },
    /// Opaque single-column filter hook.
    ///
    /// Targets either a physical non-repeated leaf or a virtual column
    /// ([`row_number`], [`row_group_index`], or a registered virtual column
    /// name via [`col`], supplied as non-null `Int64` with zero storage I/O).
    Column {
        /// Target physical leaf or virtual column.
        column: ColumnSelector,
        /// Filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// Opaque multi-column filter hook over selected columns.
    ///
    /// [`Columns::All`] selects physical columns only. [`Columns::Names`] and
    /// [`Columns::Selectors`] may include virtual columns (registered names via
    /// [`col`], or explicit [`row_number`] / [`row_group_index`]) alongside
    /// physical columns or on their own; physical columns are delivered first
    /// in file/output schema order, followed by deduplicated virtual columns in
    /// selection order.
    Batch {
        /// Columns supplied to the hook.
        columns: Columns,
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
            Self::Pred { column, pred, .. } => Self::Pred {
                column,
                pred,
                null_allowed: true,
            },
            other => other,
        }
    }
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

/// Order in which a read runs its registered filter chain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilterOrder {
    /// Starts from a static cost tier (structured virtual predicates, opaque
    /// virtual callbacks, nullability predicates, dictionary columns,
    /// fixed-width columns, variable-width columns, column hooks, then batch
    /// hooks, breaking ties by compressed chunk size and registration order)
    /// and dynamically reorders by measured runtime cost per dropped row
    /// within and across row groups while keeping structured virtual predicates
    /// first.
    #[default]
    Adaptive,
    /// Strict caller registration order, never reordered.
    Fixed,
}
