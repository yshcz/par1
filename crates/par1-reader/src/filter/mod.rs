//! Filters rows before the reader assembles output batches.
//!
//! Start with a predicate such as `col("age").ge(18i32)`. Add it to
//! [`ScanOptions`](crate::ScanOptions) with `with_filter`. Each additional
//! filter narrows the result.
//!
//! The reader can evaluate [`row_number`] and [`row_group_index`] predicates
//! from row counts alone. For file columns, it can check statistics, Bloom
//! filters, and page indexes before fetching values. A [`DynamicFilter`]
//! can tighten these checks as new information arrives during a scan.
//!
//! Use a [`ColumnFilter`] for a custom test on one column or a [`BatchFilter`]
//! for a test on several columns. The reader can evaluate a column filter
//! once per dictionary entry. A batch filter receives an [`IrBatch`] with
//! the requested columns, including any lists or maps.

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

/// A condition on the rows returned by a scan. Each row must pass every
/// filter enabled for its row group.
///
/// - Use [`Self::Pred`] for a comparison such as `col("id").eq(42i64)`.
///   Use [`Self::Dynamic`] when the condition can tighten during a scan.
///   Both can rule out rows before the reader fetches column data.
/// - Use [`Self::Column`] for a custom test on one column.
/// - Use [`Self::Batch`] for lists, maps, or a test involving several
///   columns. Request virtual columns explicitly. `Columns::All` gives
///   the filter only the file columns.
///
/// Single-column filters accept a primitive column, a non-repeated leaf
/// inside a struct, or a virtual column. Use a path, leaf index, or field
/// ID to select a nested leaf.
///
/// [`row_number`] and [`row_group_index`] use zero-based file positions
/// even when the output omits them. To test a shifted row number, use
/// `col("line")` with a virtual column registered as `"line"`. If a file
/// column has the same name, that lookup fails with `InvalidInput`.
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
    /// A comparison on one column. For a virtual column, the reader can
    /// determine which rows match from the footer alone.
    Pred {
        /// Target physical leaf or virtual column.
        column: ColumnSelector,
        /// Structured predicate.
        pred: Predicate,
        /// Whether logically NULL rows also pass (no effect on non-null virtual columns).
        null_allowed: bool,
    },
    /// A predicate that can tighten during a scan. The reader checks for
    /// updates between windows, even if a virtual predicate has already
    /// narrowed the selection for the whole group.
    Dynamic {
        /// Target physical leaf or virtual column.
        column: ColumnSelector,
        /// Dynamic predicate source.
        source: Arc<dyn DynamicFilter>,
    },
    /// A custom test on one column. A virtual input supplies non-null
    /// `Int64` values computed from row positions.
    Column {
        /// Target physical leaf or virtual column.
        column: ColumnSelector,
        /// Filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// A custom test on a batch of selected columns.
    ///
    /// The batch contains file columns in schema order, then each virtual
    /// column once in the order first selected. Use [`Columns::Names`] or
    /// [`Columns::Selectors`] to include virtual columns.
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
