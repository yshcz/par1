//! Filters rows before the reader assembles output batches.
//!
//! Start with a predicate such as `col("age").ge(18i32)`. Add it to
//! [`ScanOptions`](crate::ScanOptions) with `with_filter`. Each additional
//! filter narrows the result.
//!
//! The reader can evaluate [`row_number`] and [`row_group_index`] predicates
//! from row counts alone. For file columns, it can check statistics, Bloom
//! filters, and page indexes before fetching values, and offload structured
//! predicates directly onto `PLAIN` and dictionary pages (caching dynamic
//! dictionary results per generation). A [`DynamicPredicateSource`] can tighten these
//! checks as new information arrives during a scan.
//!
//! Use [`FilterExpr`] (combining conditions with `.and()`, `.or()`, and `!`)
//! for compound boolean filters under SQL three-valued logic. Use a
//! [`ColumnFilter`] for a custom test on one column or a [`BatchFilter`] for a
//! custom test on several columns. The reader can evaluate a column filter
//! once per dictionary entry. A batch filter receives an [`IrBatch`] with
//! the requested columns, including any lists or maps. Use
//! [`CompiledCondition`] inside custom or batch filters to evaluate a
//! [`ValuePredicate`] directly against a materialized [`IrColumn`].

pub(crate) mod bind;
pub(crate) mod compile;
pub(crate) mod eval;
pub(crate) mod optimize;
pub(crate) mod pattern;
pub(crate) mod plan;
pub(crate) mod predicate;
pub(crate) mod truth;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use par1_format::errors::Result;
pub use par1_ir::pred::{
    Collation, ColumnPredicate, ColumnSelector, ColumnStep, FilterExpr, FloatComparison,
    PredicateSemantics, ScalarValue, ValuePredicate, col, row_group_index, row_number,
};
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, BitSlice, IrBatch, IrColumn};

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
/// Use [`ScanFilter::Batch`] for predicates spanning multiple columns or targeting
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

/// One consistent reading of a [`DynamicPredicateSource`]: a generation together
/// with the predicate it stands for.
///
/// A row passes when `predicate` is `None`, when its value satisfies `predicate`,
/// or when it is logically NULL and `null_allowed` is set. A top-K over
/// `x ASC NULLS FIRST` whose current K-th value is `t`, for example, is
/// `predicate = x < t` with `null_allowed = true`.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct PredicateSnapshot {
    /// Version of the predicate. Two snapshots of one source with the same
    /// generation must carry the same `predicate` and `null_allowed`.
    pub generation: u64,
    /// The predicate, or `None` when every row passes, NULL rows included.
    pub predicate: Option<ValuePredicate>,
    /// Whether logically NULL rows pass. Ignored when `predicate` is `None` or
    /// when targeting a non-null virtual column.
    pub null_allowed: bool,
}

impl PredicateSnapshot {
    /// A snapshot at `generation` that rows satisfying `predicate` pass, and
    /// every row passes when `predicate` is `None`. NULL rows fail a `Some`
    /// predicate.
    #[must_use]
    pub fn new(generation: u64, predicate: Option<ValuePredicate>) -> Self {
        Self {
            generation,
            predicate,
            null_allowed: false,
        }
    }

    /// Sets whether logically NULL rows pass the predicate.
    #[must_use]
    pub fn with_null_allowed(mut self, null_allowed: bool) -> Self {
        self.null_allowed = null_allowed;
        self
    }
}

/// Single-column predicate source that may tighten during a read (for example
/// top-K bounds or hash-join build keys).
///
/// The reader takes a [`PredicateSnapshot`] at each row-group and row-window
/// boundary and evaluates rows against that snapshot only.
///
/// # Contract
///
/// - **Monotonic**: each snapshot accepts the same rows as, or a subset of,
///   the rows every earlier snapshot of the same source accepted, NULL rows
///   included. A `None` predicate may become `Some`, a bound may tighten,
///   and `null_allowed` may go from `true` to `false`, but a later snapshot
///   never accepts a row (NULL or not) that an earlier one rejected. Row
///   groups and pages excluded under an earlier snapshot are not revisited.
/// - **Generation identifies content**: the generation changes whenever the
///   predicate or `null_allowed` changes, and it never returns to an earlier
///   value. The reader caches per-dictionary-page match masks keyed by
///   generation, and resets adaptive ordering feedback when it changes.
///
/// Breaking the contract can make a read return wrong rows; it cannot cause
/// undefined behavior. Dyn-compatible.
///
/// # Example
///
/// ```
/// use std::sync::{Arc, Mutex};
/// use std::sync::atomic::{AtomicU64, Ordering};
/// use par1_reader::ScanOptions;
/// use par1_reader::filter::{
///     DynamicPredicateSource, PredicateSnapshot, ScanFilter, ValuePredicate, ScalarValue, col,
/// };
///
/// struct MinBound {
///     state: Mutex<(u64, Option<i64>)>,
///     generation: AtomicU64,
/// }
///
/// impl MinBound {
///     fn tighten(&self, new_min: i64) {
///         let mut state = self.state.lock().unwrap();
///         if state.1.is_none_or(|cur| new_min > cur) {
///             state.0 += 1;
///             state.1 = Some(new_min);
///             self.generation.store(state.0, Ordering::Release);
///         }
///     }
/// }
///
/// impl DynamicPredicateSource for MinBound {
///     fn snapshot(&self) -> PredicateSnapshot {
///         let state = self.state.lock().unwrap();
///         let pred = state.1.map(|bound| ValuePredicate::Range {
///             lower: Some((ScalarValue::Int64(bound), false)),
///             upper: None,
///         });
///         PredicateSnapshot::new(state.0, pred)
///     }
///
///     fn generation(&self) -> u64 {
///         self.generation.load(Ordering::Acquire)
///     }
/// }
///
/// let bound = Arc::new(MinBound {
///     state: Mutex::new((0, None)),
///     generation: AtomicU64::new(0),
/// });
/// assert!(bound.snapshot().predicate.is_none());
/// bound.tighten(100);
/// assert_eq!(bound.generation(), 1);
/// assert!(bound.snapshot().predicate.is_some());
///
/// let _options = ScanOptions::new().with_filter(ScanFilter::dynamic(col("score"), bound));
/// ```
pub trait DynamicPredicateSource: Send + Sync {
    /// Returns the current generation and predicate, read together so that
    /// the predicate is the one the generation stands for.
    fn snapshot(&self) -> PredicateSnapshot;

    /// Returns the current generation alone.
    ///
    /// The reader uses it only to notice that the predicate changed (for
    /// adaptive ordering), never to pair with a predicate. Defaults to
    /// `self.snapshot().generation`; override it when cloning the predicate
    /// is costly, such as a large hash-join key set.
    fn generation(&self) -> u64 {
        self.snapshot().generation
    }
}

/// A dynamically tightening single-column condition. Comparison rules stay
/// fixed across snapshots so previously excluded rows never become eligible.
///
/// Converts directly into [`ScanFilter`] via `From` / `Into`.
#[derive(Clone)]
#[non_exhaustive]
pub struct DynamicPredicate {
    /// Target physical leaf or virtual column.
    pub column: ColumnSelector,
    /// Dynamic predicate source.
    pub source: Arc<dyn DynamicPredicateSource>,
    /// Comparison rules that override the scan defaults for every snapshot.
    pub semantics: PredicateSemantics,
}

impl DynamicPredicate {
    /// Creates a new dynamic condition targeting `column` using the scan's
    /// default comparison rules for every snapshot.
    #[must_use]
    pub fn new(column: impl Into<ColumnSelector>, source: Arc<dyn DynamicPredicateSource>) -> Self {
        Self {
            column: column.into(),
            source,
            semantics: PredicateSemantics::new(),
        }
    }

    /// Replaces the comparison overrides for every snapshot.
    #[must_use]
    pub const fn with_semantics(mut self, semantics: PredicateSemantics) -> Self {
        self.semantics = semantics;
        self
    }

    /// Overrides floating-point comparisons for every snapshot.
    #[must_use]
    pub const fn with_float_comparison(mut self, mode: FloatComparison) -> Self {
        self.semantics = self.semantics.with_float_comparison(mode);
        self
    }

    /// Overrides UTF-8 comparisons for every snapshot.
    #[must_use]
    pub const fn with_collation(mut self, mode: Collation) -> Self {
        self.semantics = self.semantics.with_collation(mode);
        self
    }

    /// Supplies comparison defaults for rules not already overridden on this
    /// dynamic condition.
    #[must_use]
    pub const fn with_default_semantics(mut self, defaults: PredicateSemantics) -> Self {
        self.semantics = self.semantics.with_defaults(defaults);
        self
    }

    /// Supplies a floating-point comparison mode default if not already
    /// overridden on this dynamic condition.
    #[must_use]
    pub const fn with_default_float_comparison(self, mode: FloatComparison) -> Self {
        self.with_default_semantics(PredicateSemantics::new().with_float_comparison(mode))
    }

    /// Supplies a UTF-8 comparison mode default if not already overridden on
    /// this dynamic condition.
    #[must_use]
    pub const fn with_default_collation(self, mode: Collation) -> Self {
        self.with_default_semantics(PredicateSemantics::new().with_collation(mode))
    }
}

impl fmt::Debug for DynamicPredicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicPredicate")
            .field("column", &self.column)
            .field("generation", &self.source.generation())
            .field("semantics", &self.semantics)
            .finish_non_exhaustive()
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
/// use par1_reader::filter::{ScanFilter, col};
/// use par1_reader::{ScanOptions, Result};
///
/// let age = col("age").ge(18i32);
/// let country = col("country").eq("US");
/// let even_ids = ScanFilter::column(
///     col("id"),
///     Arc::new(|values: &IrColumn, _ty: &IrType| -> Result<BitBuf> {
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
/// );
///
/// let _options = ScanOptions::new()
///     .with_filter(age)
///     .with_filter(country)
///     .with_filter(even_ids);
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub enum ScanFilter {
    /// A structured predicate or compound boolean expression combining
    /// [`ColumnPredicate`]s with `AND`, `OR`, and `NOT` under SQL three-valued
    /// logic.
    ///
    /// Top-level single-column predicates and conjunctive leaves lower directly
    /// to native pushdown (including zero-I/O footer pruning for virtual
    /// columns); compound `OR`/`NOT` branches and group (`Struct`, `List`,
    /// `Map`) null checks evaluate with three-valued truth masks.
    Expr(FilterExpr),
    /// A predicate that can tighten during a scan. The reader checks for
    /// updates between windows, even if a virtual predicate has already
    /// narrowed the selection for the whole group.
    Dynamic(DynamicPredicate),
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

/// A precompiled single-column [`ValuePredicate`] bound to a materialized [`IrType`].
///
/// Compile once per target column type and call [`Self::evaluate`] on each
/// decoded [`IrColumn`] without repeating scalar validation or pattern
/// compilation. Supports every column type accepted by [`ScanFilter::Expr`]
/// (including dictionary-encoded columns), plus [`ValuePredicate::IsNull`] and
/// [`ValuePredicate::IsNotNull`] on any column type (including structs, lists, and
/// maps).
///
/// # Example
///
/// ```
/// use par1_ir::buffer::IrBuf;
/// use par1_ir::schema::IrType;
/// use par1_ir::IrColumn;
/// use par1_reader::filter::{CompiledCondition, ValuePredicate, ScalarValue};
///
/// # fn main() -> par1_reader::Result<()> {
/// let cond = CompiledCondition::compile(
///     &IrType::Int64,
///     &ValuePredicate::Eq(ScalarValue::Int64(42)),
///     false,
/// )?;
/// let col = IrColumn::from_typed(
///     &IrType::Int64,
///     IrBuf::from_vec(vec![10i64, 42, 99]),
///     0,
///     3,
///     None,
/// )?;
/// let pass = cond.evaluate(&col, None)?;
/// assert!(!pass.mask().is_valid(0));
/// assert!(pass.mask().is_valid(1));
/// assert!(!pass.mask().is_valid(2));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct CompiledCondition {
    kind: predicate::PhysicalPredicateKind,
}

impl CompiledCondition {
    /// Compiles `pred` for columns with logical type `data_type`.
    ///
    /// When `null_allowed` is `true`, logically NULL rows match in addition to
    /// non-NULL rows satisfying `pred`.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// when `pred` or its scalar values are incompatible with `data_type`.
    pub fn compile(data_type: &IrType, pred: &ValuePredicate, null_allowed: bool) -> Result<Self> {
        Self::compile_with_semantics(data_type, pred, null_allowed, PredicateSemantics::new())
    }

    /// Compiles `pred` for columns with logical type `data_type` under
    /// explicit [`PredicateSemantics`].
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// when `pred` or its scalar values are incompatible with `data_type`.
    pub fn compile_with_semantics(
        data_type: &IrType,
        pred: &ValuePredicate,
        null_allowed: bool,
        semantics: PredicateSemantics,
    ) -> Result<Self> {
        let kind = predicate::PhysicalPredicateKind::compile_ir_with_semantics(
            data_type,
            pred,
            null_allowed,
            semantics,
        )?;
        Ok(Self { kind })
    }

    /// Whether logically NULL rows pass this compiled condition (for example,
    /// `true` for [`ValuePredicate::IsNull`] even when compiled with
    /// `null_allowed = false`, or when `null_allowed = true`).
    #[inline]
    #[must_use]
    pub const fn passes_null(&self) -> bool {
        self.kind.passes_null()
    }

    /// Evaluates this compiled condition against `column`, returning one pass
    /// bit per row.
    ///
    /// Pass `ancestor` when `column` is a leaf inside one or more nullable
    /// enclosing structs; cleared (`0`) bits mark rows made NULL by an ancestor
    /// struct, matching [`BitSlice`] validity semantics.
    ///
    /// The caller must supply a `column` whose logical type matches the
    /// [`IrType`] passed to [`Self::compile`]. Because [`IrColumn`] does not
    /// store its logical type at runtime, mismatched columns that share the
    /// same physical buffer layout (or constant-folded / nullability
    /// conditions) are not rejected.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `ancestor` has a different length than `column`, or an error if a
    /// value predicate encounters an incompatible physical column layout.
    pub fn evaluate(&self, column: &IrColumn, ancestor: Option<BitSlice<'_>>) -> Result<BitBuf> {
        self.kind.evaluate_ir(column, ancestor)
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
