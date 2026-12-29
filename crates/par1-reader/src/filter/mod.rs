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
//! dictionary results per generation). A [`DynamicFilter`] can tighten these
//! checks as new information arrives during a scan.
//!
//! Use a [`ColumnFilter`] for a custom test on one column or a [`BatchFilter`]
//! for a test on several columns. The reader can evaluate a column filter
//! once per dictionary entry. A batch filter receives an [`IrBatch`] with
//! the requested columns, including any lists or maps. Use
//! [`CompiledCondition`] inside custom or batch filters to evaluate a
//! [`Predicate`] directly against a materialized [`IrColumn`].

pub(crate) mod compile;
pub(crate) mod pattern;
pub(crate) mod run;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
pub use par1_ir::pred::{
    ColumnCondition, ColumnSelector, ColumnStep, FloatCompareMode, Predicate, PredicateSemantics,
    ScalarValue, StringCompareMode, col, row_group_index, row_number,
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

/// One consistent reading of a [`DynamicFilter`]: a generation together with
/// the predicate it stands for.
///
/// A row passes when `pred` is `None`, when its value satisfies `pred`, or
/// when it is logically NULL and `null_allowed` is set. A top-K over
/// `x ASC NULLS FIRST` whose current K-th value is `t`, for example, is
/// `pred = x < t` with `null_allowed = true`.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct DynamicSnapshot {
    /// Version of the predicate. Two snapshots of one source with the same
    /// generation must carry the same `pred` and `null_allowed`.
    pub generation: u64,
    /// The predicate, or `None` when every row passes, NULL rows included.
    pub pred: Option<Predicate>,
    /// Whether logically NULL rows pass. Ignored when `pred` is `None` or when
    /// targeting a non-null virtual column.
    pub null_allowed: bool,
}

impl DynamicSnapshot {
    /// A snapshot at `generation` that rows satisfying `pred` pass, and every
    /// row passes when `pred` is `None`. NULL rows fail a `Some` predicate.
    #[must_use]
    pub fn new(generation: u64, pred: Option<Predicate>) -> Self {
        Self {
            generation,
            pred,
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
/// The reader takes a [`DynamicSnapshot`] at each row-group and row-window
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
///     DynamicFilter, DynamicSnapshot, Filter, Predicate, ScalarValue, col,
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
/// impl DynamicFilter for MinBound {
///     fn snapshot(&self) -> DynamicSnapshot {
///         let state = self.state.lock().unwrap();
///         let pred = state.1.map(|bound| Predicate::Range {
///             lower: Some((ScalarValue::Int64(bound), false)),
///             upper: None,
///         });
///         DynamicSnapshot::new(state.0, pred)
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
/// assert!(bound.snapshot().pred.is_none());
/// bound.tighten(100);
/// assert_eq!(bound.generation(), 1);
/// assert!(bound.snapshot().pred.is_some());
///
/// let _options = ScanOptions::new().with_filter(Filter::dynamic(col("score"), bound));
/// ```
pub trait DynamicFilter: Send + Sync {
    /// Returns the current generation and predicate, read together so that
    /// the predicate is the one the generation stands for.
    fn snapshot(&self) -> DynamicSnapshot;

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
/// Converts directly into [`Filter`] via `From` / `Into`.
#[derive(Clone)]
#[non_exhaustive]
pub struct DynamicCondition {
    /// Target physical leaf or virtual column.
    pub column: ColumnSelector,
    /// Dynamic predicate source.
    pub source: Arc<dyn DynamicFilter>,
    /// Comparison rules that override the scan defaults for every snapshot.
    pub semantics: PredicateSemantics,
}

impl DynamicCondition {
    /// Creates a new dynamic condition targeting `column` using the scan's
    /// default comparison rules for every snapshot.
    #[must_use]
    pub fn new(column: impl Into<ColumnSelector>, source: Arc<dyn DynamicFilter>) -> Self {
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
    pub const fn with_float_compare_mode(mut self, mode: FloatCompareMode) -> Self {
        self.semantics = self.semantics.with_float_compare_mode(mode);
        self
    }

    /// Overrides UTF-8 comparisons for every snapshot.
    #[must_use]
    pub const fn with_string_compare_mode(mut self, mode: StringCompareMode) -> Self {
        self.semantics = self.semantics.with_string_compare_mode(mode);
        self
    }
}

impl fmt::Debug for DynamicCondition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicCondition")
            .field("column", &self.column)
            .field("generation", &self.source.generation())
            .field("semantics", &self.semantics)
            .finish_non_exhaustive()
    }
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
    Pred(ColumnCondition),
    /// A predicate that can tighten during a scan. The reader checks for
    /// updates between windows, even if a virtual predicate has already
    /// narrowed the selection for the whole group.
    Dynamic(DynamicCondition),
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
    /// Builds a structured single-column predicate filter with
    /// `null_allowed = false`.
    #[must_use]
    pub fn pred(column: impl Into<ColumnSelector>, pred: Predicate) -> Self {
        Self::Pred(ColumnCondition::new(column.into(), pred))
    }

    /// Builds a dynamically tightening single-column predicate filter.
    #[must_use]
    pub fn dynamic(column: impl Into<ColumnSelector>, source: Arc<dyn DynamicFilter>) -> Self {
        Self::Dynamic(DynamicCondition::new(column, source))
    }

    /// Allows logically NULL rows to pass a [`Filter::Pred`] predicate.
    ///
    /// Leaves non-predicate filter variants unchanged.
    #[must_use]
    pub fn or_null(self) -> Self {
        self.with_null_allowed(true)
    }

    /// Sets whether logically NULL rows pass a [`Filter::Pred`] predicate.
    ///
    /// Leaves non-predicate filter variants unchanged.
    #[must_use]
    pub fn with_null_allowed(self, allowed: bool) -> Self {
        match self {
            Self::Pred(cond) => Self::Pred(cond.with_null_allowed(allowed)),
            other => other,
        }
    }

    /// Replaces the comparison overrides on a [`Filter::Pred`] or
    /// [`Filter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_semantics(self, semantics: PredicateSemantics) -> Self {
        match self {
            Self::Pred(cond) => Self::Pred(cond.with_semantics(semantics)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_semantics(semantics)),
            other => other,
        }
    }

    /// Overrides floating-point comparisons on a [`Filter::Pred`] or
    /// [`Filter::Dynamic`] filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_float_compare_mode(self, mode: FloatCompareMode) -> Self {
        match self {
            Self::Pred(cond) => Self::Pred(cond.with_float_compare_mode(mode)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_float_compare_mode(mode)),
            other => other,
        }
    }

    /// Overrides UTF-8 comparisons on a [`Filter::Pred`] or [`Filter::Dynamic`]
    /// filter.
    ///
    /// Leaves opaque callback variants unchanged.
    #[must_use]
    pub fn with_string_compare_mode(self, mode: StringCompareMode) -> Self {
        match self {
            Self::Pred(cond) => Self::Pred(cond.with_string_compare_mode(mode)),
            Self::Dynamic(cond) => Self::Dynamic(cond.with_string_compare_mode(mode)),
            other => other,
        }
    }
}

impl From<ColumnCondition> for Filter {
    fn from(cond: ColumnCondition) -> Self {
        Self::Pred(cond)
    }
}

impl From<DynamicCondition> for Filter {
    fn from(cond: DynamicCondition) -> Self {
        Self::Dynamic(cond)
    }
}

impl fmt::Debug for Filter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pred(cond) => f.debug_tuple("Pred").field(cond).finish(),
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

/// A precompiled single-column [`Predicate`] bound to a materialized [`IrType`].
///
/// Compile once per target column type and call [`Self::evaluate`] on each
/// decoded [`IrColumn`] without repeating scalar validation or pattern
/// compilation. Supports every column type accepted by [`Filter::Pred`]
/// (including dictionary-encoded columns), plus [`Predicate::IsNull`] and
/// [`Predicate::IsNotNull`] on any column type (including structs, lists, and
/// maps).
///
/// # Example
///
/// ```
/// use par1_ir::buffer::IrBuf;
/// use par1_ir::schema::IrType;
/// use par1_ir::IrColumn;
/// use par1_reader::filter::{CompiledCondition, Predicate, ScalarValue};
///
/// # fn main() -> par1_reader::Result<()> {
/// let cond = CompiledCondition::compile(
///     &IrType::Int64,
///     &Predicate::Eq(ScalarValue::Int64(42)),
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
    kind: compile::CompiledPredKind,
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
    pub fn compile(data_type: &IrType, pred: &Predicate, null_allowed: bool) -> Result<Self> {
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
        pred: &Predicate,
        null_allowed: bool,
        semantics: PredicateSemantics,
    ) -> Result<Self> {
        let kind = compile::compile_ir_predicate(data_type, pred, null_allowed, semantics)?;
        Ok(Self { kind })
    }

    /// Whether logically NULL rows pass this compiled condition (for example,
    /// `true` for [`Predicate::IsNull`] even when compiled with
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
        if let Some(mask) = ancestor
            && mask.len() != column.len()
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Ancestor validity mask length {} does not match column length {}",
                mask.len(),
                column.len()
            )));
        }
        run::match_predicate(column, ancestor, &self.kind)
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
