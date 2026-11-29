//! Compilation, target resolution, `ScalarValue` domain binding,
//! NULL-aware constant folding, and pruning-capability analysis for
//! [`Filter`]s.
//!
//! Depends only on `par1_arrow`, `par1_format`, `arrow_array`,
//! `arrow_buffer`, `arrow_schema`, `bytes`, and `crate::settings` (never
//! on `metadata`, `pruning`, `column`, `nested`, or `decoder`).

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "filter compilation foundation; wired into pruning and decoder in follow-up commits"
    )
)]

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use arrow_array::types::{ArrowPrimitiveType, Float16Type};
use arrow_buffer::i256;
use arrow_schema::{DataType, IntervalUnit};
use bytes::Bytes;
use par1_arrow::schema::{ArrowSchemaMapping, LossyTarget, ParquetField, ParquetFieldKind};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_format::types::{ConvertedType, SortOrder, Type as PhysicalType};

use super::{
    ArrayEvaluator, BatchEvaluator, ColumnPredicate, ColumnTarget, DynamicColumnFilter, Filter,
    FilterOrder, ScalarValue,
};
use crate::settings::{ResolvedProjection, resolve_projection};

/// IEEE 754 binary16 native type re-exported via `arrow_array`.
pub(crate) type F16 = <Float16Type as ArrowPrimitiveType>::Native;

/// Milliseconds per day for `INT32 DATE -> Date64` scaling.
pub(crate) const MS_PER_DAY: i128 = 86_400_000;
/// Milliseconds per day as `i64`.
pub(crate) const MS_PER_DAY_I64: i64 = 86_400_000;

/// Inputs needed to compile a read's filters without depending on `metadata`,
/// `pruning`, `column`, `nested`, `decoder`, or `reader`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompileContext<'a> {
    /// Parquet file schema descriptor.
    pub(crate) parquet_schema: &'a SchemaDescriptor,
    /// Resolved Arrow schema mapping and assembly trees.
    pub(crate) arrow_mapping: &'a ArrowSchemaMapping,
    /// `true` when `SchemaOptions::utf8_mode == Utf8Mode::Replace`.
    pub(crate) utf8_replace: bool,
}

/// Resolved target of a single-column filter (`max_rep_level == 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedTarget {
    /// Parquet leaf column index.
    pub(crate) leaf: usize,
    /// Top-level field index in `ArrowSchemaMapping::schema()`.
    pub(crate) root_index: usize,
    /// Child indices walking through `Struct` ancestors from `root_index` to
    /// this leaf. Empty iff the leaf is a flat top-level column (determined by
    /// schema lineage, NOT `max_def <= 1`).
    pub(crate) struct_path: Vec<usize>,
    /// `true` iff any enclosing `Struct` ancestor in `struct_path` is nullable
    /// (requiring ancestor NULL synthesis during evaluation).
    pub(crate) has_nullable_struct_ancestor: bool,
    /// Decoded Arrow data type of this leaf (may be `Dictionary(K, V)`).
    pub(crate) arrow_type: DataType,
    /// Lossy target conversion marker from `ParquetField::lossy()`, if any.
    pub(crate) lossy: Option<LossyTarget>,
}

impl ResolvedTarget {
    /// Whether this target is a flat top-level primitive column with no
    /// enclosing `Struct` ancestors.
    #[inline]
    pub(crate) fn is_flat(&self) -> bool {
        self.struct_path.is_empty()
    }

    /// The underlying value `DataType`, unwrapping any `Dictionary(K, V)`
    /// wrapper to `V`.
    #[inline]
    pub(crate) fn value_type(&self) -> &DataType {
        unwrap_dictionary_value(&self.arrow_type)
    }
}

/// Unwraps nested `Dictionary(K, V)` layers to the underlying value type `V`.
pub(crate) fn unwrap_dictionary_value(mut dt: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value) = dt {
        dt = value;
    }
    dt
}

/// Explicit pruning eligibility flags computed at filter compile time.
///
/// Downstream pruning layers (`pruning/{stats,page_index,bloom}`) must obey
/// these flags. NULL-only pruning (`IsNull`/`IsNotNull` via `null_count`)
/// remains valid even when all value-based flags are `false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PruningCapabilities {
    /// Whether order-based statistics / Page Index pruning (`Range`,
    /// `StartsWith`, and `min`/`max` ordering) is sound.
    pub(crate) can_prune_stats_order: bool,
    /// Whether equality-based statistics / Page Index pruning (`Eq`, `NotEq`,
    /// `In`, `NotIn` via `min`/`max` bounds) is sound.
    pub(crate) can_prune_stats_eq: bool,
    /// Whether Bloom filter (`Sbbf`) pruning is sound for this predicate.
    pub(crate) can_prune_bloom: bool,
}

impl PruningCapabilities {
    /// All value-based pruning disabled (NULL-only pruning may still apply).
    pub(crate) const NONE: Self = Self {
        can_prune_stats_order: false,
        can_prune_stats_eq: false,
        can_prune_bloom: false,
    };

    /// Intersects two capability sets conservatively.
    pub(crate) const fn intersect(self, other: Self) -> Self {
        Self {
            can_prune_stats_order: self.can_prune_stats_order && other.can_prune_stats_order,
            can_prune_stats_eq: self.can_prune_stats_eq && other.can_prune_stats_eq,
            can_prune_bloom: self.can_prune_bloom && other.can_prune_bloom,
        }
    }
}

/// Ordered predicate on a discrete, totally ordered domain (`bool`, integers,
/// decimals, `INT32 DATE` days).
///
/// Exclusive bounds are already normalized to inclusive bounds during
/// compilation, and `In`/`NotIn` lists are sorted, deduplicated, and
/// non-empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OrdPred<T> {
    /// `x == v`
    Eq(T),
    /// `x != v`
    NotEq(T),
    /// Inclusive bounds `[lower, upper]`; at least one bound is `Some`.
    Range {
        /// Inclusive lower bound.
        lower: Option<T>,
        /// Inclusive upper bound.
        upper: Option<T>,
    },
    /// `x IN set` (sorted, deduplicated, len >= 2; len == 1 folds to `Eq`).
    In(Vec<T>),
    /// `x NOT IN set` (sorted, deduplicated, len >= 2; len == 1 folds to `NotEq`).
    NotIn(Vec<T>),
}

/// SQL floating-point predicate on `f16`, `f32`, or `f64`.
///
/// Invariants:
/// - No bound or set member is `NaN` (`NaN` literals are folded during
///   compilation).
/// - `-0.0` literals are canonicalized to `+0.0` (SQL `-0.0 == +0.0`).
/// - `In`/`NotIn` lists are non-empty and deduplicated.
/// - `Range` never folds to `AlwaysTrue`/`IsNotNull`, because `NaN` fails
///   `Range` even when both bounds are unbounded (`[-inf, +inf]`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FloatPred<T> {
    /// `x == v`
    Eq(T),
    /// `x != v`
    NotEq(T),
    /// Bounds `(bound, inclusive)`.
    Range {
        /// Lower bound and inclusivity.
        lower: Option<(T, bool)>,
        /// Upper bound and inclusivity.
        upper: Option<(T, bool)>,
    },
    /// `x IN set` (non-empty, deduplicated, no NaN).
    In(Vec<T>),
    /// `x NOT IN set` (non-empty, deduplicated, no NaN).
    NotIn(Vec<T>),
}

/// Unsigned byte-order predicate for strings, binaries, views, and fixed-size
/// binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BytesPred {
    /// `x == v`
    Eq(Bytes),
    /// `x != v`
    NotEq(Bytes),
    /// Unsigned lexicographical bounds `(bound, inclusive)`.
    Range {
        /// Lower bound and inclusivity.
        lower: Option<(Bytes, bool)>,
        /// Upper bound and inclusivity.
        upper: Option<(Bytes, bool)>,
    },
    /// `x IN set` (sorted, deduplicated, non-empty).
    In(Vec<Bytes>),
    /// `x NOT IN set` (sorted, deduplicated, non-empty).
    NotIn(Vec<Bytes>),
    /// `x.starts_with(prefix)` (non-empty prefix).
    StartsWith(Bytes),
    /// `x.ends_with(suffix)` (non-empty suffix).
    EndsWith(Bytes),
}

/// Bound, domain-normalized predicate for a compiled single-column filter.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TypedPredicate {
    /// Every row passes (including NULLs).
    AlwaysTrue,
    /// No row passes (including NULLs).
    AlwaysFalse,
    /// Only logically NULL rows pass.
    IsNull,
    /// Only logically non-NULL rows pass.
    IsNotNull,
    /// Boolean predicate.
    Bool(OrdPred<bool>),
    /// Signed 8-bit integer.
    Int8(OrdPred<i8>),
    /// Signed 16-bit integer.
    Int16(OrdPred<i16>),
    /// Signed 32-bit integer (also `Date32`, `Time32`, `Interval(YearMonth)`).
    Int32(OrdPred<i32>),
    /// Signed 64-bit integer (also `INT64 -> Date64`, `Time64`, `Timestamp`, `Duration`).
    Int64(OrdPred<i64>),
    /// `INT32 DATE` read as Arrow `Date64`: bounds are stored in exact physical
    /// `i32` days for direct stats/page-index/bloom pruning, and scaled by
    /// `MS_PER_DAY` during residual evaluation on `Date64Array`.
    Date64FromDays(OrdPred<i32>),
    /// Unsigned 8-bit integer.
    UInt8(OrdPred<u8>),
    /// Unsigned 16-bit integer.
    UInt16(OrdPred<u16>),
    /// Unsigned 32-bit integer.
    UInt32(OrdPred<u32>),
    /// Unsigned 64-bit integer.
    UInt64(OrdPred<u64>),
    /// IEEE 754 binary16 (exact `f16` bounds after adjacent rounding).
    Float16(FloatPred<F16>),
    /// IEEE 754 binary32 (exact `f32` bounds).
    Float32(FloatPred<f32>),
    /// IEEE 754 binary64.
    Float64(FloatPred<f64>),
    /// Unscaled `Decimal32`.
    Decimal32(OrdPred<i32>),
    /// Unscaled `Decimal64`.
    Decimal64(OrdPred<i64>),
    /// Unscaled `Decimal128`.
    Decimal128(OrdPred<i128>),
    /// Unscaled `Decimal256`.
    Decimal256(OrdPred<i256>),
    /// Unsigned byte-order predicate (`Utf8*`, `Binary*`, `FixedSizeBinary`, `Interval(DayTime)`).
    Bytes(BytesPred),
}

/// A compiled single-column structured predicate ready for pruning and
/// residual evaluation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CompiledColumnPredicate {
    /// Resolved leaf target and struct-ancestor lineage.
    pub(crate) target: ResolvedTarget,
    /// Domain-bound, NULL-aware folded predicate.
    pub(crate) predicate: TypedPredicate,
    /// Whether a logically NULL value passes (`false` for canonical
    /// `AlwaysFalse`/`IsNull`/`IsNotNull`, `true` for `AlwaysTrue`).
    pub(crate) null_allowed: bool,
    /// Pruning eligibility flags for stats, page index, and Bloom filters.
    pub(crate) capabilities: PruningCapabilities,
}

impl CompiledColumnPredicate {
    /// Whether a logically NULL row passes this predicate.
    #[inline]
    pub(crate) fn passes_null(&self) -> bool {
        match self.predicate {
            TypedPredicate::AlwaysTrue | TypedPredicate::IsNull => true,
            TypedPredicate::AlwaysFalse | TypedPredicate::IsNotNull => false,
            _ => self.null_allowed,
        }
    }

    /// Conjunction (`self AND other`) of two predicates on the **same leaf**,
    /// preserving NULL acceptability accurately (e.g. `IsNull AND Eq(7, true)`
    /// folds to `IsNull`, not `AlwaysFalse`).
    ///
    /// Returns `Some(combined)` when the two predicates simplify into one
    /// equivalent predicate, or `None` when they should remain separate
    /// conjunctive predicates.
    pub(crate) fn intersect(&self, other: &Self) -> Option<Self> {
        if self.target.leaf != other.target.leaf {
            return None;
        }
        let caps = self.capabilities.intersect(other.capabilities);
        let null_ok = self.passes_null() && other.passes_null();

        // Trivial absorbing/identity cases.
        if matches!(self.predicate, TypedPredicate::AlwaysFalse)
            || matches!(other.predicate, TypedPredicate::AlwaysFalse)
        {
            return Some(Self::folded(
                self.target.clone(),
                TypedPredicate::AlwaysFalse,
                false,
            ));
        }
        if matches!(self.predicate, TypedPredicate::AlwaysTrue) {
            return Some(other.clone());
        }
        if matches!(other.predicate, TypedPredicate::AlwaysTrue) {
            return Some(self.clone());
        }

        // `IsNull AND P`: non-NULL never passes; NULL passes iff `P.passes_null()`.
        if matches!(self.predicate, TypedPredicate::IsNull)
            || matches!(other.predicate, TypedPredicate::IsNull)
        {
            return Some(Self::folded(
                self.target.clone(),
                if null_ok {
                    TypedPredicate::IsNull
                } else {
                    TypedPredicate::AlwaysFalse
                },
                false,
            ));
        }

        // `IsNotNull AND P`: drops NULL acceptability from `P`.
        if matches!(self.predicate, TypedPredicate::IsNotNull) {
            return Some(Self {
                null_allowed: false,
                ..other.clone()
            });
        }
        if matches!(other.predicate, TypedPredicate::IsNotNull) {
            return Some(Self {
                null_allowed: false,
                ..self.clone()
            });
        }

        // Same-domain discrete `OrdPred` intersection (Eq/Range).
        macro_rules! intersect_ord {
            ($variant:ident, $min:expr, $max:expr) => {
                if let (TypedPredicate::$variant(a), TypedPredicate::$variant(b)) =
                    (&self.predicate, &other.predicate)
                    && let Some(merged) = intersect_ord_pred(a, b, $min, $max)
                {
                    let pred = match merged {
                        OrdMerge::Empty => {
                            return Some(Self::folded(
                                self.target.clone(),
                                null_fold_empty(null_ok),
                                false,
                            ));
                        }
                        OrdMerge::Full => {
                            return Some(Self::folded(
                                self.target.clone(),
                                null_fold_non_null_tautology(null_ok),
                                null_ok,
                            ));
                        }
                        OrdMerge::Pred(p) => TypedPredicate::$variant(p),
                    };
                    let can_bloom = (self.capabilities.can_prune_bloom
                        || other.capabilities.can_prune_bloom)
                        && matches!(
                            pred,
                            TypedPredicate::$variant(OrdPred::Eq(_) | OrdPred::In(_))
                        );
                    return Some(Self {
                        target: self.target.clone(),
                        predicate: pred,
                        null_allowed: null_ok,
                        capabilities: PruningCapabilities {
                            can_prune_bloom: can_bloom,
                            ..caps
                        },
                    });
                }
            };
        }

        intersect_ord!(Bool, false, true);
        intersect_ord!(Int8, i8::MIN, i8::MAX);
        intersect_ord!(Int16, i16::MIN, i16::MAX);
        intersect_ord!(Int32, i32::MIN, i32::MAX);
        intersect_ord!(Int64, i64::MIN, i64::MAX);
        intersect_ord!(Date64FromDays, i32::MIN, i32::MAX);
        intersect_ord!(UInt8, u8::MIN, u8::MAX);
        intersect_ord!(UInt16, u16::MIN, u16::MAX);
        intersect_ord!(UInt32, u32::MIN, u32::MAX);
        intersect_ord!(UInt64, u64::MIN, u64::MAX);
        intersect_ord!(Decimal32, i32::MIN, i32::MAX);
        intersect_ord!(Decimal64, i64::MIN, i64::MAX);
        intersect_ord!(Decimal128, i128::MIN, i128::MAX);
        intersect_ord!(Decimal256, i256::MIN, i256::MAX);

        None
    }

    fn folded(target: ResolvedTarget, predicate: TypedPredicate, null_allowed: bool) -> Self {
        Self {
            target,
            predicate,
            null_allowed,
            capabilities: PruningCapabilities::NONE,
        }
    }
}

/// One compiled filter, preserving its caller registration `id`.
#[derive(Clone)]
pub(crate) enum CompiledFilter {
    /// Compiled structured single-column predicate.
    Column {
        /// Registration order index (`0..filters.len()`).
        id: usize,
        /// Compiled predicate.
        compiled: CompiledColumnPredicate,
    },
    /// Opaque single-column array evaluator.
    ColumnEval {
        /// Registration order index.
        id: usize,
        /// Resolved single-column target.
        target: ResolvedTarget,
        /// Caller evaluator.
        evaluator: Arc<dyn ArrayEvaluator>,
    },
    /// Dynamic single-column predicate evaluated via per-boundary snapshots.
    DynamicColumn {
        /// Registration order index.
        id: usize,
        /// Resolved single-column target.
        target: ResolvedTarget,
        /// Caller dynamic predicate source.
        source: Arc<dyn DynamicColumnFilter>,
        /// Parquet column descriptor retained for on-demand snapshot binding.
        descriptor: Arc<ColumnDescriptor>,
        /// `Utf8Mode::Replace` flag retained for on-demand snapshot binding.
        utf8_replace: bool,
    },
    /// Opaque multi-column batch evaluator.
    Batch {
        /// Registration order index.
        id: usize,
        /// Resolved projection the evaluator receives.
        projection: ResolvedProjection,
        /// Caller evaluator.
        evaluator: Arc<dyn BatchEvaluator>,
    },
}

impl CompiledFilter {
    /// Registration order index (`0..filters.len()`).
    #[inline]
    pub(crate) fn id(&self) -> usize {
        match self {
            Self::Column { id, .. }
            | Self::ColumnEval { id, .. }
            | Self::DynamicColumn { id, .. }
            | Self::Batch { id, .. } => *id,
        }
    }

    /// Compiles a snapshot `predicate` from a [`Self::DynamicColumn`] filter
    /// with `null_allowed = false` (dynamic filters have no `null_allowed`).
    ///
    /// Returns `Ok(None)` when `predicate` is `None` (passes all rows for this
    /// snapshot without folding permanently).
    pub(crate) fn compile_dynamic_snapshot(
        &self,
        predicate: Option<&ColumnPredicate>,
    ) -> Result<Option<CompiledColumnPredicate>> {
        let Self::DynamicColumn {
            target,
            descriptor,
            utf8_replace,
            ..
        } = self
        else {
            return Err(ParquetError::General(
                "compile_dynamic_snapshot called on non-DynamicColumn filter".to_string(),
            ));
        };
        let Some(pred) = predicate else {
            return Ok(None);
        };
        compile_column_predicate(target, descriptor, *utf8_replace, pred, false).map(Some)
    }
}

impl fmt::Debug for CompiledFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Column { id, compiled } => f
                .debug_struct("Column")
                .field("id", id)
                .field("compiled", compiled)
                .finish(),
            Self::ColumnEval { id, target, .. } => f
                .debug_struct("ColumnEval")
                .field("id", id)
                .field("target", target)
                .finish_non_exhaustive(),
            Self::DynamicColumn {
                id, target, source, ..
            } => f
                .debug_struct("DynamicColumn")
                .field("id", id)
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::Batch { id, projection, .. } => f
                .debug_struct("Batch")
                .field("id", id)
                .field("leaves", &projection.leaves)
                .finish_non_exhaustive(),
        }
    }
}

/// All compiled filters of a read, preserving caller registration order.
#[derive(Debug, Clone)]
pub(crate) struct CompiledFilters {
    filters: Vec<CompiledFilter>,
    order: FilterOrder,
    /// Sorted, deduplicated Parquet leaf indices referenced by any filter.
    filter_leaves: Vec<usize>,
    /// `true` iff static column predicates prove no row can pass (ignoring row
    /// groups with `apply_filters = false`).
    statically_false: bool,
}

impl CompiledFilters {
    /// Compiles `filters` against `ctx`, preserving caller registration order
    /// (so `FilterOrder::Fixed` never reorders `Filter::Batch` behind
    /// single-column filters).
    pub(crate) fn compile(
        ctx: &CompileContext<'_>,
        filters: &[Filter],
        order: FilterOrder,
    ) -> Result<Self> {
        let mut compiled = Vec::with_capacity(filters.len());
        let mut filter_leaves = Vec::new();
        let mut statically_false = false;

        for (id, filter) in filters.iter().enumerate() {
            match filter {
                Filter::Column {
                    target,
                    predicate,
                    null_allowed,
                } => {
                    let resolved = resolve_target(ctx, target)?;
                    let descriptor = ctx.parquet_schema.column(resolved.leaf);
                    let pred = compile_column_predicate(
                        &resolved,
                        descriptor,
                        ctx.utf8_replace,
                        predicate,
                        *null_allowed,
                    )?;
                    if matches!(pred.predicate, TypedPredicate::AlwaysFalse) {
                        statically_false = true;
                    }
                    filter_leaves.push(resolved.leaf);
                    compiled.push(CompiledFilter::Column { id, compiled: pred });
                }
                Filter::ColumnEval { target, evaluator } => {
                    let resolved = resolve_target(ctx, target)?;
                    filter_leaves.push(resolved.leaf);
                    compiled.push(CompiledFilter::ColumnEval {
                        id,
                        target: resolved,
                        evaluator: Arc::clone(evaluator),
                    });
                }
                Filter::DynamicColumn { target, source } => {
                    let resolved = resolve_target(ctx, target)?;
                    let descriptor = Arc::clone(&ctx.parquet_schema.columns()[resolved.leaf]);
                    filter_leaves.push(resolved.leaf);
                    compiled.push(CompiledFilter::DynamicColumn {
                        id,
                        target: resolved,
                        source: Arc::clone(source),
                        descriptor,
                        utf8_replace: ctx.utf8_replace,
                    });
                }
                Filter::Batch {
                    projection,
                    evaluator,
                } => {
                    let resolved = resolve_projection(ctx.arrow_mapping, projection)?;
                    filter_leaves.extend_from_slice(&resolved.leaves);
                    compiled.push(CompiledFilter::Batch {
                        id,
                        projection: resolved,
                        evaluator: Arc::clone(evaluator),
                    });
                }
            }
        }

        // Detect static contradictions across same-leaf static Column filters
        // without altering `compiled` order (preserving FilterOrder::Fixed).
        if !statically_false {
            let mut per_leaf: Vec<CompiledColumnPredicate> = Vec::new();
            for cf in &compiled {
                if let CompiledFilter::Column { compiled: pred, .. } = cf {
                    if let Some(existing) = per_leaf
                        .iter_mut()
                        .find(|p| p.target.leaf == pred.target.leaf)
                    {
                        if let Some(merged) = existing.intersect(pred) {
                            if matches!(merged.predicate, TypedPredicate::AlwaysFalse) {
                                statically_false = true;
                                break;
                            }
                            *existing = merged;
                        }
                    } else {
                        per_leaf.push(pred.clone());
                    }
                }
            }
        }

        filter_leaves.sort_unstable();
        filter_leaves.dedup();

        Ok(Self {
            filters: compiled,
            order,
            filter_leaves,
            statically_false,
        })
    }

    /// Compiled filters in exact caller registration order.
    #[inline]
    pub(crate) fn filters(&self) -> &[CompiledFilter] {
        &self.filters
    }

    /// Filter evaluation order requested by the caller.
    #[inline]
    pub(crate) fn order(&self) -> FilterOrder {
        self.order
    }

    /// Sorted, deduplicated Parquet leaf indices needed by all filters.
    #[inline]
    pub(crate) fn filter_leaves(&self) -> &[usize] {
        &self.filter_leaves
    }

    /// Whether static column predicates already prove no row can pass.
    #[inline]
    pub(crate) fn is_statically_false(&self) -> bool {
        self.statically_false
    }

    /// Whether any filter is non-static (`ColumnEval`, `DynamicColumn`, or
    /// `Batch`), which prevents proving RG-wide `fully_matched` from footer
    /// statistics alone.
    pub(crate) fn has_opaque_or_dynamic(&self) -> bool {
        self.filters.iter().any(|f| {
            matches!(
                f,
                CompiledFilter::ColumnEval { .. }
                    | CompiledFilter::DynamicColumn { .. }
                    | CompiledFilter::Batch { .. }
            )
        })
    }

    /// Returns static single-column predicates with same-leaf predicates
    /// opportunistically merged for pruning (e.g. `IsNull AND Eq(7, true)` ->
    /// `IsNull`, `x >= 10 AND x <= 20` -> `Range [10, 20]`).
    pub(crate) fn pruning_column_predicates(&self) -> Vec<CompiledColumnPredicate> {
        let mut out: Vec<CompiledColumnPredicate> = Vec::new();
        for cf in &self.filters {
            let CompiledFilter::Column { compiled: pred, .. } = cf else {
                continue;
            };
            let mut merged = false;
            for existing in &mut out {
                if existing.target.leaf == pred.target.leaf
                    && let Some(combined) = existing.intersect(pred)
                {
                    *existing = combined;
                    merged = true;
                    break;
                }
            }
            if !merged {
                out.push(pred.clone());
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Target resolution & nested target policy

/// Resolves `target` against `ctx`, rejecting missing/ambiguous targets and
/// repeated leaves (`max_rep_level > 0`) with [`ParquetError::InvalidInput`].
pub(crate) fn resolve_target(
    ctx: &CompileContext<'_>,
    target: &ColumnTarget,
) -> Result<ResolvedTarget> {
    let mapping = ctx.arrow_mapping;
    let leaf = match target {
        ColumnTarget::Leaf(idx) => {
            if mapping.field_for_leaf(*idx).is_none() {
                return Err(ParquetError::InvalidInput(format!(
                    "Filter target leaf {idx} is not in the Arrow schema (of {} Parquet leaves)",
                    mapping.num_parquet_leaves()
                )));
            }
            *idx
        }
        ColumnTarget::Name(name) => {
            let mut flat_matches = Vec::new();
            let mut nested_match = false;
            for field in mapping.fields() {
                if field.field().name() == name {
                    match field.kind() {
                        ParquetFieldKind::Primitive { leaf } => flat_matches.push(*leaf),
                        _ => nested_match = true,
                    }
                }
            }
            match flat_matches.as_slice() {
                [leaf] => *leaf,
                [] if nested_match => {
                    return Err(ParquetError::InvalidInput(format!(
                        "Filter target column {name:?} is a nested column; use ColumnTarget::Path \
                         for struct leaves or Filter::Batch for List/Map columns"
                    )));
                }
                [] => {
                    return Err(ParquetError::InvalidInput(format!(
                        "The schema has no flat column named {name:?}"
                    )));
                }
                _ => {
                    return Err(ParquetError::InvalidInput(format!(
                        "Filter target column name {name:?} is ambiguous ({} matching columns)",
                        flat_matches.len()
                    )));
                }
            }
        }
        ColumnTarget::Path(path) => {
            let parts: Vec<&str> = path.iter().map(String::as_str).collect();
            let candidates: Vec<usize> = mapping
                .leaves_for_path(&parts)
                .into_iter()
                .filter(|&leaf| mapping.root_for_leaf(leaf).is_some())
                .collect();
            let exact: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&leaf| ctx.parquet_schema.column(leaf).path().parts() == parts.as_slice())
                .collect();
            match exact.as_slice() {
                [leaf] => *leaf,
                [] if !candidates.is_empty() => {
                    return Err(ParquetError::InvalidInput(format!(
                        "Filter target path {path:?} names a group, not a leaf column"
                    )));
                }
                [] => {
                    return Err(ParquetError::InvalidInput(format!(
                        "The schema has no leaf column at path {path:?}"
                    )));
                }
                _ => {
                    return Err(ParquetError::InvalidInput(format!(
                        "Filter target path {path:?} is ambiguous ({} matching leaves)",
                        exact.len()
                    )));
                }
            }
        }
        ColumnTarget::FieldId(id) => {
            let candidates: Vec<usize> = mapping
                .leaves_for_field_id(*id)
                .into_iter()
                .filter(|&leaf| mapping.root_for_leaf(leaf).is_some())
                .collect();
            let exact: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&leaf| ctx.parquet_schema.column(leaf).primitive().field_id() == Some(*id))
                .collect();
            match exact.as_slice() {
                [leaf] => *leaf,
                [] if !candidates.is_empty() => {
                    return Err(ParquetError::InvalidInput(format!(
                        "Filter target field_id {id} names a group, not a leaf column"
                    )));
                }
                [] => {
                    return Err(ParquetError::InvalidInput(format!(
                        "The schema has no leaf column with field_id {id}"
                    )));
                }
                _ => {
                    return Err(ParquetError::InvalidInput(format!(
                        "Filter target field_id {id} is ambiguous ({} matching leaves)",
                        exact.len()
                    )));
                }
            }
        }
    };

    let descriptor = ctx.parquet_schema.column(leaf);
    if descriptor.max_rep_level() > 0 {
        return Err(ParquetError::InvalidInput(format!(
            "Single-column filter cannot target repeated leaf '{}' (max_rep_level = {}); \
             use Filter::Batch over the assembled List/Map column instead",
            descriptor.path().parts().join("."),
            descriptor.max_rep_level()
        )));
    }

    let root_index = mapping.root_for_leaf(leaf).ok_or_else(|| {
        ParquetError::InvalidInput(format!("Leaf column {leaf} is not in the Arrow schema"))
    })?;
    let root_field = &mapping.fields()[root_index];
    let mut struct_path = Vec::new();
    let (leaf_field, has_nullable_struct_ancestor) =
        find_struct_leaf_lineage(root_field, leaf, &mut struct_path, false).ok_or_else(|| {
            ParquetError::InvalidInput(format!(
                "Single-column filter cannot target leaf '{}' inside a List/Map; \
                 use Filter::Batch over the assembled column instead",
                descriptor.path().parts().join(".")
            ))
        })?;

    Ok(ResolvedTarget {
        leaf,
        root_index,
        struct_path,
        has_nullable_struct_ancestor,
        arrow_type: leaf_field.data_type().clone(),
        lossy: leaf_field.lossy(),
    })
}

/// Walks `ParquetField` lineage through `Struct` ancestors to locate `target_leaf`.
fn find_struct_leaf_lineage<'a>(
    node: &'a ParquetField,
    target_leaf: usize,
    path: &mut Vec<usize>,
    any_nullable_ancestor: bool,
) -> Option<(&'a ParquetField, bool)> {
    match node.kind() {
        ParquetFieldKind::Primitive { leaf } if *leaf == target_leaf => {
            Some((node, any_nullable_ancestor))
        }
        ParquetFieldKind::Primitive { .. } => None,
        ParquetFieldKind::Struct { children } => {
            let ancestor_nullable =
                any_nullable_ancestor || node.nullable() || node.field().is_nullable();
            for (idx, child) in children.iter().enumerate() {
                path.push(idx);
                if let Some(found) =
                    find_struct_leaf_lineage(child, target_leaf, path, ancestor_nullable)
                {
                    return Some(found);
                }
                path.pop();
            }
            None
        }
        ParquetFieldKind::List { .. } | ParquetFieldKind::Map { .. } => None,
    }
}

// ---------------------------------------------------------------------------
// ColumnPredicate compilation, domain binding, folding & capability guards

/// Compiles `predicate` against `target` and `descriptor`, performing domain
/// binding, NULL-aware constant folding, and pruning-capability analysis.
pub(crate) fn compile_column_predicate(
    target: &ResolvedTarget,
    descriptor: &ColumnDescriptor,
    utf8_replace: bool,
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<CompiledColumnPredicate> {
    let val_ty = target.value_type();
    let physical = descriptor.physical_type();

    // Fast path for IsNull / IsNotNull (valid on every non-repeated leaf type).
    match predicate {
        ColumnPredicate::IsNull => {
            let typed = if matches!(val_ty, DataType::Null) {
                TypedPredicate::AlwaysTrue
            } else {
                TypedPredicate::IsNull
            };
            return Ok(CompiledColumnPredicate {
                target: target.clone(),
                predicate: typed,
                null_allowed: false,
                capabilities: PruningCapabilities::NONE,
            });
        }
        ColumnPredicate::IsNotNull => {
            let typed = if matches!(val_ty, DataType::Null) {
                if null_allowed {
                    TypedPredicate::AlwaysTrue
                } else {
                    TypedPredicate::AlwaysFalse
                }
            } else if null_allowed {
                TypedPredicate::AlwaysTrue
            } else {
                TypedPredicate::IsNotNull
            };
            let is_always_true = matches!(typed, TypedPredicate::AlwaysTrue);
            return Ok(CompiledColumnPredicate {
                target: target.clone(),
                predicate: typed,
                null_allowed: is_always_true,
                capabilities: PruningCapabilities::NONE,
            });
        }
        _ => {}
    }

    // Bind scalar(s) to the target value domain with NULL-aware constant folding.
    let typed = bind_predicate(val_ty, physical, predicate, null_allowed)?;

    // Canonicalize null_allowed on folded terminal predicates.
    let effective_null_allowed = match typed {
        TypedPredicate::AlwaysTrue => true,
        TypedPredicate::AlwaysFalse | TypedPredicate::IsNull | TypedPredicate::IsNotNull => false,
        _ => null_allowed,
    };

    let capabilities = compute_capabilities(target, descriptor, utf8_replace, &typed);

    Ok(CompiledColumnPredicate {
        target: target.clone(),
        predicate: typed,
        null_allowed: effective_null_allowed,
        capabilities,
    })
}

/// Computes explicit pruning eligibility flags for a compiled predicate.
fn compute_capabilities(
    target: &ResolvedTarget,
    descriptor: &ColumnDescriptor,
    utf8_replace: bool,
    typed: &TypedPredicate,
) -> PruningCapabilities {
    // Folded terminal predicates do not need value-based stats or Bloom pruning
    // (IsNull/IsNotNull use null_count directly; AlwaysTrue/AlwaysFalse are constant).
    if matches!(
        typed,
        TypedPredicate::AlwaysTrue
            | TypedPredicate::AlwaysFalse
            | TypedPredicate::IsNull
            | TypedPredicate::IsNotNull
    ) {
        return PruningCapabilities::NONE;
    }

    let val_ty = target.value_type();
    let physical = descriptor.physical_type();

    // Lossy targets (INT96 sub-unit truncation, INTERVAL -> YearMonth/DayTime),
    // INT96 (even Nanosecond), and SortOrder::UNDEFINED (GEOMETRY, GEOGRAPHY,
    // VARIANT, INTERVAL, UNKNOWN) disable all value-based stats and Bloom pruning.
    let is_lossy_or_undefined = target.lossy.is_some()
        || physical == PhysicalType::INT96
        || descriptor.sort_order() == SortOrder::UNDEFINED
        || descriptor.converted_type() == Some(ConvertedType::INTERVAL);
    if is_lossy_or_undefined {
        return PruningCapabilities::NONE;
    }

    // Narrow integers backed by INT32 wrap out-of-range stored values to their
    // low bits (e.g. INT32 256 -> UInt8 0), so preimages are not unique.
    let is_wrapping_narrow_int = physical == PhysicalType::INT32
        && matches!(
            val_ty,
            DataType::Int8 | DataType::Int16 | DataType::UInt8 | DataType::UInt16
        );
    if is_wrapping_narrow_int {
        return PruningCapabilities::NONE;
    }

    let is_utf8_replace = utf8_replace
        && matches!(
            val_ty,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        );

    let mut can_prune_stats_order = !is_utf8_replace;
    let mut can_prune_stats_eq = true;

    // Bloom filters apply only to Eq/In, and never to BOOLEAN or variable-length
    // BYTE_ARRAY DECIMAL (multiple encodings of the same numeric value).
    let is_variable_byte_array_decimal = physical == PhysicalType::BYTE_ARRAY
        && matches!(
            val_ty,
            DataType::Decimal32(_, _)
                | DataType::Decimal64(_, _)
                | DataType::Decimal128(_, _)
                | DataType::Decimal256(_, _)
        );
    let mut can_prune_bloom =
        physical != PhysicalType::BOOLEAN && !is_variable_byte_array_decimal && is_eq_or_in(typed);

    // Predicate-specific restrictions on byte predicates.
    if let TypedPredicate::Bytes(bp) = typed {
        match bp {
            BytesPred::EndsWith(_) => {
                return PruningCapabilities::NONE;
            }
            BytesPred::StartsWith(_) => {
                can_prune_stats_eq = false;
                can_prune_bloom = false;
            }
            BytesPred::Eq(b) | BytesPred::NotEq(b) => {
                if is_utf8_replace && has_ambiguous_utf8_replace_preimage(b) {
                    can_prune_stats_eq = false;
                    can_prune_bloom = false;
                }
            }
            BytesPred::In(vs) | BytesPred::NotIn(vs) => {
                if is_utf8_replace && vs.iter().any(|b| has_ambiguous_utf8_replace_preimage(b)) {
                    can_prune_stats_eq = false;
                    can_prune_bloom = false;
                }
            }
            BytesPred::Range { .. } => {
                can_prune_stats_eq = false;
                can_prune_bloom = false;
            }
        }
    }

    // `StartsWith`/`Range` don't use equality pruning, and `Eq`/`In` may still
    // use order bounds (`v < min || v > max`), so keep `can_prune_stats_order`
    // reflecting column order soundness (false for Utf8Mode::Replace).
    if is_utf8_replace {
        can_prune_stats_order = false;
    }

    PruningCapabilities {
        can_prune_stats_order,
        can_prune_stats_eq,
        can_prune_bloom,
    }
}

/// Under `Utf8Mode::Replace`, any invalid UTF-8 byte sequence is replaced by
/// `U+FFFD`. A literal that contains `U+FFFD` (or is itself invalid UTF-8) has
/// an ambiguous raw-byte preimage, so raw stats/Bloom cannot prove absence.
fn has_ambiguous_utf8_replace_preimage(bytes: &[u8]) -> bool {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.contains('\u{FFFD}'),
        Err(_) => true,
    }
}

fn is_eq_or_in(typed: &TypedPredicate) -> bool {
    matches!(
        typed,
        TypedPredicate::Bool(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Int8(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Int16(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Int32(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Int64(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Date64FromDays(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::UInt8(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::UInt16(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::UInt32(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::UInt64(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Float16(FloatPred::Eq(_) | FloatPred::In(_))
            | TypedPredicate::Float32(FloatPred::Eq(_) | FloatPred::In(_))
            | TypedPredicate::Float64(FloatPred::Eq(_) | FloatPred::In(_))
            | TypedPredicate::Decimal32(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Decimal64(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Decimal128(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Decimal256(OrdPred::Eq(_) | OrdPred::In(_))
            | TypedPredicate::Bytes(BytesPred::Eq(_) | BytesPred::In(_))
    )
}

#[inline]
fn null_fold_empty(null_allowed: bool) -> TypedPredicate {
    if null_allowed {
        TypedPredicate::IsNull
    } else {
        TypedPredicate::AlwaysFalse
    }
}

#[inline]
fn null_fold_non_null_tautology(null_allowed: bool) -> TypedPredicate {
    if null_allowed {
        TypedPredicate::AlwaysTrue
    } else {
        TypedPredicate::IsNotNull
    }
}

/// Binds a non-`IsNull`/non-`IsNotNull` [`ColumnPredicate`] to `val_ty` and
/// `physical`.
fn bind_predicate(
    val_ty: &DataType,
    physical: PhysicalType,
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<TypedPredicate> {
    match val_ty {
        DataType::Null => Ok(if null_allowed {
            TypedPredicate::AlwaysTrue
        } else {
            TypedPredicate::AlwaysFalse
        }),
        DataType::Boolean => bind_bool(predicate, null_allowed),
        DataType::Int8 => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i8::MIN),
            i128::from(i8::MAX),
            |v| v as i8,
            TypedPredicate::Int8,
        ),
        DataType::Int16 => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i16::MIN),
            i128::from(i16::MAX),
            |v| v as i16,
            TypedPredicate::Int16,
        ),
        DataType::Int32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Interval(IntervalUnit::YearMonth) => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            |v| v as i32,
            TypedPredicate::Int32,
        ),
        DataType::Int64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_) => bind_int_domain(
            predicate,
            null_allowed,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            |v| v as i64,
            TypedPredicate::Int64,
        ),
        DataType::Date64 => {
            if physical == PhysicalType::INT32 {
                bind_date64_from_days(predicate, null_allowed)
            } else {
                // INT64 -> Date64 is an identity mapping in milliseconds.
                bind_int_domain(
                    predicate,
                    null_allowed,
                    i128::from(i64::MIN),
                    i128::from(i64::MAX),
                    |v| v as i64,
                    TypedPredicate::Int64,
                )
            }
        }
        DataType::UInt8 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u8::MAX),
            |v| v as u8,
            TypedPredicate::UInt8,
        ),
        DataType::UInt16 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u16::MAX),
            |v| v as u16,
            TypedPredicate::UInt16,
        ),
        DataType::UInt32 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u32::MAX),
            |v| v as u32,
            TypedPredicate::UInt32,
        ),
        DataType::UInt64 => bind_int_domain(
            predicate,
            null_allowed,
            0,
            i128::from(u64::MAX),
            |v| v as u64,
            TypedPredicate::UInt64,
        ),
        DataType::Float16 => bind_float16(predicate, null_allowed),
        DataType::Float32 => bind_float32(predicate, null_allowed),
        DataType::Float64 => bind_float64(predicate, null_allowed),
        DataType::Decimal32(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            i256::from_i128(i128::from(i32::MIN)),
            i256::from_i128(i128::from(i32::MAX)),
            |v| v.to_i128().unwrap() as i32,
            TypedPredicate::Decimal32,
        ),
        DataType::Decimal64(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            i256::from_i128(i128::from(i64::MIN)),
            i256::from_i128(i128::from(i64::MAX)),
            |v| v.to_i128().unwrap() as i64,
            TypedPredicate::Decimal64,
        ),
        DataType::Decimal128(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            i256::from_i128(i128::MIN),
            i256::from_i128(i128::MAX),
            |v| v.to_i128().unwrap(),
            TypedPredicate::Decimal128,
        ),
        DataType::Decimal256(_, _) => bind_decimal_domain(
            predicate,
            null_allowed,
            i256::MIN,
            i256::MAX,
            |v| v,
            TypedPredicate::Decimal256,
        ),
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => bind_bytes(predicate, null_allowed, None),
        DataType::FixedSizeBinary(width) => {
            bind_bytes(predicate, null_allowed, usize::try_from(*width).ok())
        }
        DataType::Interval(IntervalUnit::DayTime) => bind_bytes(predicate, null_allowed, Some(8)),
        other => Err(ParquetError::InvalidInput(format!(
            "ColumnPredicate is not supported for Arrow column type {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Bool binding

fn scalar_as_bool(s: &ScalarValue) -> Result<bool> {
    match s {
        ScalarValue::Bool(b) => Ok(*b),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare Boolean column against scalar {other:?}"
        ))),
    }
}

fn bind_bool(predicate: &ColumnPredicate, null_allowed: bool) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => Ok(TypedPredicate::Bool(OrdPred::Eq(scalar_as_bool(s)?))),
        ColumnPredicate::NotEq(s) => Ok(TypedPredicate::Bool(OrdPred::NotEq(scalar_as_bool(s)?))),
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_bool(s)?, *inc)))
                .transpose()?;
            let upper_bound = upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_bool(s)?, *inc)))
                .transpose()?;
            let lo = match lower_bound {
                None => false,
                Some((v, true)) => v,
                Some((true, false)) => return Ok(null_fold_empty(null_allowed)),
                Some((false, false)) => true,
            };
            let hi = match upper_bound {
                None => true,
                Some((v, true)) => v,
                Some((false, false)) => return Ok(null_fold_empty(null_allowed)),
                Some((true, false)) => false,
            };
            if lo && !hi {
                Ok(null_fold_empty(null_allowed))
            } else if !lo && hi {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(TypedPredicate::Bool(OrdPred::Eq(lo)))
            }
        }
        ColumnPredicate::In(vs) => {
            let mut vals: Vec<bool> = vs.iter().map(scalar_as_bool).collect::<Result<_>>()?;
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [v] => Ok(TypedPredicate::Bool(OrdPred::Eq(*v))),
                [false, true] => Ok(null_fold_non_null_tautology(null_allowed)),
                _ => unreachable!(),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals: Vec<bool> = vs.iter().map(scalar_as_bool).collect::<Result<_>>()?;
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [v] => Ok(TypedPredicate::Bool(OrdPred::NotEq(*v))),
                [false, true] => Ok(null_fold_empty(null_allowed)),
                _ => unreachable!(),
            }
        }
        ColumnPredicate::StartsWith(_) | ColumnPredicate::EndsWith(_) => {
            Err(ParquetError::InvalidInput(
                "StartsWith/EndsWith is only valid on string or binary columns".to_string(),
            ))
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Integer & temporal domain binding

fn scalar_as_i128(s: &ScalarValue) -> Result<i128> {
    match s {
        ScalarValue::Int32(v) => Ok(i128::from(*v)),
        ScalarValue::Int64(v) => Ok(i128::from(*v)),
        ScalarValue::Int128(v) => Ok(*v),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare integer/temporal column against scalar {other:?}"
        ))),
    }
}

fn bind_int_domain<T: Ord + Copy>(
    predicate: &ColumnPredicate,
    null_allowed: bool,
    dom_min: i128,
    dom_max: i128,
    cast: fn(i128) -> T,
    wrap: fn(OrdPred<T>) -> TypedPredicate,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let v = scalar_as_i128(s)?;
            if v < dom_min || v > dom_max {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(wrap(OrdPred::Eq(cast(v))))
            }
        }
        ColumnPredicate::NotEq(s) => {
            let v = scalar_as_i128(s)?;
            if v < dom_min || v > dom_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(wrap(OrdPred::NotEq(cast(v))))
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_i128(s)?, *inc)))
                .transpose()?;
            let upper_bound = upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_i128(s)?, *inc)))
                .transpose()?;
            let lo = match lower_bound {
                None => dom_min,
                Some((v, true)) => v.max(dom_min),
                Some((v, false)) => {
                    if v >= dom_max {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    v.saturating_add(1).max(dom_min)
                }
            };
            let hi = match upper_bound {
                None => dom_max,
                Some((v, true)) => v.min(dom_max),
                Some((v, false)) => {
                    if v <= dom_min {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    v.saturating_sub(1).min(dom_max)
                }
            };
            if lo > hi {
                Ok(null_fold_empty(null_allowed))
            } else if lo == dom_min && hi == dom_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if lo == hi {
                Ok(wrap(OrdPred::Eq(cast(lo))))
            } else {
                Ok(wrap(OrdPred::Range {
                    lower: (lo > dom_min).then(|| cast(lo)),
                    upper: (hi < dom_max).then(|| cast(hi)),
                }))
            }
        }
        ColumnPredicate::In(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let v = scalar_as_i128(s)?;
                if v >= dom_min && v <= dom_max {
                    vals.push(cast(v));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [single] => Ok(wrap(OrdPred::Eq(*single))),
                _ => Ok(wrap(OrdPred::In(vals))),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let v = scalar_as_i128(s)?;
                if v >= dom_min && v <= dom_max {
                    vals.push(cast(v));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [single] => Ok(wrap(OrdPred::NotEq(*single))),
                _ => Ok(wrap(OrdPred::NotIn(vals))),
            }
        }
        ColumnPredicate::StartsWith(_) | ColumnPredicate::EndsWith(_) => {
            Err(ParquetError::InvalidInput(
                "StartsWith/EndsWith is only valid on string or binary columns".to_string(),
            ))
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// INT32 DATE -> Date64 binding (exact Euclidean day-ms rounding)

/// Converts a millisecond literal into an exact `i32` day if it is a multiple
/// of [`MS_PER_DAY`] within `i32::MIN..=i32::MAX`.
fn ms_to_exact_day(ms: i128) -> Option<i32> {
    if ms.rem_euclid(MS_PER_DAY) != 0 {
        return None;
    }
    i32::try_from(ms.div_euclid(MS_PER_DAY)).ok()
}

fn bind_date64_from_days(
    predicate: &ColumnPredicate,
    null_allowed: bool,
) -> Result<TypedPredicate> {
    let day_min = i128::from(i32::MIN);
    let day_max = i128::from(i32::MAX);

    match predicate {
        ColumnPredicate::Eq(s) => {
            let ms = scalar_as_i128(s)?;
            match ms_to_exact_day(ms) {
                Some(d) => Ok(TypedPredicate::Date64FromDays(OrdPred::Eq(d))),
                None => Ok(null_fold_empty(null_allowed)),
            }
        }
        ColumnPredicate::NotEq(s) => {
            let ms = scalar_as_i128(s)?;
            match ms_to_exact_day(ms) {
                Some(d) => Ok(TypedPredicate::Date64FromDays(OrdPred::NotEq(d))),
                None => Ok(null_fold_non_null_tautology(null_allowed)),
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            // Smallest integer day `d` with `d * MS_PER_DAY >= ms` (or `> ms`).
            let lo = match lower {
                None => day_min,
                Some((s, true)) => {
                    let ms = scalar_as_i128(s)?;
                    let q = ms.div_euclid(MS_PER_DAY);
                    let r = ms.rem_euclid(MS_PER_DAY);
                    let ceil_day = if r == 0 { q } else { q + 1 };
                    ceil_day.max(day_min)
                }
                Some((s, false)) => {
                    let ms = scalar_as_i128(s)?;
                    let strict_day = ms.div_euclid(MS_PER_DAY) + 1;
                    strict_day.max(day_min)
                }
            };
            // Largest integer day `d` with `d * MS_PER_DAY <= ms` (or `< ms`).
            let hi = match upper {
                None => day_max,
                Some((s, true)) => {
                    let ms = scalar_as_i128(s)?;
                    ms.div_euclid(MS_PER_DAY).min(day_max)
                }
                Some((s, false)) => {
                    let ms = scalar_as_i128(s)?;
                    let q = ms.div_euclid(MS_PER_DAY);
                    let r = ms.rem_euclid(MS_PER_DAY);
                    let strict_day = if r == 0 { q - 1 } else { q };
                    strict_day.min(day_max)
                }
            };
            if lo > hi {
                Ok(null_fold_empty(null_allowed))
            } else if lo == day_min && hi == day_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if lo == hi {
                Ok(TypedPredicate::Date64FromDays(OrdPred::Eq(lo as i32)))
            } else {
                Ok(TypedPredicate::Date64FromDays(OrdPred::Range {
                    lower: (lo > day_min).then_some(lo as i32),
                    upper: (hi < day_max).then_some(hi as i32),
                }))
            }
        }
        ColumnPredicate::In(vs) => {
            let mut days = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let Some(d) = ms_to_exact_day(scalar_as_i128(s)?) {
                    days.push(d);
                }
            }
            days.sort_unstable();
            days.dedup();
            match days.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [single] => Ok(TypedPredicate::Date64FromDays(OrdPred::Eq(*single))),
                _ => Ok(TypedPredicate::Date64FromDays(OrdPred::In(days))),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut days = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let Some(d) = ms_to_exact_day(scalar_as_i128(s)?) {
                    days.push(d);
                }
            }
            days.sort_unstable();
            days.dedup();
            match days.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [single] => Ok(TypedPredicate::Date64FromDays(OrdPred::NotEq(*single))),
                _ => Ok(TypedPredicate::Date64FromDays(OrdPred::NotIn(days))),
            }
        }
        ColumnPredicate::StartsWith(_) | ColumnPredicate::EndsWith(_) => {
            Err(ParquetError::InvalidInput(
                "StartsWith/EndsWith is only valid on string or binary columns".to_string(),
            ))
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Float16 / Float32 / Float64 binding (SQL float semantics, exact f16/f32 rounding)

fn scalar_as_f64(s: &ScalarValue) -> Result<f64> {
    match s {
        ScalarValue::Float32(v) => Ok(f64::from(*v)),
        ScalarValue::Float64(v) => Ok(*v),
        ScalarValue::Bytes(b) if b.len() == 2 => Ok(F16::from_le_bytes([b[0], b[1]]).to_f64()),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare floating-point column against scalar {other:?}"
        ))),
    }
}

#[inline]
fn canonical_zero_f16(v: F16) -> F16 {
    if v == F16::ZERO { F16::ZERO } else { v }
}

#[inline]
fn canonical_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canonical_zero_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Smallest `f16` strictly greater than non-NaN `v` (where `-0.0` and `+0.0`
/// are equivalent and step to the smallest positive subnormal `0x0001`).
fn next_f16_up(v: F16) -> Option<F16> {
    if v == F16::INFINITY {
        return None;
    }
    if v == F16::ZERO {
        return Some(F16::from_bits(0x0001));
    }
    let bits = v.to_bits();
    if bits & 0x8000 == 0 {
        Some(F16::from_bits(bits + 1))
    } else {
        let next = bits - 1;
        if next == 0x8000 {
            Some(F16::ZERO)
        } else {
            Some(F16::from_bits(next))
        }
    }
}

/// Largest `f16` strictly less than non-NaN `v` (where `-0.0` and `+0.0` are
/// equivalent and step to the largest negative subnormal `0x8001`).
fn next_f16_down(v: F16) -> Option<F16> {
    if v == F16::NEG_INFINITY {
        return None;
    }
    if v == F16::ZERO {
        return Some(F16::from_bits(0x8001));
    }
    let bits = v.to_bits();
    if bits & 0x8000 == 0 {
        Some(F16::from_bits(bits - 1))
    } else {
        Some(F16::from_bits(bits + 1))
    }
}

/// Exact `f16` representation of non-NaN `x`, or `None` if `x` is not exactly
/// representable in IEEE 754 binary16.
fn exact_f16(x: f64) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    (c.to_f64() == x).then(|| canonical_zero_f16(c))
}

/// Smallest `f16` satisfying `v >= x` (when `inclusive`) or `v > x` (when
/// `!inclusive`) for non-NaN `x`; `None` if no `f16` satisfies the bound.
fn ceil_f16_bound(x: f64, inclusive: bool) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    let cf = c.to_f64();
    if cf == x {
        if inclusive {
            Some(canonical_zero_f16(c))
        } else {
            next_f16_up(c)
        }
    } else if cf > x {
        Some(canonical_zero_f16(c))
    } else {
        next_f16_up(c)
    }
}

/// Largest `f16` satisfying `v <= x` (when `inclusive`) or `v < x` (when
/// `!inclusive`) for non-NaN `x`; `None` if no `f16` satisfies the bound.
fn floor_f16_bound(x: f64, inclusive: bool) -> Option<F16> {
    debug_assert!(!x.is_nan());
    let c = F16::from_f64(x);
    let cf = c.to_f64();
    if cf == x {
        if inclusive {
            Some(canonical_zero_f16(c))
        } else {
            next_f16_down(c)
        }
    } else if cf < x {
        Some(canonical_zero_f16(c))
    } else {
        next_f16_down(c)
    }
}

fn bind_float16(predicate: &ColumnPredicate, null_allowed: bool) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_empty(null_allowed));
            }
            match exact_f16(x) {
                Some(v) => Ok(TypedPredicate::Float16(FloatPred::Eq(v))),
                None => Ok(null_fold_empty(null_allowed)),
            }
        }
        ColumnPredicate::NotEq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            match exact_f16(x) {
                Some(v) => Ok(TypedPredicate::Float16(FloatPred::NotEq(v))),
                None => Ok(null_fold_non_null_tautology(null_allowed)),
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?;
            let upper_bound = upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?;
            let lo = match lower_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = ceil_f16_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            let hi = match upper_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = floor_f16_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            if let (Some(l), Some(h)) = (lo, hi) {
                if l > h {
                    return Ok(null_fold_empty(null_allowed));
                }
                if l == h {
                    return Ok(TypedPredicate::Float16(FloatPred::Eq(l)));
                }
            }
            // Note: even `[-inf, +inf]` MUST remain a `Range`, because `NaN`
            // fails `Range` in SQL semantics.
            Ok(TypedPredicate::Float16(FloatPred::Range {
                lower: lo.filter(|&v| v > F16::NEG_INFINITY).map(|v| (v, true)),
                upper: hi.filter(|&v| v < F16::INFINITY).map(|v| (v, true)),
            }))
        }
        ColumnPredicate::In(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan()
                    && let Some(v) = exact_f16(x)
                {
                    vals.push(v);
                }
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [single] => Ok(TypedPredicate::Float16(FloatPred::Eq(*single))),
                _ => Ok(TypedPredicate::Float16(FloatPred::In(vals))),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan()
                    && let Some(v) = exact_f16(x)
                {
                    vals.push(v);
                }
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [single] => Ok(TypedPredicate::Float16(FloatPred::NotEq(*single))),
                _ => Ok(TypedPredicate::Float16(FloatPred::NotIn(vals))),
            }
        }
        ColumnPredicate::StartsWith(_) | ColumnPredicate::EndsWith(_) => {
            Err(ParquetError::InvalidInput(
                "StartsWith/EndsWith is only valid on string or binary columns".to_string(),
            ))
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

fn exact_f32(x: f64) -> Option<f32> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    (f64::from(c) == x).then(|| canonical_zero_f32(c))
}

/// Smallest `f32` bound `(bound, inclusive)` equivalent to `v >= x` / `v > x`.
fn lower_f32_bound(x: f64, inclusive: bool) -> Option<(f32, bool)> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    let cf = f64::from(c);
    if cf == x {
        if !inclusive && c == f32::INFINITY {
            return None;
        }
        Some((canonical_zero_f32(c), inclusive))
    } else if cf > x {
        Some((canonical_zero_f32(c), true))
    } else {
        // `c` rounded down below `x`: smallest `f32` above `x` is `next_up(c)`
        // (treating `-0.0` and `+0.0` as identical `0.0`).
        let base = canonical_zero_f32(c);
        if base == f32::INFINITY {
            None
        } else {
            Some((canonical_zero_f32(base.next_up()), true))
        }
    }
}

/// Largest `f32` bound `(bound, inclusive)` equivalent to `v <= x` / `v < x`.
fn upper_f32_bound(x: f64, inclusive: bool) -> Option<(f32, bool)> {
    debug_assert!(!x.is_nan());
    let c = x as f32;
    let cf = f64::from(c);
    if cf == x {
        if !inclusive && c == f32::NEG_INFINITY {
            return None;
        }
        Some((canonical_zero_f32(c), inclusive))
    } else if cf < x {
        Some((canonical_zero_f32(c), true))
    } else {
        let base = canonical_zero_f32(c);
        if base == f32::NEG_INFINITY {
            None
        } else {
            Some((canonical_zero_f32(base.next_down()), true))
        }
    }
}

fn bind_float32(predicate: &ColumnPredicate, null_allowed: bool) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_empty(null_allowed));
            }
            match exact_f32(x) {
                Some(v) => Ok(TypedPredicate::Float32(FloatPred::Eq(v))),
                None => Ok(null_fold_empty(null_allowed)),
            }
        }
        ColumnPredicate::NotEq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            match exact_f32(x) {
                Some(v) => Ok(TypedPredicate::Float32(FloatPred::NotEq(v))),
                None => Ok(null_fold_non_null_tautology(null_allowed)),
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?;
            let upper_bound = upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?;
            let lo = match lower_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = lower_f32_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            let hi = match upper_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    let Some(bound) = upper_f32_bound(x, inc) else {
                        return Ok(null_fold_empty(null_allowed));
                    };
                    Some(bound)
                }
            };
            if let (Some((l, l_inc)), Some((h, h_inc))) = (lo, hi) {
                if l > h || (l == h && (!l_inc || !h_inc)) {
                    return Ok(null_fold_empty(null_allowed));
                }
                if l == h {
                    return Ok(TypedPredicate::Float32(FloatPred::Eq(l)));
                }
            }
            Ok(TypedPredicate::Float32(FloatPred::Range {
                lower: lo.filter(|&(v, inc)| !(v == f32::NEG_INFINITY && inc)),
                upper: hi.filter(|&(v, inc)| !(v == f32::INFINITY && inc)),
            }))
        }
        ColumnPredicate::In(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan()
                    && let Some(v) = exact_f32(x)
                {
                    vals.push(v);
                }
            }
            vals.sort_by(f32::total_cmp);
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [single] => Ok(TypedPredicate::Float32(FloatPred::Eq(*single))),
                _ => Ok(TypedPredicate::Float32(FloatPred::In(vals))),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan()
                    && let Some(v) = exact_f32(x)
                {
                    vals.push(v);
                }
            }
            vals.sort_by(f32::total_cmp);
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [single] => Ok(TypedPredicate::Float32(FloatPred::NotEq(*single))),
                _ => Ok(TypedPredicate::Float32(FloatPred::NotIn(vals))),
            }
        }
        ColumnPredicate::StartsWith(_) | ColumnPredicate::EndsWith(_) => {
            Err(ParquetError::InvalidInput(
                "StartsWith/EndsWith is only valid on string or binary columns".to_string(),
            ))
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

fn bind_float64(predicate: &ColumnPredicate, null_allowed: bool) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPredicate::Float64(FloatPred::Eq(canonical_zero_f64(
                    x,
                ))))
            }
        }
        ColumnPredicate::NotEq(s) => {
            let x = scalar_as_f64(s)?;
            if x.is_nan() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else {
                Ok(TypedPredicate::Float64(FloatPred::NotEq(
                    canonical_zero_f64(x),
                )))
            }
        }
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?;
            let upper_bound = upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?;
            let lo = match lower_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() || (!inc && x == f64::INFINITY) {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    Some((canonical_zero_f64(x), inc))
                }
            };
            let hi = match upper_bound {
                None => None,
                Some((x, inc)) => {
                    if x.is_nan() || (!inc && x == f64::NEG_INFINITY) {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    Some((canonical_zero_f64(x), inc))
                }
            };
            if let (Some((l, l_inc)), Some((h, h_inc))) = (lo, hi) {
                if l > h || (l == h && (!l_inc || !h_inc)) {
                    return Ok(null_fold_empty(null_allowed));
                }
                if l == h {
                    return Ok(TypedPredicate::Float64(FloatPred::Eq(l)));
                }
            }
            Ok(TypedPredicate::Float64(FloatPred::Range {
                lower: lo.filter(|&(v, inc)| !(v == f64::NEG_INFINITY && inc)),
                upper: hi.filter(|&(v, inc)| !(v == f64::INFINITY && inc)),
            }))
        }
        ColumnPredicate::In(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan() {
                    vals.push(canonical_zero_f64(x));
                }
            }
            vals.sort_by(f64::total_cmp);
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [single] => Ok(TypedPredicate::Float64(FloatPred::Eq(*single))),
                _ => Ok(TypedPredicate::Float64(FloatPred::In(vals))),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let x = scalar_as_f64(s)?;
                if !x.is_nan() {
                    vals.push(canonical_zero_f64(x));
                }
            }
            vals.sort_by(f64::total_cmp);
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [single] => Ok(TypedPredicate::Float64(FloatPred::NotEq(*single))),
                _ => Ok(TypedPredicate::Float64(FloatPred::NotIn(vals))),
            }
        }
        ColumnPredicate::StartsWith(_) | ColumnPredicate::EndsWith(_) => {
            Err(ParquetError::InvalidInput(
                "StartsWith/EndsWith is only valid on string or binary columns".to_string(),
            ))
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Decimal32 / 64 / 128 / 256 binding (Int32/64/128 + signed BE Bytes, b"" == 0)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecimalScalar {
    BelowMin,
    InRange(i256),
    AboveMax,
}

/// Decodes a signed two's-complement big-endian byte slice; an empty slice
/// represents `0`.
fn parse_be_signed_decimal(bytes: &[u8]) -> DecimalScalar {
    if bytes.is_empty() {
        return DecimalScalar::InRange(i256::ZERO);
    }
    let negative = (bytes[0] & 0x80) != 0;
    let pad = if negative { 0xFF } else { 0x00 };
    let mut start = 0;
    while start + 1 < bytes.len()
        && bytes[start] == pad
        && ((bytes[start + 1] & 0x80) != 0) == negative
    {
        start += 1;
    }
    let trimmed = &bytes[start..];
    if trimmed.len() > 32 {
        return if negative {
            DecimalScalar::BelowMin
        } else {
            DecimalScalar::AboveMax
        };
    }
    let mut buf = [pad; 32];
    buf[32 - trimmed.len()..].copy_from_slice(trimmed);
    DecimalScalar::InRange(i256::from_be_bytes(buf))
}

fn scalar_as_decimal(s: &ScalarValue) -> Result<DecimalScalar> {
    match s {
        ScalarValue::Int32(v) => Ok(DecimalScalar::InRange(i256::from_i128(i128::from(*v)))),
        ScalarValue::Int64(v) => Ok(DecimalScalar::InRange(i256::from_i128(i128::from(*v)))),
        ScalarValue::Int128(v) => Ok(DecimalScalar::InRange(i256::from_i128(*v))),
        ScalarValue::Bytes(b) => Ok(parse_be_signed_decimal(b)),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare Decimal column against scalar {other:?}"
        ))),
    }
}

fn bind_decimal_domain<T: Ord + Copy>(
    predicate: &ColumnPredicate,
    null_allowed: bool,
    dom_min: i256,
    dom_max: i256,
    cast: fn(i256) -> T,
    wrap: fn(OrdPred<T>) -> TypedPredicate,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => match scalar_as_decimal(s)? {
            DecimalScalar::InRange(v) if v >= dom_min && v <= dom_max => {
                Ok(wrap(OrdPred::Eq(cast(v))))
            }
            _ => Ok(null_fold_empty(null_allowed)),
        },
        ColumnPredicate::NotEq(s) => match scalar_as_decimal(s)? {
            DecimalScalar::InRange(v) if v >= dom_min && v <= dom_max => {
                Ok(wrap(OrdPred::NotEq(cast(v))))
            }
            _ => Ok(null_fold_non_null_tautology(null_allowed)),
        },
        ColumnPredicate::Range { lower, upper } => {
            let lower_bound = lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_decimal(s)?, *inc)))
                .transpose()?;
            let upper_bound = upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_decimal(s)?, *inc)))
                .transpose()?;
            let lo = match lower_bound {
                None => dom_min,
                Some((scalar, inc)) => match scalar {
                    DecimalScalar::BelowMin => dom_min,
                    DecimalScalar::AboveMax => return Ok(null_fold_empty(null_allowed)),
                    DecimalScalar::InRange(v) => {
                        if inc {
                            if v > dom_max {
                                return Ok(null_fold_empty(null_allowed));
                            }
                            v.max(dom_min)
                        } else {
                            if v >= dom_max {
                                return Ok(null_fold_empty(null_allowed));
                            }
                            v.checked_add(i256::ONE).unwrap_or(i256::MAX).max(dom_min)
                        }
                    }
                },
            };
            let hi = match upper_bound {
                None => dom_max,
                Some((scalar, inc)) => match scalar {
                    DecimalScalar::AboveMax => dom_max,
                    DecimalScalar::BelowMin => return Ok(null_fold_empty(null_allowed)),
                    DecimalScalar::InRange(v) => {
                        if inc {
                            if v < dom_min {
                                return Ok(null_fold_empty(null_allowed));
                            }
                            v.min(dom_max)
                        } else {
                            if v <= dom_min {
                                return Ok(null_fold_empty(null_allowed));
                            }
                            v.checked_sub(i256::ONE).unwrap_or(i256::MIN).min(dom_max)
                        }
                    }
                },
            };
            if lo > hi {
                Ok(null_fold_empty(null_allowed))
            } else if lo == dom_min && hi == dom_max {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if lo == hi {
                Ok(wrap(OrdPred::Eq(cast(lo))))
            } else {
                Ok(wrap(OrdPred::Range {
                    lower: (lo > dom_min).then(|| cast(lo)),
                    upper: (hi < dom_max).then(|| cast(hi)),
                }))
            }
        }
        ColumnPredicate::In(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let DecimalScalar::InRange(v) = scalar_as_decimal(s)?
                    && v >= dom_min
                    && v <= dom_max
                {
                    vals.push(cast(v));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [single] => Ok(wrap(OrdPred::Eq(*single))),
                _ => Ok(wrap(OrdPred::In(vals))),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                if let DecimalScalar::InRange(v) = scalar_as_decimal(s)?
                    && v >= dom_min
                    && v <= dom_max
                {
                    vals.push(cast(v));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [single] => Ok(wrap(OrdPred::NotEq(*single))),
                _ => Ok(wrap(OrdPred::NotIn(vals))),
            }
        }
        ColumnPredicate::StartsWith(_) | ColumnPredicate::EndsWith(_) => {
            Err(ParquetError::InvalidInput(
                "StartsWith/EndsWith is only valid on string or binary columns".to_string(),
            ))
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Bytes / Utf8 / View / FixedSizeBinary binding

fn scalar_as_bytes(s: &ScalarValue) -> Result<Bytes> {
    match s {
        ScalarValue::Bytes(b) => Ok(b.clone()),
        other => Err(ParquetError::InvalidInput(format!(
            "Cannot compare string/binary column against scalar {other:?}"
        ))),
    }
}

fn bind_bytes(
    predicate: &ColumnPredicate,
    null_allowed: bool,
    fixed_width: Option<usize>,
) -> Result<TypedPredicate> {
    match predicate {
        ColumnPredicate::Eq(s) => {
            let b = scalar_as_bytes(s)?;
            if fixed_width.is_some_and(|w| b.len() != w) {
                return Ok(null_fold_empty(null_allowed));
            }
            Ok(TypedPredicate::Bytes(BytesPred::Eq(b)))
        }
        ColumnPredicate::NotEq(s) => {
            let b = scalar_as_bytes(s)?;
            if fixed_width.is_some_and(|w| b.len() != w) {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            Ok(TypedPredicate::Bytes(BytesPred::NotEq(b)))
        }
        ColumnPredicate::Range { lower, upper } => {
            let lo = lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_bytes(s)?, *inc)))
                .transpose()?;
            let hi = upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_bytes(s)?, *inc)))
                .transpose()?;
            // `< b""` is always empty for unsigned byte slices.
            if let Some((ref h, false)) = hi
                && h.is_empty()
            {
                return Ok(null_fold_empty(null_allowed));
            }
            if let (Some((l, l_inc)), Some((h, h_inc))) = (&lo, &hi) {
                match l.as_ref().cmp(h.as_ref()) {
                    Ordering::Greater => return Ok(null_fold_empty(null_allowed)),
                    Ordering::Equal if !l_inc || !h_inc => {
                        return Ok(null_fold_empty(null_allowed));
                    }
                    Ordering::Equal => {
                        if fixed_width.is_some_and(|w| l.len() != w) {
                            return Ok(null_fold_empty(null_allowed));
                        }
                        return Ok(TypedPredicate::Bytes(BytesPred::Eq(l.clone())));
                    }
                    Ordering::Less => {}
                }
            }
            let lo = lo.filter(|(b, inc)| !(b.is_empty() && *inc));
            if lo.is_none() && hi.is_none() {
                return Ok(null_fold_non_null_tautology(null_allowed));
            }
            Ok(TypedPredicate::Bytes(BytesPred::Range {
                lower: lo,
                upper: hi,
            }))
        }
        ColumnPredicate::In(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let b = scalar_as_bytes(s)?;
                if fixed_width.is_none_or(|w| b.len() == w) {
                    vals.push(b);
                }
            }
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_empty(null_allowed)),
                [single] => Ok(TypedPredicate::Bytes(BytesPred::Eq(single.clone()))),
                _ => Ok(TypedPredicate::Bytes(BytesPred::In(vals))),
            }
        }
        ColumnPredicate::NotIn(vs) => {
            let mut vals = Vec::with_capacity(vs.len());
            for s in vs.iter() {
                let b = scalar_as_bytes(s)?;
                if fixed_width.is_none_or(|w| b.len() == w) {
                    vals.push(b);
                }
            }
            vals.sort_unstable();
            vals.dedup();
            match vals.as_slice() {
                [] => Ok(null_fold_non_null_tautology(null_allowed)),
                [single] => Ok(TypedPredicate::Bytes(BytesPred::NotEq(single.clone()))),
                _ => Ok(TypedPredicate::Bytes(BytesPred::NotIn(vals))),
            }
        }
        ColumnPredicate::StartsWith(prefix) => {
            if prefix.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| prefix.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPredicate::Bytes(BytesPred::StartsWith(prefix.clone())))
            }
        }
        ColumnPredicate::EndsWith(suffix) => {
            if suffix.is_empty() {
                Ok(null_fold_non_null_tautology(null_allowed))
            } else if fixed_width.is_some_and(|w| suffix.len() > w) {
                Ok(null_fold_empty(null_allowed))
            } else {
                Ok(TypedPredicate::Bytes(BytesPred::EndsWith(suffix.clone())))
            }
        }
        ColumnPredicate::IsNull | ColumnPredicate::IsNotNull => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Same-column discrete OrdPred intersection

enum OrdMerge<T> {
    Empty,
    Full,
    Pred(OrdPred<T>),
}

fn intersect_ord_pred<T: Ord + Copy>(
    a: &OrdPred<T>,
    b: &OrdPred<T>,
    dom_min: T,
    dom_max: T,
) -> Option<OrdMerge<T>> {
    match (a, b) {
        (OrdPred::Eq(x), OrdPred::Eq(y)) => {
            if x == y {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            } else {
                Some(OrdMerge::Empty)
            }
        }
        (OrdPred::Eq(x), OrdPred::NotEq(y)) | (OrdPred::NotEq(y), OrdPred::Eq(x)) => {
            if x == y {
                Some(OrdMerge::Empty)
            } else {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            }
        }
        (OrdPred::Eq(x), OrdPred::Range { lower, upper })
        | (OrdPred::Range { lower, upper }, OrdPred::Eq(x)) => {
            let lo_ok = lower.is_none_or(|l| *x >= l);
            let hi_ok = upper.is_none_or(|h| *x <= h);
            if lo_ok && hi_ok {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            } else {
                Some(OrdMerge::Empty)
            }
        }
        (OrdPred::Eq(x), OrdPred::In(set)) | (OrdPred::In(set), OrdPred::Eq(x)) => {
            if set.binary_search(x).is_ok() {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            } else {
                Some(OrdMerge::Empty)
            }
        }
        (OrdPred::Eq(x), OrdPred::NotIn(set)) | (OrdPred::NotIn(set), OrdPred::Eq(x)) => {
            if set.binary_search(x).is_ok() {
                Some(OrdMerge::Empty)
            } else {
                Some(OrdMerge::Pred(OrdPred::Eq(*x)))
            }
        }
        (
            OrdPred::Range {
                lower: la,
                upper: ua,
            },
            OrdPred::Range {
                lower: lb,
                upper: ub,
            },
        ) => {
            let lo = match (la, lb) {
                (Some(x), Some(y)) => (*x).max(*y),
                (Some(x), None) | (None, Some(x)) => *x,
                (None, None) => dom_min,
            };
            let hi = match (ua, ub) {
                (Some(x), Some(y)) => (*x).min(*y),
                (Some(x), None) | (None, Some(x)) => *x,
                (None, None) => dom_max,
            };
            if lo > hi {
                Some(OrdMerge::Empty)
            } else if lo == dom_min && hi == dom_max {
                Some(OrdMerge::Full)
            } else if lo == hi {
                Some(OrdMerge::Pred(OrdPred::Eq(lo)))
            } else {
                Some(OrdMerge::Pred(OrdPred::Range {
                    lower: (lo > dom_min).then_some(lo),
                    upper: (hi < dom_max).then_some(hi),
                }))
            }
        }
        (OrdPred::In(sa), OrdPred::In(sb)) => {
            let vals: Vec<T> = sa
                .iter()
                .copied()
                .filter(|x| sb.binary_search(x).is_ok())
                .collect();
            match vals.as_slice() {
                [] => Some(OrdMerge::Empty),
                [single] => Some(OrdMerge::Pred(OrdPred::Eq(*single))),
                _ => Some(OrdMerge::Pred(OrdPred::In(vals))),
            }
        }
        (OrdPred::In(set), OrdPred::Range { lower, upper })
        | (OrdPred::Range { lower, upper }, OrdPred::In(set)) => {
            let vals: Vec<T> = set
                .iter()
                .copied()
                .filter(|x| lower.is_none_or(|l| *x >= l) && upper.is_none_or(|h| *x <= h))
                .collect();
            match vals.as_slice() {
                [] => Some(OrdMerge::Empty),
                [single] => Some(OrdMerge::Pred(OrdPred::Eq(*single))),
                _ => Some(OrdMerge::Pred(OrdPred::In(vals))),
            }
        }
        _ => None,
    }
}
