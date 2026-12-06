//! Compilation, target resolution, `ScalarValue` domain binding,
//! NULL-aware constant folding, and pruning-capability analysis for
//! [`Filter`]s.
//!
//! Uses native schema and projection mapping, and the value
//! helpers of `crate::metadata::value_types` (never on the rest of `metadata`,
//! nor on `pruning`, `column`, `nested`, or `decoder`).

mod bind;
mod bind_float;
mod intersect;
mod target;

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_ir::column::Int256;
use par1_ir::schema::{DataType, LossyTarget};

use super::pattern::{CompiledContains, CompiledLike};
use super::{
    ColumnPredicate, DynamicColumnFilter, Filter, FilterOrder, IrBatchEvaluator, IrColumnEvaluator,
};
use crate::schema::SchemaMapping;
use crate::settings::{ResolvedProjection, resolve_projection};

// The filter code names `F16` through this module.
pub(crate) use crate::metadata::value_types::F16;
#[cfg(test)]
pub(crate) use target::find_struct_leaf;
pub(crate) use target::{compile_column_predicate, resolve_target};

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
    /// Resolved native schema mapping and assembly trees.
    pub(crate) mapping: &'a SchemaMapping,
    /// `true` when `SchemaOptions::utf8_mode == Utf8Mode::Replace`.
    pub(crate) utf8_replace: bool,
}

/// Resolved target of a single-column filter (`max_rep_level == 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedTarget {
    /// Parquet leaf column index.
    pub(crate) leaf: usize,
    /// Decoded type of this leaf (may be `Dictionary(K, V)`).
    pub(crate) data_type: DataType,
    /// Lossy target conversion marker from `ParquetField::lossy()`, if any.
    pub(crate) lossy: Option<LossyTarget>,
}

impl ResolvedTarget {
    /// The underlying value `DataType`, unwrapping any `Dictionary(K, V)`
    /// wrapper to `V`.
    #[inline]
    pub(crate) fn value_type(&self) -> &DataType {
        unwrap_dictionary_value(&self.data_type)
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
    /// Optional inclusive physical `INT32` domain `[lo, hi]` required on a
    /// row group or page's trusted `(min, max)` statistics before pruning is
    /// sound (used for `INT32 -> Int8/Int16/UInt8/UInt16` narrowing targets so
    /// out-of-range wrapping values never cause false exclusions).
    pub(crate) domain_guard: Option<(i32, i32)>,
}

impl PruningCapabilities {
    /// All value-based pruning disabled (NULL-only pruning may still apply).
    pub(crate) const NONE: Self = Self {
        can_prune_stats_order: false,
        can_prune_stats_eq: false,
        can_prune_bloom: false,
        domain_guard: None,
    };

    /// Intersects two capability sets conservatively.
    pub(crate) const fn intersect(self, other: Self) -> Self {
        let domain_guard = match (self.domain_guard, other.domain_guard) {
            (Some((a0, a1)), Some((b0, b1))) => {
                let lo = if a0 > b0 { a0 } else { b0 };
                let hi = if a1 < b1 { a1 } else { b1 };
                Some((lo, hi))
            }
            (Some(g), None) | (None, Some(g)) => Some(g),
            (None, None) => None,
        };
        Self {
            can_prune_stats_order: self.can_prune_stats_order && other.can_prune_stats_order,
            can_prune_stats_eq: self.can_prune_stats_eq && other.can_prune_stats_eq,
            can_prune_bloom: self.can_prune_bloom && other.can_prune_bloom,
            domain_guard,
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

impl<T> OrdPred<T> {
    /// `x IN values`, or `x NOT IN values` when `negated`, of sorted and
    /// deduplicated `values`: an `Eq` or `NotEq` of one value, and `None` of
    /// no value (see [`null_fold_no_points`]).
    pub(super) fn of_set(mut values: Vec<T>, negated: bool) -> Option<Self> {
        Some(match (values.len(), negated) {
            (0, _) => return None,
            (1, false) => Self::Eq(values.pop()?),
            (1, true) => Self::NotEq(values.pop()?),
            (_, false) => Self::In(values),
            (_, true) => Self::NotIn(values),
        })
    }

    /// The values an `Eq` or `In` predicate accepts; `None` for the others.
    pub(crate) fn points(&self) -> Option<&[T]> {
        match self {
            Self::Eq(value) => Some(std::slice::from_ref(value)),
            Self::In(set) => Some(set),
            _ => None,
        }
    }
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

impl<T> FloatPred<T> {
    /// `x IN values`, or `x NOT IN values` when `negated`, of sorted and
    /// deduplicated `values`: an `Eq` or `NotEq` of one value, and `None` of
    /// no value (see [`null_fold_no_points`]).
    pub(super) fn of_set(mut values: Vec<T>, negated: bool) -> Option<Self> {
        Some(match (values.len(), negated) {
            (0, _) => return None,
            (1, false) => Self::Eq(values.pop()?),
            (1, true) => Self::NotEq(values.pop()?),
            (_, false) => Self::In(values),
            (_, true) => Self::NotIn(values),
        })
    }

    /// The values an `Eq` or `In` predicate accepts; `None` for the others.
    pub(crate) fn points(&self) -> Option<&[T]> {
        match self {
            Self::Eq(value) => Some(std::slice::from_ref(value)),
            Self::In(set) => Some(set),
            _ => None,
        }
    }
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
    /// `x` contains `needle` (non-empty needle).
    Contains(CompiledContains),
    /// `x` does not contain `needle` (non-empty needle).
    NotContains(CompiledContains),
    /// General SQL `LIKE` / `NOT LIKE` pattern that did not fold to an exact,
    /// prefix, suffix, or substring predicate.
    Like(Arc<CompiledLike>),
}

impl BytesPred {
    /// [`OrdPred::of_set`] of byte strings.
    pub(super) fn of_set(mut values: Vec<Bytes>, negated: bool) -> Option<Self> {
        Some(match (values.len(), negated) {
            (0, _) => return None,
            (1, false) => Self::Eq(values.pop()?),
            (1, true) => Self::NotEq(values.pop()?),
            (_, false) => Self::In(values),
            (_, true) => Self::NotIn(values),
        })
    }

    /// The values an `Eq` or `In` predicate accepts; `None` for the others.
    pub(crate) fn points(&self) -> Option<&[Bytes]> {
        match self {
            Self::Eq(value) => Some(std::slice::from_ref(value)),
            Self::In(set) => Some(set),
            _ => None,
        }
    }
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
    /// `INT32 DATE` read as `Date64`: bounds are stored in exact physical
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
    Decimal256(OrdPred<Int256>),
    /// Unsigned byte-order predicate (`Utf8*`, `Binary*`, `FixedSizeBinary`, `Interval(DayTime)`).
    Bytes(BytesPred),
}

impl TypedPredicate {
    /// The number of values an `Eq` (one) or `In` predicate accepts; `None`
    /// for any other predicate.
    pub(crate) fn point_count(&self) -> Option<usize> {
        fn len<T>(points: Option<&[T]>) -> Option<usize> {
            points.map(<[T]>::len)
        }
        match self {
            Self::AlwaysTrue | Self::AlwaysFalse | Self::IsNull | Self::IsNotNull => None,
            Self::Bool(p) => len(p.points()),
            Self::Int8(p) => len(p.points()),
            Self::Int16(p) => len(p.points()),
            Self::Int32(p) | Self::Date64FromDays(p) | Self::Decimal32(p) => len(p.points()),
            Self::Int64(p) | Self::Decimal64(p) => len(p.points()),
            Self::UInt8(p) => len(p.points()),
            Self::UInt16(p) => len(p.points()),
            Self::UInt32(p) => len(p.points()),
            Self::UInt64(p) => len(p.points()),
            Self::Float16(p) => len(p.points()),
            Self::Float32(p) => len(p.points()),
            Self::Float64(p) => len(p.points()),
            Self::Decimal128(p) => len(p.points()),
            Self::Decimal256(p) => len(p.points()),
            Self::Bytes(p) => len(p.points()),
        }
    }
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
        evaluator: Arc<dyn IrColumnEvaluator>,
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
        evaluator: Arc<dyn IrBatchEvaluator>,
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

    /// The predicate a [`Self::DynamicColumn`] filter has now, compiled, for
    /// pruning. `None` for any other filter, for a source without a predicate
    /// yet, and for a predicate that does not compile: pruning then keeps
    /// everything, and evaluating the rows reports the error.
    pub(crate) fn dynamic_snapshot(&self) -> Option<CompiledColumnPredicate> {
        let Self::DynamicColumn { source, .. } = self else {
            return None;
        };
        self.compile_dynamic_snapshot(source.current().as_ref())
            .ok()
            .flatten()
    }

    /// Whether `skip`, indexed by [`Self::id`], marks this filter as already
    /// proven to match every row.
    pub(crate) fn is_skipped(&self, skip: &[bool]) -> bool {
        skip.get(self.id()).copied().unwrap_or(false)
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
    /// The static column predicates with those of the same leaf merged; see
    /// [`Self::pruning_column_predicates`].
    merged_static: Vec<CompiledColumnPredicate>,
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
                    compiled.push(CompiledFilter::Column { id, compiled: pred });
                }
                Filter::ColumnEval { target, evaluator } => {
                    let target = resolve_target(ctx, target)?;
                    compiled.push(CompiledFilter::ColumnEval {
                        id,
                        target,
                        evaluator: Arc::clone(evaluator),
                    });
                }
                Filter::DynamicColumn { target, source } => {
                    let resolved = resolve_target(ctx, target)?;
                    let descriptor = Arc::clone(&ctx.parquet_schema.columns()[resolved.leaf]);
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
                    let projection = resolve_projection(ctx.mapping, projection)?;
                    compiled.push(CompiledFilter::Batch {
                        id,
                        projection,
                        evaluator: Arc::clone(evaluator),
                    });
                }
            }
        }

        // Merging the static predicates of a leaf also finds those that
        // contradict each other; `compiled` keeps the caller's order.
        let merged_static = merge_static(&compiled, &[]);
        let statically_false = statically_false
            || merged_static
                .iter()
                .any(|p| matches!(p.predicate, TypedPredicate::AlwaysFalse));

        Ok(Self {
            filters: compiled,
            order,
            merged_static,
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

    /// Whether static column predicates already prove no row can pass.
    #[inline]
    pub(crate) fn is_statically_false(&self) -> bool {
        self.statically_false
    }

    /// Returns static single-column predicates with same-leaf predicates
    /// opportunistically merged for pruning (e.g. `IsNull AND Eq(7, true)` ->
    /// `IsNull`, `x >= 10 AND x <= 20` -> `Range [10, 20]`).
    #[inline]
    pub(crate) fn pruning_column_predicates(&self) -> &[CompiledColumnPredicate] {
        &self.merged_static
    }

    /// [`Self::pruning_column_predicates`] of the filters that `skip` (indexed
    /// by [`CompiledFilter::id`]) does not mark: a filter already proven to
    /// match every row of a row group must not tighten the others there.
    pub(crate) fn merged_static(&self, skip: &[bool]) -> Vec<CompiledColumnPredicate> {
        merge_static(&self.filters, skip)
    }

    /// The compiled predicates that the dynamic filters not marked in `skip`
    /// have now; see [`CompiledFilter::dynamic_snapshot`].
    pub(crate) fn dynamic_snapshots(
        &self,
        skip: &[bool],
    ) -> impl Iterator<Item = CompiledColumnPredicate> {
        self.filters
            .iter()
            .filter(move |cf| !cf.is_skipped(skip))
            .filter_map(CompiledFilter::dynamic_snapshot)
    }
}

/// The static column predicates of `filters` that `skip` does not mark, in
/// registration order, each merged into an earlier one of the same leaf when
/// [`CompiledColumnPredicate::intersect`] can express the conjunction.
fn merge_static(filters: &[CompiledFilter], skip: &[bool]) -> Vec<CompiledColumnPredicate> {
    let mut out: Vec<CompiledColumnPredicate> = Vec::new();
    for cf in filters {
        let CompiledFilter::Column { compiled: pred, .. } = cf else {
            continue;
        };
        if cf.is_skipped(skip) {
            continue;
        }
        let merged = out.iter_mut().any(|existing| {
            existing.target.leaf == pred.target.leaf
                && existing
                    .intersect(pred)
                    .map(|combined| *existing = combined)
                    .is_some()
        });
        if !merged {
            out.push(pred.clone());
        }
    }
    out
}
