//! Filter compilation: target resolution, `ScalarValue` domain binding,
//! NULL-aware constant folding, and pruning-capability ([`PruneCaps`]) analysis.
//!
//! Lowers caller-supplied [`Filter`]s into [`FilterPlan`] / [`FilterProg`]
//! using native schema mapping and `crate::metadata::value_types` (with zero
//! dependencies on `pruning`, `page`, `value`, `flat`, `nested`, or `decoder`).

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
use super::{BatchFilter, ColumnFilter, ColumnPred, DynamicFilter, Filter, FilterOrder};
use crate::schema::SchemaMapping;
use crate::settings::{ResolvedProjection, resolve_projection};

// The filter code names `F16` through this module.
pub(crate) use crate::metadata::value_types::F16;
#[cfg(test)]
pub(crate) use target::find_struct_leaf;
pub(crate) use target::{compile_pred, resolve_target};

/// Milliseconds per day for `INT32 DATE -> Date64` scaling.
pub(crate) const MS_PER_DAY: i128 = 86_400_000;
/// Milliseconds per day as `i64`.
pub(crate) const MS_PER_DAY_I64: i64 = 86_400_000;

/// Schema inputs passed to filter compilation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompileCtl<'a> {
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

/// Explicit metadata-pruning eligibility flags computed at compile time.
///
/// Downstream pruning tiers (`pruning/{stats,page_index,bloom}`) obey these
/// flags. NULL-only pruning (`IsNull`/`IsNotNull` via `null_count`) remains
/// sound even when all value-based flags are `false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PruneCaps {
    /// Whether order-based statistics / page-index pruning (`Range`,
    /// `StartsWith`, and `min`/`max` ordering) is sound.
    pub(crate) stats_order: bool,
    /// Whether equality-based statistics / page-index pruning (`Eq`, `NotEq`,
    /// `In`, `NotIn` via `min`/`max` bounds) is sound.
    pub(crate) stats_eq: bool,
    /// Whether bloom filter (`Sbbf`) probing is sound for this predicate.
    pub(crate) bloom: bool,
    /// Optional inclusive physical `INT32` domain `[lo, hi]` required on a
    /// row group or page's trusted `(min, max)` statistics before pruning is
    /// sound (used for `INT32 -> Int8/Int16/UInt8/UInt16` narrowing targets so
    /// out-of-range wrapping values never cause false exclusions).
    pub(crate) domain_guard: Option<(i32, i32)>,
}

impl PruneCaps {
    /// All value-based pruning disabled (NULL-only pruning may still apply).
    pub(crate) const NONE: Self = Self {
        stats_order: false,
        stats_eq: false,
        bloom: false,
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
            stats_order: self.stats_order && other.stats_order,
            stats_eq: self.stats_eq && other.stats_eq,
            bloom: self.bloom && other.bloom,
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

    /// Maps every stored value with `f`, preserving the predicate shape.
    #[inline(never)]
    pub(super) fn map<B>(&self, f: fn(T) -> B) -> OrdPred<B>
    where
        T: Copy,
    {
        let map_vec = |vs: &[T]| {
            let mut out = Vec::with_capacity(vs.len());
            for &v in vs {
                out.push(f(v));
            }
            out
        };
        match self {
            Self::Eq(v) => OrdPred::Eq(f(*v)),
            Self::NotEq(v) => OrdPred::NotEq(f(*v)),
            Self::Range { lower, upper } => OrdPred::Range {
                lower: lower.map(f),
                upper: upper.map(f),
            },
            Self::In(vs) => OrdPred::In(map_vec(vs)),
            Self::NotIn(vs) => OrdPred::NotIn(map_vec(vs)),
        }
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
pub(crate) enum TypedPred {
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

impl TypedPred {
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

/// A compiled single-column structured predicate ready for metadata pruning,
/// page-level offload, and host fallback matching.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CompiledPred {
    /// Resolved leaf target and logical type.
    pub(crate) target: ResolvedTarget,
    /// Domain-bound, NULL-aware folded predicate.
    pub(crate) pred: TypedPred,
    /// Whether a logically NULL value passes (`false` for canonical
    /// `AlwaysFalse`/`IsNull`/`IsNotNull`, `true` for `AlwaysTrue`).
    pub(crate) null_allowed: bool,
    /// Metadata pruning eligibility flags (stats, page index, bloom filters).
    pub(crate) caps: PruneCaps,
}

impl CompiledPred {
    /// Whether a logically NULL row passes this predicate.
    #[inline]
    pub(crate) fn passes_null(&self) -> bool {
        match self.pred {
            TypedPred::AlwaysTrue | TypedPred::IsNull => true,
            TypedPred::AlwaysFalse | TypedPred::IsNotNull => false,
            _ => self.null_allowed,
        }
    }
}

/// One compiled filter program, preserving its caller registration `id`.
#[derive(Clone)]
pub(crate) enum FilterProg {
    /// Compiled structured single-column predicate.
    Pred {
        /// Registration order index (`0..filters.len()`).
        id: usize,
        /// Compiled predicate.
        pred: CompiledPred,
    },
    /// Dynamically tightening single-column predicate sampled per boundary.
    Dynamic {
        /// Registration order index.
        id: usize,
        /// Resolved single-column target.
        target: ResolvedTarget,
        /// Dynamic predicate source.
        source: Arc<dyn DynamicFilter>,
        /// Parquet column descriptor retained for on-demand snapshot binding.
        descriptor: Arc<ColumnDescriptor>,
        /// `Utf8Mode::Replace` flag retained for on-demand snapshot binding.
        utf8_replace: bool,
    },
    /// Opaque single-column filter hook.
    Column {
        /// Registration order index.
        id: usize,
        /// Resolved single-column target.
        target: ResolvedTarget,
        /// Caller filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// Opaque multi-column batch filter hook.
    Batch {
        /// Registration order index.
        id: usize,
        /// Resolved projection supplied to the hook.
        projection: ResolvedProjection,
        /// Caller filter hook.
        filter: Arc<dyn BatchFilter>,
    },
}

impl FilterProg {
    /// Registration order index (`0..filters.len()`).
    #[inline]
    pub(crate) fn id(&self) -> usize {
        match self {
            Self::Pred { id, .. }
            | Self::Dynamic { id, .. }
            | Self::Column { id, .. }
            | Self::Batch { id, .. } => *id,
        }
    }

    /// Compiles a snapshot `pred` from a [`Self::Dynamic`] filter with
    /// `null_allowed = false`.
    ///
    /// Returns `Ok(None)` when `pred` is `None` (passes all rows for this
    /// snapshot without folding permanently).
    pub(crate) fn compile_dynamic_snapshot(
        &self,
        pred: Option<&ColumnPred>,
    ) -> Result<Option<CompiledPred>> {
        let Self::Dynamic {
            target,
            descriptor,
            utf8_replace,
            ..
        } = self
        else {
            return Err(ParquetError::General(
                "compile_dynamic_snapshot called on non-Dynamic filter".to_string(),
            ));
        };
        let Some(pred) = pred else {
            return Ok(None);
        };
        compile_pred(target, descriptor, *utf8_replace, pred, false).map(Some)
    }

    /// Compiles the current snapshot of a [`Self::Dynamic`] filter for
    /// metadata pruning. Returns `None` for any other filter, for an empty
    /// snapshot, or if binding fails (keeping the unit so row-level execution
    /// surfaces the error).
    pub(crate) fn dynamic_snapshot(&self) -> Option<CompiledPred> {
        let Self::Dynamic { source, .. } = self else {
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

impl fmt::Debug for FilterProg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pred { id, pred } => f
                .debug_struct("Pred")
                .field("id", id)
                .field("pred", pred)
                .finish(),
            Self::Dynamic {
                id, target, source, ..
            } => f
                .debug_struct("Dynamic")
                .field("id", id)
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::Column { id, target, .. } => f
                .debug_struct("Column")
                .field("id", id)
                .field("target", target)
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
pub(crate) struct FilterPlan {
    filters: Vec<FilterProg>,
    order: FilterOrder,
    /// Static predicates with same-leaf predicates merged for metadata pruning.
    merged_static: Vec<CompiledPred>,
    /// `true` iff static predicates prove no row can pass (ignoring row groups
    /// with `apply_filters = false`).
    statically_false: bool,
}

impl FilterPlan {
    /// Compiles `filters` against `ctl`, preserving caller registration order
    /// (so `FilterOrder::Fixed` never reorders `Filter::Batch` behind
    /// single-column filters).
    pub(crate) fn compile(
        ctl: &CompileCtl<'_>,
        filters: &[Filter],
        order: FilterOrder,
    ) -> Result<Self> {
        let mut compiled = Vec::with_capacity(filters.len());
        let mut statically_false = false;

        for (id, filter) in filters.iter().enumerate() {
            match filter {
                Filter::Pred {
                    target,
                    pred,
                    null_allowed,
                } => {
                    let resolved = resolve_target(ctl, target)?;
                    let descriptor = ctl.parquet_schema.column(resolved.leaf);
                    let pred =
                        compile_pred(&resolved, descriptor, ctl.utf8_replace, pred, *null_allowed)?;
                    if matches!(pred.pred, TypedPred::AlwaysFalse) {
                        statically_false = true;
                    }
                    compiled.push(FilterProg::Pred { id, pred });
                }
                Filter::Dynamic { target, source } => {
                    let resolved = resolve_target(ctl, target)?;
                    let descriptor = Arc::clone(&ctl.parquet_schema.columns()[resolved.leaf]);
                    compiled.push(FilterProg::Dynamic {
                        id,
                        target: resolved,
                        source: Arc::clone(source),
                        descriptor,
                        utf8_replace: ctl.utf8_replace,
                    });
                }
                Filter::Column { target, filter } => {
                    let target = resolve_target(ctl, target)?;
                    compiled.push(FilterProg::Column {
                        id,
                        target,
                        filter: Arc::clone(filter),
                    });
                }
                Filter::Batch { projection, filter } => {
                    let projection = resolve_projection(ctl.mapping, projection)?;
                    compiled.push(FilterProg::Batch {
                        id,
                        projection,
                        filter: Arc::clone(filter),
                    });
                }
            }
        }

        // Merging same-leaf static predicates also exposes contradictions;
        // `compiled` preserves caller registration order.
        let merged_static = merge_static(&compiled, &[]);
        let statically_false = statically_false
            || merged_static
                .iter()
                .any(|p| matches!(p.pred, TypedPred::AlwaysFalse));

        Ok(Self {
            filters: compiled,
            order,
            merged_static,
            statically_false,
        })
    }

    /// Compiled filter programs in exact caller registration order.
    #[inline]
    pub(crate) fn filters(&self) -> &[FilterProg] {
        &self.filters
    }

    /// Filter execution order requested by the caller.
    #[inline]
    pub(crate) fn order(&self) -> FilterOrder {
        self.order
    }

    /// Whether static column predicates already prove no row can pass.
    #[inline]
    pub(crate) fn is_statically_false(&self) -> bool {
        self.statically_false
    }

    /// Static single-column predicates with same-leaf predicates merged for
    /// pruning (e.g. `IsNull AND Eq(7, true)` -> `IsNull`,
    /// `x >= 10 AND x <= 20` -> `Range [10, 20]`).
    #[inline]
    pub(crate) fn pruning_preds(&self) -> &[CompiledPred] {
        &self.merged_static
    }

    /// Merged static predicates excluding filters already proven `AllMatched`
    /// in `skip` (indexed by [`FilterProg::id`]).
    pub(crate) fn merged_static(&self, skip: &[bool]) -> Vec<CompiledPred> {
        merge_static(&self.filters, skip)
    }

    /// Current compiled snapshots of dynamic filters not marked in `skip`.
    pub(crate) fn dynamic_snapshots(&self, skip: &[bool]) -> impl Iterator<Item = CompiledPred> {
        self.filters
            .iter()
            .filter(move |cf| !cf.is_skipped(skip))
            .filter_map(FilterProg::dynamic_snapshot)
    }
}

/// Merges static predicates of `filters` not marked in `skip` into earlier
/// predicates on the same leaf whenever [`CompiledPred::intersect`] simplifies
/// their conjunction.
fn merge_static(filters: &[FilterProg], skip: &[bool]) -> Vec<CompiledPred> {
    let mut out: Vec<CompiledPred> = Vec::new();
    for cf in filters {
        let FilterProg::Pred { pred, .. } = cf else {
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
