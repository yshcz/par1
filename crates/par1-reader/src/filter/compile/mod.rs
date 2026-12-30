//! Compiles filters for a particular file and scan.
//!
//! The compiler resolves each selector to a stored or virtual column,
//! checks predicate values against the column type, and combines compatible
//! conditions on the same target. The resulting [`FilterPlan`] tells the
//! scan which checks it can perform before decoding values.

mod bind;
mod bind_float;
mod bound;
mod intersect;
mod target;

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::geospatial::BoundingBox;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_ir::column::Int256;
use par1_ir::geospatial::GeospatialKind;
use par1_ir::schema::read::SchemaMapping;
use par1_ir::schema::{IrSchema, IrType, LossyTarget};

use super::pattern::{CompiledContains, CompiledLike};
use super::{
    BatchFilter, ColumnFilter, DynamicPredicateSource, FilterOrder, PredicateSnapshot, ScanFilter,
    ValuePredicate,
};
use crate::settings::{PredicateSemantics, ResolvedColumns, VirtualColumn, VirtualColumnKind};

// The filter code names `F16` through this module.
pub(crate) use bind::{
    exact_scaled_tick, format_time_unit_nanos, scalar_as_time_scaled, scalar_as_timestamp_scaled,
    try_scalar_as_i128,
};
pub(crate) use bind_float::{FloatOrder, FloatValue, exact_f16};
#[cfg(test)]
pub(crate) use bind_float::{f64_nan_greatest_key, f64_total_order_key};
pub(crate) use par1_format::F16;
pub(crate) use target::{
    FilterTarget, compile_pred_with_semantics, compile_virtual_pred, resolve_batch_columns,
    resolve_filter_target,
};
#[cfg(test)]
pub(crate) use target::{compile_pred, find_struct_leaf, resolve_target};

/// Milliseconds per day for `INT32 DATE -> Date64` scaling.
pub(crate) const MS_PER_DAY: i128 = 86_400_000;
/// Milliseconds per day as `i64`.
pub(crate) const MS_PER_DAY_I64: i64 = 86_400_000;

/// Schema and virtual-column inputs passed to filter compilation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompileCtl<'a> {
    /// Parquet file schema descriptor.
    pub(crate) parquet_schema: &'a SchemaDescriptor,
    /// Resolved native schema mapping and assembly trees.
    pub(crate) mapping: &'a SchemaMapping,
    /// Configured scan virtual columns for name-based filter targeting.
    pub(crate) virtual_columns: &'a [VirtualColumn],
    /// `true` when `SchemaOptions::utf8_mode == Utf8Mode::Replace`.
    pub(crate) utf8_replace: bool,
    /// Default comparison rules for this scan.
    pub(crate) semantics: PredicateSemantics,
}

/// Resolved target of a single-column filter (`max_rep_level == 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedTarget {
    /// Parquet leaf column index.
    pub(crate) leaf: usize,
    /// Decoded type of this leaf (may be `Dictionary(K, V)`).
    pub(crate) data_type: IrType,
    /// Lossy target conversion marker from `ParquetField::lossy()`, if any.
    pub(crate) lossy: Option<LossyTarget>,
}

impl ResolvedTarget {
    /// The underlying value `IrType`, unwrapping any `Dictionary(K, V)`
    /// wrapper to `V`.
    #[inline]
    pub(crate) fn value_type(&self) -> &IrType {
        unwrap_dictionary_value(&self.data_type)
    }
}

/// Unwraps nested `Dictionary(K, V)` layers to the underlying value type `V`.
pub(crate) fn unwrap_dictionary_value(mut dt: &IrType) -> &IrType {
    while let IrType::Dict { value, .. } = dt {
        dt = value;
    }
    dt
}

/// Fixed byte width of fixed-length byte-ordered target types, if any.
pub(super) fn fixed_byte_width(val_ty: &IrType) -> Option<usize> {
    match val_ty {
        IrType::FixedSizeBinary(width) => usize::try_from(*width).ok(),
        IrType::Uuid => Some(16),
        _ => None,
    }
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
    /// Whether row-group `GeospatialStatistics.bbox` pruning is sound for this
    /// predicate.
    pub(crate) geo_bbox: bool,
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
        geo_bbox: false,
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
            geo_bbox: self.geo_bbox && other.geo_bbox,
            domain_guard,
        }
    }
}

/// Core comparison predicate (`Eq`, `NotEq`, `Range`, `In`, `NotIn`) shared
/// across discrete ordered domains (`B = T`, inclusive bounds), floating-point
/// domains (`B = (T, bool)`), and byte-string domains (`B = (Bytes, bool)`).
///
/// Invariants:
/// - `In` and `NotIn` lists are sorted ascending, deduplicated, and have
///   length `>= 2` (length `0` folds away; length `1` folds to `Eq`/`NotEq`).
/// - For floating-point instantiations ([`FloatPred`]), no bound or set member
///   is `NaN`, `-0.0` literals are canonicalized to `+0.0`, and `Range` never
///   folds to `AlwaysTrue`/`IsNotNull`, because `NaN` fails every `Range` even
///   when both bounds are unbounded (`[-inf, +inf]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CmpPred<T, B = T> {
    /// `x == v`
    Eq(T),
    /// `x != v`
    NotEq(T),
    /// Lower and upper range bounds.
    Range {
        /// Optional lower bound.
        lower: Option<B>,
        /// Optional upper bound.
        upper: Option<B>,
    },
    /// `x IN set` (sorted, deduplicated, len >= 2; len == 1 folds to `Eq`).
    In(Vec<T>),
    /// `x NOT IN set` (sorted, deduplicated, len >= 2; len == 1 folds to `NotEq`).
    NotIn(Vec<T>),
}

/// Ordered predicate on a discrete, totally ordered domain (`bool`, integers,
/// decimals, `INT32 DATE` days) with inclusive range bounds.
pub(crate) type OrdPred<T> = CmpPred<T>;

/// SQL floating-point predicate on `F16`, `f32`, or `f64` with `(bound, inclusive)` bounds.
pub(crate) type FloatPred<T> = CmpPred<T, (T, bool)>;

impl<T, B> CmpPred<T, B> {
    /// `x IN values`, or `x NOT IN values` when `negated`, of sorted and
    /// deduplicated `values`: an `Eq` or `NotEq` of one value, and `None` of
    /// no value (see [`CompiledPredKind::fold_no_points`]).
    pub(super) fn of_set(mut values: Vec<T>, negated: bool) -> Option<Self> {
        Some(match (values.len(), negated) {
            (0, _) => return None,
            (1, false) => Self::Eq(values.pop()?),
            (1, true) => Self::NotEq(values.pop()?),
            (_, false) => Self::In(values),
            (_, true) => Self::NotIn(values),
        })
    }

    /// Maps every point value via `fv` and every range bound via `fb`,
    /// preserving the predicate shape.
    pub(crate) fn map_with<U, C>(
        &self,
        mut fv: impl FnMut(&T) -> U,
        mut fb: impl FnMut(&B) -> C,
    ) -> CmpPred<U, C> {
        let mut map_vec = |vs: &[T]| {
            let mut out = Vec::with_capacity(vs.len());
            for v in vs {
                out.push(fv(v));
            }
            out
        };
        match self {
            Self::Eq(v) => CmpPred::Eq(fv(v)),
            Self::NotEq(v) => CmpPred::NotEq(fv(v)),
            Self::Range { lower, upper } => CmpPred::Range {
                lower: lower.as_ref().map(&mut fb),
                upper: upper.as_ref().map(fb),
            },
            Self::In(vs) => CmpPred::In(map_vec(vs)),
            Self::NotIn(vs) => CmpPred::NotIn(map_vec(vs)),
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

    /// Whether this is a negated equality/membership predicate (`NotEq` or `NotIn`).
    #[inline]
    pub(crate) const fn is_negated(&self) -> bool {
        matches!(self, Self::NotEq(_) | Self::NotIn(_))
    }
}

impl<T: Copy> OrdPred<T> {
    /// Maps every stored value with `f`, preserving the predicate shape.
    #[inline(never)]
    pub(crate) fn map<U>(&self, f: fn(T) -> U) -> OrdPred<U> {
        self.map_with(|v| f(*v), |b| f(*b))
    }
}

impl OrdPred<i64> {
    /// Evaluates this discrete `i64` comparison predicate against `value`.
    #[inline]
    pub(crate) fn matches_i64(&self, value: i64) -> bool {
        match self {
            Self::Eq(v) => value == *v,
            Self::NotEq(v) => value != *v,
            Self::Range { lower, upper } => {
                lower.is_none_or(|lo| value >= lo) && upper.is_none_or(|hi| value <= hi)
            }
            Self::In(set) => set.binary_search(&value).is_ok(),
            Self::NotIn(set) => set.binary_search(&value).is_err(),
        }
    }
}

impl<T: Copy> FloatPred<T> {
    /// Maps every stored value with `f`, preserving the predicate shape.
    #[inline(never)]
    pub(crate) fn map<U>(&self, f: fn(T) -> U) -> FloatPred<U> {
        self.map_with(|v| f(*v), |&(v, inc)| (f(v), inc))
    }
}

impl<T: FloatValue> FloatPred<T> {
    /// Returns `true` when this predicate produces the exact same match mask
    /// as IEEE 754 partial-order comparison for every possible bit pattern
    /// (including `-0.0`, `+0.0`, `±inf`, and all `NaN` payloads).
    ///
    /// True under [`FloatOrder::Ieee`], and under total-order modes for
    /// non-`NaN` `Eq`/`NotEq`/`In`/`NotIn` and bounded two-sided non-`NaN`
    /// ranges.
    #[inline]
    pub(crate) fn is_ieee_equivalent(&self, mode: FloatOrder) -> bool {
        if mode == FloatOrder::Ieee {
            return true;
        }
        match self {
            Self::Eq(v) | Self::NotEq(v) => !v.is_nan(),
            Self::In(set) | Self::NotIn(set) => set.iter().all(|v| !v.is_nan()),
            Self::Range { lower, upper } => matches!(
                (lower, upper),
                (Some((l, _)), Some((h, _))) if !l.is_nan() && !h.is_nan()
            ),
        }
    }

    /// Returns `true` when this is an `Eq`/`In` predicate whose point set
    /// contains a `NaN`.
    #[inline]
    pub(crate) fn has_nan_point(&self) -> bool {
        self.points()
            .is_some_and(|pts| pts.iter().any(|v| v.is_nan()))
    }
}

impl<T> CmpPred<T, (T, bool)> {
    /// Returns whether `value` lies within `(lower, upper)` under `cmp(bound, value)`.
    #[inline]
    pub(crate) fn matches_range_by<Q: ?Sized>(
        lower: Option<&(T, bool)>,
        upper: Option<&(T, bool)>,
        value: &Q,
        cmp: impl Fn(&T, &Q) -> Ordering,
    ) -> bool {
        lower.is_none_or(|(lo, inc)| {
            let ord = cmp(lo, value);
            if *inc { ord.is_le() } else { ord.is_lt() }
        }) && upper.is_none_or(|(hi, inc)| {
            let ord = cmp(hi, value);
            if *inc { ord.is_ge() } else { ord.is_gt() }
        })
    }

    /// Matches a non-NaN `value` against `self` under `cmp(stored, value)`
    /// (consistent with the sorted order of `In`/`NotIn`).
    #[inline]
    pub(crate) fn matches_by<Q: ?Sized>(
        &self,
        value: &Q,
        cmp: impl Fn(&T, &Q) -> Ordering,
    ) -> bool {
        match self {
            Self::Eq(rhs) => cmp(rhs, value).is_eq(),
            Self::NotEq(rhs) => !cmp(rhs, value).is_eq(),
            Self::Range { lower, upper } => {
                Self::matches_range_by(lower.as_ref(), upper.as_ref(), value, cmp)
            }
            Self::In(set) => set.binary_search_by(|v| cmp(v, value)).is_ok(),
            Self::NotIn(set) => set.binary_search_by(|v| cmp(v, value)).is_err(),
        }
    }
}

/// Unsigned byte-order predicate for strings, binaries, views, and fixed-size
/// binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BytesPred {
    /// Equality, inequality, unsigned lexicographical range, or set membership.
    Cmp(CmpPred<Bytes, (Bytes, bool)>),
    /// Equality, inequality, range, or set membership after ASCII lowercasing.
    /// Literals are stored in ASCII lowercase.
    AsciiCaseInsensitive(CmpPred<Bytes, (Bytes, bool)>),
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
    /// Geospatial ISO WKB bounding-box intersection predicate.
    BboxIntersects {
        /// Validated query bounding box.
        bbox: BoundingBox,
        /// Planar (`Geometry`) vs geodesic (`Geography`) semantics.
        kind: GeospatialKind,
    },
}

impl BytesPred {
    /// The values an `Eq` or `In` predicate accepts; `None` for the others.
    pub(crate) fn points(&self) -> Option<&[Bytes]> {
        match self {
            Self::Cmp(cmp) => cmp.points(),
            _ => None,
        }
    }

    /// Returns `Some(true)` for `= b""`, `Some(false)` for `!= b""`, and `None`
    /// otherwise.
    #[inline]
    pub(crate) fn empty_comparison(&self) -> Option<bool> {
        match self {
            Self::Cmp(CmpPred::Eq(bytes)) if bytes.is_empty() => Some(true),
            Self::Cmp(CmpPred::NotEq(bytes)) if bytes.is_empty() => Some(false),
            _ => None,
        }
    }

    /// Evaluates this predicate against raw unsigned byte slice `slice`.
    #[inline]
    pub(crate) fn matches_slice(&self, slice: &[u8]) -> bool {
        match self {
            Self::Cmp(cmp) => cmp.matches_by(slice, |a, b| a.as_ref().cmp(b)),
            Self::AsciiCaseInsensitive(cmp) => cmp.matches_by(slice, |literal, value| {
                literal
                    .iter()
                    .copied()
                    .cmp(value.iter().map(u8::to_ascii_lowercase))
            }),
            Self::StartsWith(prefix) => slice.starts_with(prefix),
            Self::EndsWith(suffix) => slice.ends_with(suffix),
            Self::Contains(c) => c.matches(slice),
            Self::NotContains(c) => !c.matches(slice),
            Self::Like(like) => like.matches(slice),
            Self::BboxIntersects { bbox, kind } => kind.wkb_matches_bbox(slice, bbox),
        }
    }
}

/// Invokes `$mac!` with the eight integer `(TypedPred variant, scalar type)` pairs.
macro_rules! for_each_int_pred {
    ($mac:ident) => {
        $mac!(
            (Int8, i8),
            (Int16, i16),
            (Int32, i32),
            (Int64, i64),
            (UInt8, u8),
            (UInt16, u16),
            (UInt32, u32),
            (UInt64, u64),
        )
    };
}
pub(crate) use for_each_int_pred;

/// Bound, domain-normalized non-terminal value predicate for a compiled
/// single-column filter.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TypedPred {
    /// Boolean predicate.
    Bool(OrdPred<bool>),
    /// Signed 8-bit integer.
    Int8(OrdPred<i8>),
    /// Signed 16-bit integer.
    Int16(OrdPred<i16>),
    /// Signed 32-bit integer (also `Date32`, `Time32`, `Interval(YearMonth)`, unscaled `Decimal32`).
    Int32(OrdPred<i32>),
    /// Signed 64-bit integer (also `INT64 -> Date64`, `Time64`, `Timestamp`, `Duration`, unscaled `Decimal64`).
    Int64(OrdPred<i64>),
    /// `INT32 DATE` read as `Date64`: bounds are stored in exact physical
    /// `i32` days for direct stats/page-index/bloom pruning, and scaled by
    /// `MS_PER_DAY` during residual evaluation on `Date64`.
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
    Float16(FloatPred<F16>, FloatOrder),
    /// IEEE 754 binary32 (exact `f32` bounds).
    Float32(FloatPred<f32>, FloatOrder),
    /// IEEE 754 binary64.
    Float64(FloatPred<f64>, FloatOrder),
    /// Unscaled `Decimal128`.
    Decimal128(OrdPred<i128>),
    /// Unscaled `Decimal256`.
    Decimal256(OrdPred<Int256>),
    /// Unsigned byte-order predicate (`Utf8*`, `Binary*`, `FixedSizeBinary`, `Uuid`).
    Bytes(BytesPred),
}

impl TypedPred {
    /// The number of values an `Eq` (one) or `In` predicate accepts; `None`
    /// for any other predicate.
    pub(crate) fn point_count(&self) -> Option<usize> {
        fn len<T>(points: Option<&[T]>) -> Option<usize> {
            points.map(<[T]>::len)
        }
        macro_rules! dispatch {
            ($(($variant:ident, $_ty:ty)),* $(,)?) => {
                match self {
                    $(Self::$variant(p) => len(p.points()),)*
                    Self::Bool(p) => len(p.points()),
                    Self::Date64FromDays(p) => len(p.points()),
                    Self::Float16(p, _) => len(p.points()),
                    Self::Float32(p, _) => len(p.points()),
                    Self::Float64(p, _) => len(p.points()),
                    Self::Decimal128(p) => len(p.points()),
                    Self::Decimal256(p) => len(p.points()),
                    Self::Bytes(p) => len(p.points()),
                }
            };
        }
        for_each_int_pred!(dispatch)
    }

    /// Returns `true` if this is a floating-point `Eq`/`In` predicate that
    /// includes a `NaN` value (for which Bloom filter pruning must be disabled).
    #[inline]
    pub(crate) fn has_nan_point(&self) -> bool {
        match self {
            Self::Float16(p, _) => p.has_nan_point(),
            Self::Float32(p, _) => p.has_nan_point(),
            Self::Float64(p, _) => p.has_nan_point(),
            _ => false,
        }
    }
}

/// Canonical normalized form of a [`CompiledPred`].
///
/// Terminal predicates (`AlwaysTrue`, `AlwaysFalse`, `IsNull`, `IsNotNull`)
/// omit `null_allowed` so contradictory pairings cannot be constructed.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CompiledPredKind {
    /// Every row passes (including NULLs).
    AlwaysTrue,
    /// No row passes (including NULLs).
    AlwaysFalse,
    /// Only logically NULL rows pass.
    IsNull,
    /// Only logically non-NULL rows pass.
    IsNotNull,
    /// Domain-bound value predicate paired with logically NULL acceptance.
    Value {
        /// Bound value predicate.
        pred: TypedPred,
        /// Whether a logically NULL row passes.
        null_allowed: bool,
    },
}

impl CompiledPredKind {
    #[inline]
    pub(super) const fn fold_empty(null_allowed: bool) -> Self {
        if null_allowed {
            Self::IsNull
        } else {
            Self::AlwaysFalse
        }
    }

    #[inline]
    pub(super) const fn fold_non_null_tautology(null_allowed: bool) -> Self {
        if null_allowed {
            Self::AlwaysTrue
        } else {
            Self::IsNotNull
        }
    }

    /// The fold of an `IN`, or of a `NOT IN` when `negated`, none of whose
    /// values the column can hold: no non-NULL row passes the first, and all
    /// pass the second.
    #[inline]
    pub(super) const fn fold_no_points(negated: bool, null_allowed: bool) -> Self {
        if negated {
            Self::fold_non_null_tautology(null_allowed)
        } else {
            Self::fold_empty(null_allowed)
        }
    }

    /// Whether a logically NULL row passes this predicate kind.
    #[inline]
    pub(crate) const fn passes_null(&self) -> bool {
        match self {
            Self::AlwaysTrue | Self::IsNull => true,
            Self::AlwaysFalse | Self::IsNotNull => false,
            Self::Value { null_allowed, .. } => *null_allowed,
        }
    }
}

/// A compiled single-column structured predicate ready for metadata pruning,
/// page-level offload, and host fallback matching.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CompiledPred {
    /// Resolved leaf target and logical type.
    pub(crate) target: ResolvedTarget,
    /// Canonical domain-bound, NULL-aware folded predicate.
    pub(crate) kind: CompiledPredKind,
    /// Metadata pruning eligibility flags (stats, page index, bloom filters).
    pub(crate) caps: PruneCaps,
}

impl CompiledPred {
    /// Constructs a folded terminal predicate with [`PruneCaps::NONE`].
    #[inline]
    pub(super) const fn terminal(target: ResolvedTarget, kind: CompiledPredKind) -> Self {
        debug_assert!(!matches!(kind, CompiledPredKind::Value { .. }));
        Self {
            target,
            kind,
            caps: PruneCaps::NONE,
        }
    }

    /// Whether this predicate is constant or nullability-only.
    #[inline]
    pub(crate) const fn is_terminal(&self) -> bool {
        !matches!(self.kind, CompiledPredKind::Value { .. })
    }

    /// Whether a logically NULL row passes this predicate.
    #[inline]
    pub(crate) const fn passes_null(&self) -> bool {
        self.kind.passes_null()
    }
}

/// Canonical normalized predicate over a non-null virtual `Int64` column.
///
/// Compiled through `bind_predicate(&IrType::Int64, None, None, pred, false)`
/// with zero duplicated integer coercion or bound-tightening logic:
/// `IsNull` folds to `AlwaysFalse`; `IsNotNull` folds to `AlwaysTrue`;
/// `Value { pred: TypedPred::Int64(ord), .. }` maps to `Ord(ord)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VirtualPredKind {
    /// Every row passes.
    AlwaysTrue,
    /// Zero rows pass.
    AlwaysFalse,
    /// Discrete `i64` comparison predicate.
    Ord(OrdPred<i64>),
}

impl VirtualPredKind {
    /// Evaluates this predicate against a single `i64` value.
    #[inline]
    pub(crate) fn matches_i64(&self, value: i64) -> bool {
        match self {
            Self::AlwaysTrue => true,
            Self::AlwaysFalse => false,
            Self::Ord(ord) => ord.matches_i64(value),
        }
    }
}

/// Compiled structured predicate targeting one virtual column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledVirtualPred {
    /// Target virtual column discriminant (carrying any custom `RowNumber` offset).
    pub(crate) target: VirtualColumnKind,
    /// Normalized predicate over the virtual column's `i64` domain.
    pub(crate) kind: VirtualPredKind,
}

/// Resolved physical and virtual columns supplied to one `ScanFilter::Batch` hook.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedBatchColumns {
    /// Physical columns in file/output schema order.
    pub(crate) physical: ResolvedColumns,
    /// Appended virtual columns in selection order (deduplicated per selection key).
    pub(crate) virtual_cols: Vec<VirtualColumnKind>,
    /// Final batch schema (`physical.schema()` followed by virtual fields).
    pub(crate) schema: Arc<IrSchema>,
}

impl ResolvedBatchColumns {
    /// Projected batch schema combining physical and appended virtual fields.
    #[inline]
    pub(crate) fn schema(&self) -> &Arc<IrSchema> {
        &self.schema
    }

    /// Sorted unique physical Parquet leaf indices required by this batch filter.
    #[inline]
    pub(crate) fn leaves(&self) -> &[usize] {
        &self.physical.leaves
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
        source: Arc<dyn DynamicPredicateSource>,
        /// Parquet column descriptor retained for on-demand snapshot binding.
        descriptor: Arc<ColumnDescriptor>,
        /// `Utf8Mode::Replace` flag retained for on-demand snapshot binding.
        utf8_replace: bool,
        /// Comparison rules fixed for all snapshots of this filter.
        semantics: PredicateSemantics,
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
    /// Compiled structured single-column predicate on a virtual column.
    VirtualPred {
        /// Registration order index.
        id: usize,
        /// Compiled virtual predicate.
        pred: CompiledVirtualPred,
    },
    /// Dynamically tightening single-column predicate on a virtual column.
    VirtualDynamic {
        /// Registration order index.
        id: usize,
        /// Target virtual column kind.
        target: VirtualColumnKind,
        /// Dynamic predicate source.
        source: Arc<dyn DynamicPredicateSource>,
    },
    /// Opaque single-column filter hook on a virtual column.
    VirtualColumn {
        /// Registration order index.
        id: usize,
        /// Target virtual column kind.
        target: VirtualColumnKind,
        /// Caller filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// Opaque multi-column batch filter hook.
    Batch {
        /// Registration order index.
        id: usize,
        /// Resolved physical and virtual columns supplied to the hook.
        columns: ResolvedBatchColumns,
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
            | Self::VirtualPred { id, .. }
            | Self::VirtualDynamic { id, .. }
            | Self::VirtualColumn { id, .. }
            | Self::Batch { id, .. } => *id,
        }
    }

    /// Current generation of a [`Self::Dynamic`] or [`Self::VirtualDynamic`]
    /// filter, or `None` for any other filter.
    #[inline]
    pub(crate) fn dynamic_generation(&self) -> Option<u64> {
        match self {
            Self::Dynamic { source, .. } | Self::VirtualDynamic { source, .. } => {
                Some(source.generation())
            }
            _ => None,
        }
    }

    /// Compiles `snapshot` of a [`Self::Dynamic`] filter, keeping its
    /// `null_allowed`.
    ///
    /// Returns `Ok(None)` when the snapshot has no predicate (every row passes
    /// for this snapshot, without folding the filter away for good).
    pub(crate) fn compile_dynamic_snapshot(
        &self,
        snapshot: &PredicateSnapshot,
    ) -> Result<Option<CompiledPred>> {
        let Self::Dynamic {
            target,
            descriptor,
            utf8_replace,
            semantics,
            ..
        } = self
        else {
            return Err(ParquetError::general(
                "compile_dynamic_snapshot called on non-Dynamic filter",
            ));
        };
        let Some(pred) = &snapshot.predicate else {
            return Ok(None);
        };
        compile_pred_with_semantics(
            target,
            descriptor,
            *utf8_replace,
            *semantics,
            pred,
            snapshot.null_allowed,
        )
        .map(Some)
    }

    /// Compiles the current snapshot of a [`Self::Dynamic`] filter for
    /// metadata pruning. Returns `None` for any other filter, for an empty
    /// snapshot, or if binding fails (keeping the unit so row-level execution
    /// surfaces the error).
    pub(crate) fn dynamic_snapshot(&self) -> Option<CompiledPred> {
        let Self::Dynamic { source, .. } = self else {
            return None;
        };
        self.compile_dynamic_snapshot(&source.snapshot())
            .ok()
            .flatten()
    }

    /// Compiles `snapshot` of a [`Self::VirtualDynamic`] filter. Virtual
    /// columns are always non-null `Int64`, so `snapshot.null_allowed` has no
    /// effect.
    ///
    /// Returns `Ok(None)` when the snapshot has no predicate (every row passes
    /// for this snapshot, without folding the filter away for good).
    pub(crate) fn compile_virtual_dynamic_snapshot(
        &self,
        snapshot: &PredicateSnapshot,
    ) -> Result<Option<CompiledVirtualPred>> {
        let Self::VirtualDynamic { target, .. } = self else {
            return Err(ParquetError::general(
                "compile_virtual_dynamic_snapshot called on non-VirtualDynamic filter",
            ));
        };
        let Some(pred) = &snapshot.predicate else {
            return Ok(None);
        };
        compile_virtual_pred(*target, pred).map(Some)
    }

    /// Compiles the current snapshot of a [`Self::VirtualDynamic`] filter for
    /// zero-I/O row-group pruning. Returns `None` for any other filter, for an
    /// empty snapshot, or if binding fails (keeping the unit so row-level
    /// execution surfaces the error).
    pub(crate) fn virtual_dynamic_snapshot(&self) -> Option<CompiledVirtualPred> {
        let Self::VirtualDynamic { source, .. } = self else {
            return None;
        };
        self.compile_virtual_dynamic_snapshot(&source.snapshot())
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
            Self::VirtualPred { id, pred } => f
                .debug_struct("VirtualPred")
                .field("id", id)
                .field("pred", pred)
                .finish(),
            Self::VirtualDynamic {
                id, target, source, ..
            } => f
                .debug_struct("VirtualDynamic")
                .field("id", id)
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::VirtualColumn { id, target, .. } => f
                .debug_struct("VirtualColumn")
                .field("id", id)
                .field("target", target)
                .finish_non_exhaustive(),
            Self::Batch { id, columns, .. } => f
                .debug_struct("Batch")
                .field("leaves", &columns.leaves())
                .field("virtual_cols", &columns.virtual_cols)
                .field("id", id)
                .finish_non_exhaustive(),
        }
    }
}

/// All compiled filters of a read, preserving caller registration order.
#[derive(Debug, Clone)]
pub(crate) struct FilterPlan {
    filters: Vec<FilterProg>,
    order: FilterOrder,
    /// Static physical predicates with same-leaf predicates merged for metadata pruning.
    merged_static: Vec<CompiledPred>,
    /// Static virtual predicates with same-target predicates merged for zero-I/O pruning.
    merged_virtual_static: Vec<CompiledVirtualPred>,
    /// `true` iff static predicates prove no row can pass (ignoring row groups
    /// with `apply_filters = false`).
    statically_false: bool,
    /// Whether any compiled filter references `VirtualColumnKind::RowGroupIndex`.
    has_row_group_index_filters: bool,
    /// Whether any compiled filter is a physical `Pred` or `Dynamic` filter.
    has_physical_stats_filters: bool,
    /// Maximum `RowNumber` starting offset across all virtual filter targets.
    max_virtual_row_number_offset: Option<i64>,
}

impl FilterPlan {
    /// Compiles `filters` against `ctl`, preserving caller registration order
    /// (so `FilterOrder::Fixed` never reorders `ScanFilter::Batch` behind
    /// single-column filters).
    pub(crate) fn compile(
        ctl: &CompileCtl<'_>,
        filters: &[ScanFilter],
        order: FilterOrder,
    ) -> Result<Self> {
        let mut compiled = Vec::with_capacity(filters.len());
        let mut statically_false = false;
        let mut has_row_group_index_filters = false;
        let mut has_physical_stats_filters = false;
        let mut max_virtual_row_number_offset: Option<i64> = None;

        let mut record_virtual = |kind: VirtualColumnKind| match kind {
            VirtualColumnKind::RowNumber { offset } => {
                max_virtual_row_number_offset =
                    Some(max_virtual_row_number_offset.map_or(offset, |cur| cur.max(offset)));
            }
            VirtualColumnKind::RowGroupIndex => {
                has_row_group_index_filters = true;
            }
        };

        for (id, filter) in filters.iter().enumerate() {
            match filter {
                ScanFilter::Pred(cond) => match resolve_filter_target(ctl, &cond.column)? {
                    FilterTarget::Physical(resolved) => {
                        has_physical_stats_filters = true;
                        let descriptor = ctl.parquet_schema.column(resolved.leaf);
                        let pred = compile_pred_with_semantics(
                            &resolved,
                            descriptor,
                            ctl.utf8_replace,
                            cond.semantics.with_defaults(ctl.semantics),
                            &cond.predicate,
                            cond.null_allowed,
                        )?;
                        if matches!(pred.kind, CompiledPredKind::AlwaysFalse) {
                            statically_false = true;
                        }
                        compiled.push(FilterProg::Pred { id, pred });
                    }
                    FilterTarget::Virtual(kind) => {
                        record_virtual(kind);
                        let pred = compile_virtual_pred(kind, &cond.predicate)?;
                        if matches!(pred.kind, VirtualPredKind::AlwaysFalse) {
                            statically_false = true;
                        }
                        compiled.push(FilterProg::VirtualPred { id, pred });
                    }
                },
                ScanFilter::Dynamic(cond) => match resolve_filter_target(ctl, &cond.column)? {
                    FilterTarget::Physical(resolved) => {
                        has_physical_stats_filters = true;
                        let descriptor = Arc::clone(&ctl.parquet_schema.columns()[resolved.leaf]);
                        compiled.push(FilterProg::Dynamic {
                            id,
                            target: resolved,
                            source: Arc::clone(&cond.source),
                            descriptor,
                            utf8_replace: ctl.utf8_replace,
                            semantics: cond.semantics.with_defaults(ctl.semantics),
                        });
                    }
                    FilterTarget::Virtual(kind) => {
                        record_virtual(kind);
                        compiled.push(FilterProg::VirtualDynamic {
                            id,
                            target: kind,
                            source: Arc::clone(&cond.source),
                        });
                    }
                },
                ScanFilter::Column { column, filter } => {
                    match resolve_filter_target(ctl, column)? {
                        FilterTarget::Physical(target) => {
                            compiled.push(FilterProg::Column {
                                id,
                                target,
                                filter: Arc::clone(filter),
                            });
                        }
                        FilterTarget::Virtual(kind) => {
                            record_virtual(kind);
                            compiled.push(FilterProg::VirtualColumn {
                                id,
                                target: kind,
                                filter: Arc::clone(filter),
                            });
                        }
                    }
                }
                ScanFilter::Batch { columns, filter } => {
                    let columns = resolve_batch_columns(ctl, columns)?;
                    for &kind in &columns.virtual_cols {
                        record_virtual(kind);
                    }
                    compiled.push(FilterProg::Batch {
                        id,
                        columns,
                        filter: Arc::clone(filter),
                    });
                }
            }
        }

        // Merging same-leaf / same-target static predicates also exposes
        // contradictions; `compiled` preserves caller registration order.
        let merged_static = merge_static(&compiled, &[]);
        let merged_virtual_static = merge_virtual_static(&compiled);
        let statically_false = statically_false
            || merged_static
                .iter()
                .any(|p| matches!(p.kind, CompiledPredKind::AlwaysFalse))
            || merged_virtual_static
                .iter()
                .any(|p| matches!(p.kind, VirtualPredKind::AlwaysFalse))
            || intersect::has_cross_offset_row_number_contradiction(&merged_virtual_static);

        Ok(Self {
            filters: compiled,
            order,
            merged_static,
            merged_virtual_static,
            statically_false,
            has_row_group_index_filters,
            has_physical_stats_filters,
            max_virtual_row_number_offset,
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

    /// Whether any filter targets a virtual column (including virtual columns
    /// in `ScanFilter::Batch`).
    #[inline]
    pub(crate) fn has_virtual_filters(&self) -> bool {
        self.has_row_group_index_filters || self.has_row_number_filters()
    }

    /// Whether any filter references `VirtualColumnKind::RowNumber`.
    #[inline]
    pub(crate) fn has_row_number_filters(&self) -> bool {
        self.max_virtual_row_number_offset.is_some()
    }

    /// Whether any filter references `VirtualColumnKind::RowGroupIndex`.
    #[inline]
    pub(crate) fn has_row_group_index_filters(&self) -> bool {
        self.has_row_group_index_filters
    }

    /// Whether any filter is a physical `Pred` or `Dynamic` eligible for
    /// column-chunk statistics pruning.
    #[inline]
    pub(crate) fn has_physical_stats_filters(&self) -> bool {
        self.has_physical_stats_filters
    }

    /// Maximum starting offset across all `RowNumber` virtual filter targets.
    #[inline]
    pub(crate) fn max_virtual_row_number_offset(&self) -> Option<i64> {
        self.max_virtual_row_number_offset
    }

    /// Static physical single-column predicates with same-leaf predicates
    /// merged for metadata pruning (e.g. `IsNull AND Eq(7, true)` -> `IsNull`,
    /// `x >= 10 AND x <= 20` -> `Range [10, 20]`).
    #[inline]
    pub(crate) fn pruning_preds(&self) -> &[CompiledPred] {
        &self.merged_static
    }

    /// Static virtual single-column predicates with same-target predicates
    /// merged for zero-I/O row-group and row-selection pruning.
    #[inline]
    pub(crate) fn merged_virtual_static(&self) -> &[CompiledVirtualPred] {
        &self.merged_virtual_static
    }

    /// Merged static physical predicates excluding filters already proven
    /// `AllMatched` in `skip` (indexed by [`FilterProg::id`]).
    pub(crate) fn merged_static(&self, skip: &[bool]) -> Vec<CompiledPred> {
        merge_static(&self.filters, skip)
    }

    /// Current compiled snapshots of physical dynamic filters not marked in
    /// `skip`.
    pub(crate) fn dynamic_snapshots(&self, skip: &[bool]) -> impl Iterator<Item = CompiledPred> {
        self.filters
            .iter()
            .filter(move |cf| !cf.is_skipped(skip))
            .filter_map(FilterProg::dynamic_snapshot)
    }
}

/// Merges static physical predicates of `filters` not marked in `skip` into
/// earlier predicates on the same leaf whenever [`CompiledPred::intersect`]
/// simplifies their conjunction.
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

/// Merges static virtual predicates of `filters` into earlier predicates on
/// the same [`VirtualColumnKind`] whenever [`CompiledVirtualPred::intersect`]
/// simplifies their conjunction.
fn merge_virtual_static(filters: &[FilterProg]) -> Vec<CompiledVirtualPred> {
    let mut out: Vec<CompiledVirtualPred> = Vec::new();
    for cf in filters {
        let FilterProg::VirtualPred { pred, .. } = cf else {
            continue;
        };
        let merged = out.iter_mut().any(|existing| {
            existing.target == pred.target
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

/// Compiles `pred` directly against a materialized column's [`IrType`],
/// unwrapping dictionary wrappers and binding values against native IR
/// storage layouts.
pub(crate) fn compile_ir_predicate(
    data_type: &IrType,
    pred: &ValuePredicate,
    null_allowed: bool,
    semantics: PredicateSemantics,
) -> Result<CompiledPredKind> {
    bind::bind_predicate(
        unwrap_dictionary_value(data_type),
        None,
        None,
        pred,
        null_allowed,
        semantics,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{SchemaDescriptor, SchemaType};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::schema::read::{ReadSchemaOptions, SchemaMapping, parquet_to_schema};

    use super::{CompileCtl, FilterPlan};
    use crate::filter::{FilterOrder, col, row_number};
    use crate::settings::VirtualColumn;

    fn test_schema() -> (SchemaDescriptor, SchemaMapping) {
        let id = SchemaType::primitive_builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap();
        let root = SchemaType::group_builder("schema")
            .with_fields(vec![SchemaType::Primitive(Arc::new(id))])
            .build()
            .unwrap();
        let descr = SchemaDescriptor::new(root);
        let mapping = parquet_to_schema(&descr, None, &ReadSchemaOptions::default(), None).unwrap();
        (descr, mapping)
    }

    #[test]
    fn cross_offset_row_number_static_contradictions_fold_statically_false() {
        let (descr, mapping) = test_schema();
        let vcols = vec![
            VirtualColumn::row_number_with_offset("rn_100", 100),
            VirtualColumn::row_number_with_offset("rn_200", 200),
            VirtualColumn::row_number_with_offset("rn_min", i64::MIN),
            VirtualColumn::row_number_with_offset("rn_max", i64::MAX),
        ];
        let ctl = CompileCtl {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };

        // Contradiction: file_row >= 10 AND file_row <= 5.
        let contra = FilterPlan::compile(
            &ctl,
            &[
                row_number().ge(10_i64).into(),
                col("rn_100").le(105_i64).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(contra.is_statically_false());

        // Satisfiable at boundary file_row == 10 (rn_100 == 110).
        let sat = FilterPlan::compile(
            &ctl,
            &[
                row_number().ge(10_i64).into(),
                col("rn_100").le(110_i64).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(!sat.is_statically_false());

        // Three-way contradiction: each pair is satisfiable, all three empty.
        let three_way = FilterPlan::compile(
            &ctl,
            &[
                row_number().is_in([1_i64, 10_i64]).into(),
                col("rn_100").ge(102_i64).into(),
                col("rn_200").le(209_i64).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(three_way.is_statically_false());

        // Extreme offsets (i64::MIN, i64::MAX) do not overflow or panic.
        let extreme_contra = FilterPlan::compile(
            &ctl,
            &[
                col("rn_min").ge(i64::MAX).into(),
                col("rn_max").le(i64::MIN).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(extreme_contra.is_statically_false());

        let extreme_sat = FilterPlan::compile(
            &ctl,
            &[
                col("rn_max").eq(i64::MAX).into(),
                col("rn_min").eq(i64::MIN).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(!extreme_sat.is_statically_false());
    }

    #[test]
    fn ambiguous_virtual_name_error_respects_nonzero_row_number_offset() {
        let (descr, mapping) = test_schema();

        let shifted_vcols = vec![VirtualColumn::row_number_with_offset("id", 100)];
        let shifted_ctl = CompileCtl {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &shifted_vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        let err = FilterPlan::compile(
            &shifted_ctl,
            &[col("id").eq(100_i64).into()],
            FilterOrder::Fixed,
        )
        .unwrap_err();
        let ParquetErrorKind::InvalidInput(msg) = err.kind() else {
            panic!("expected InvalidInput, got {err:?}");
        };
        assert!(msg.contains("offset 100"), "unexpected error: {msg}");
        assert!(msg.contains("distinct name"), "unexpected error: {msg}");
        assert!(msg.contains("0-based"), "unexpected error: {msg}");
        assert!(
            !msg.contains("or ColumnSelector::RowNumber"),
            "must not suggest ColumnSelector::RowNumber as a drop-in for offset != 0: {msg}"
        );

        let zero_vcols = vec![VirtualColumn::row_number("id")];
        let zero_ctl = CompileCtl {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &zero_vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        let err_zero =
            FilterPlan::compile(&zero_ctl, &[col("id").eq(0_i64).into()], FilterOrder::Fixed)
                .unwrap_err();
        let ParquetErrorKind::InvalidInput(msg_zero) = err_zero.kind() else {
            panic!("expected InvalidInput, got {err_zero:?}");
        };
        assert!(
            msg_zero.contains("ColumnSelector::RowNumber/RowGroupIndex"),
            "unexpected error: {msg_zero}"
        );
    }
}
