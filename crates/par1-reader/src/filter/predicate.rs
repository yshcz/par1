//! Domain-bound compiled predicate representations, float ordering keys, and
//! compilation context shared across binding, optimization, planning, metadata
//! pruning, page-level offload, and host IR evaluation.

use std::cmp::Ordering;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::geospatial::BoundingBox;
use par1_format::schema::SchemaDescriptor;
use par1_ir::column::Int256;
use par1_ir::geospatial::GeospatialKind;
use par1_ir::schema::read::SchemaMapping;
use par1_ir::schema::{IrSchema, IrType, LossyTarget};

use crate::filter::pattern::{CompiledContains, CompiledLike};
use crate::settings::{
    FloatComparison, PredicateSemantics, ResolvedColumns, VirtualColumn, VirtualColumnKind,
};
pub(crate) use par1_format::F16;

/// Milliseconds per day for `INT32 DATE -> Date64` scaling.
pub(crate) const MS_PER_DAY: i128 = 86_400_000;
/// Milliseconds per day as `i64`.
pub(crate) const MS_PER_DAY_I64: i64 = 86_400_000;

/// Maximum `IN (...)` set cardinality probed against a bloom filter.
pub(crate) const MAX_BLOOM_IN_VALUES: usize = 100;

/// Schema and virtual-column inputs passed to filter compilation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompileContext<'a> {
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

/// The order used by binding, pruning, and evaluation. Resolve the public
/// mode once so all execution paths must handle every supported order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatOrder {
    Ieee,
    TotalOrder,
    NanGreatest,
}

impl FloatOrder {
    /// Select the same order-preserving key for literals and column values.
    /// IEEE predicates handle unordered NaNs separately.
    #[inline]
    pub(crate) fn key_fn<T: FloatValue>(self) -> fn(T) -> T::Key {
        match self {
            Self::NanGreatest => T::to_nan_greatest_key,
            Self::Ieee | Self::TotalOrder => T::to_total_order_key,
        }
    }
}

impl TryFrom<FloatComparison> for FloatOrder {
    type Error = ParquetError;

    fn try_from(mode: FloatComparison) -> Result<Self> {
        match mode {
            FloatComparison::Ieee => Ok(Self::Ieee),
            FloatComparison::TotalOrder => Ok(Self::TotalOrder),
            FloatComparison::NanGreatest => Ok(Self::NanGreatest),
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "Unsupported floating-point comparison mode {mode:?}"
            ))),
        }
    }
}

#[cfg(test)]
impl FloatOrder {
    pub(crate) fn semantics(self) -> PredicateSemantics {
        PredicateSemantics::new().with_float_comparison(match self {
            Self::Ieee => FloatComparison::Ieee,
            Self::TotalOrder => FloatComparison::TotalOrder,
            Self::NanGreatest => FloatComparison::NanGreatest,
        })
    }
}

// ---------------------------------------------------------------------------
// Order-preserving integer keys for TotalOrder and NanGreatest

/// Order-preserving signed key for IEEE 754 `F16` under
/// [`FloatOrder::TotalOrder`] (`-0.0` normalized to `+0.0`).
#[inline]
pub(crate) const fn f16_total_order_key(v: F16) -> i16 {
    let b = v.to_bits();
    let b = if b == 0x8000 { 0 } else { b };
    let s = b as i16;
    s ^ (((s >> 15) as u16) >> 1) as i16
}

/// Order-preserving signed key for `F16` under
/// [`FloatOrder::NanGreatest`] (`-0.0 == +0.0`; all `NaN`s equal `i16::MAX`).
#[inline]
pub(crate) const fn f16_nan_greatest_key(v: F16) -> i16 {
    if v.is_nan() {
        i16::MAX
    } else {
        f16_total_order_key(v)
    }
}

/// Order-preserving signed key for `f32` under
/// [`FloatOrder::TotalOrder`] (`-0.0` normalized to `+0.0`).
#[inline]
pub(crate) const fn f32_total_order_key(v: f32) -> i32 {
    let b = v.to_bits();
    let b = if b == 0x8000_0000 { 0 } else { b };
    let s = b as i32;
    s ^ (((s >> 31) as u32) >> 1) as i32
}

/// Order-preserving signed key for `f32` under
/// [`FloatOrder::NanGreatest`] (`-0.0 == +0.0`; all `NaN`s equal `i32::MAX`).
#[inline]
pub(crate) const fn f32_nan_greatest_key(v: f32) -> i32 {
    if v.is_nan() {
        i32::MAX
    } else {
        f32_total_order_key(v)
    }
}

/// Order-preserving signed key for `f64` under
/// [`FloatOrder::TotalOrder`] (`-0.0` normalized to `+0.0`).
#[inline]
pub(crate) const fn f64_total_order_key(v: f64) -> i64 {
    let b = v.to_bits();
    let b = if b == 0x8000_0000_0000_0000 { 0 } else { b };
    let s = b as i64;
    s ^ (((s >> 63) as u64) >> 1) as i64
}

/// Order-preserving signed key for `f64` under
/// [`FloatOrder::NanGreatest`] (`-0.0 == +0.0`; all `NaN`s equal `i64::MAX`).
#[inline]
pub(crate) const fn f64_nan_greatest_key(v: f64) -> i64 {
    if v.is_nan() {
        i64::MAX
    } else {
        f64_total_order_key(v)
    }
}

/// Shared floating-point operations across `F16`, `f32`, and `f64` used by
/// compilation, conjunction intersection, pruning, and evaluation.
pub(crate) trait FloatValue: Copy {
    /// Signed integer order key type (`i16`, `i32`, or `i64`).
    type Key: Copy + Eq + Ord;

    /// Positive infinity (`+inf`).
    const INFINITY: Self;
    /// Negative infinity (`-inf`).
    const NEG_INFINITY: Self;
    /// Canonical positive quiet `NaN` used under [`FloatOrder::NanGreatest`].
    const CANONICAL_NAN: Self;
    /// Minimum value under [`FloatOrder::TotalOrder`] (`-NaN`, all bits set).
    const MIN_TOTAL: Self;
    /// Maximum value under [`FloatOrder::TotalOrder`] (`+NaN`, all non-sign bits set).
    const MAX_TOTAL: Self;

    fn is_nan(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn canonical_zero(self) -> Self;
    fn to_f64_lossless(self) -> f64;
    fn to_total_order_key(self) -> Self::Key;
    fn to_nan_greatest_key(self) -> Self::Key;

    /// Returns the minimum and maximum [`Self::to_total_order_key`] values for
    /// all negative `NaN`s (`-NaN < -inf`).
    fn neg_nan_key_bounds() -> (Self::Key, Self::Key);
    /// Returns the minimum and maximum [`Self::to_total_order_key`] values for
    /// all positive `NaN`s (`+NaN > +inf`).
    fn pos_nan_key_bounds() -> (Self::Key, Self::Key);

    #[inline]
    fn key_for_mode(self, mode: FloatOrder) -> Self::Key {
        mode.key_fn()(self)
    }

    #[inline]
    fn cmp_mode(self, other: Self, mode: FloatOrder) -> Ordering {
        self.key_for_mode(mode).cmp(&other.key_for_mode(mode))
    }
}

impl FloatValue for F16 {
    type Key = i16;

    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;
    const CANONICAL_NAN: Self = Self::from_bits(0x7e00);
    const MIN_TOTAL: Self = Self::from_bits(0xffff);
    const MAX_TOTAL: Self = Self::from_bits(0x7fff);

    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }

    #[inline]
    fn canonical_zero(self) -> Self {
        if self == Self::ZERO { Self::ZERO } else { self }
    }

    #[inline]
    fn to_f64_lossless(self) -> f64 {
        self.to_f64()
    }

    #[inline]
    fn to_total_order_key(self) -> i16 {
        f16_total_order_key(self)
    }

    #[inline]
    fn to_nan_greatest_key(self) -> i16 {
        f16_nan_greatest_key(self)
    }

    #[inline]
    fn neg_nan_key_bounds() -> (i16, i16) {
        (
            Self::MIN_TOTAL.to_total_order_key(),
            Self::NEG_INFINITY.to_total_order_key() - 1,
        )
    }

    #[inline]
    fn pos_nan_key_bounds() -> (i16, i16) {
        (
            Self::INFINITY.to_total_order_key() + 1,
            Self::MAX_TOTAL.to_total_order_key(),
        )
    }
}

impl FloatValue for f32 {
    type Key = i32;

    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;
    const CANONICAL_NAN: Self = Self::from_bits(0x7fc0_0000);
    const MIN_TOTAL: Self = Self::from_bits(0xffff_ffff);
    const MAX_TOTAL: Self = Self::from_bits(0x7fff_ffff);

    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }

    #[inline]
    fn canonical_zero(self) -> Self {
        if self == 0.0 { 0.0 } else { self }
    }

    #[inline]
    fn to_f64_lossless(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn to_total_order_key(self) -> i32 {
        f32_total_order_key(self)
    }

    #[inline]
    fn to_nan_greatest_key(self) -> i32 {
        f32_nan_greatest_key(self)
    }

    #[inline]
    fn neg_nan_key_bounds() -> (i32, i32) {
        (
            Self::MIN_TOTAL.to_total_order_key(),
            Self::NEG_INFINITY.to_total_order_key() - 1,
        )
    }

    #[inline]
    fn pos_nan_key_bounds() -> (i32, i32) {
        (
            Self::INFINITY.to_total_order_key() + 1,
            Self::MAX_TOTAL.to_total_order_key(),
        )
    }
}

impl FloatValue for f64 {
    type Key = i64;

    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;
    const CANONICAL_NAN: Self = Self::from_bits(0x7ff8_0000_0000_0000);
    const MIN_TOTAL: Self = Self::from_bits(0xffff_ffff_ffff_ffff);
    const MAX_TOTAL: Self = Self::from_bits(0x7fff_ffff_ffff_ffff);

    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }

    #[inline]
    fn canonical_zero(self) -> Self {
        if self == 0.0 { 0.0 } else { self }
    }

    #[inline]
    fn to_f64_lossless(self) -> f64 {
        self
    }

    #[inline]
    fn to_total_order_key(self) -> i64 {
        f64_total_order_key(self)
    }

    #[inline]
    fn to_nan_greatest_key(self) -> i64 {
        f64_nan_greatest_key(self)
    }

    #[inline]
    fn neg_nan_key_bounds() -> (i64, i64) {
        (
            Self::MIN_TOTAL.to_total_order_key(),
            Self::NEG_INFINITY.to_total_order_key() - 1,
        )
    }

    #[inline]
    fn pos_nan_key_bounds() -> (i64, i64) {
        (
            Self::INFINITY.to_total_order_key() + 1,
            Self::MAX_TOTAL.to_total_order_key(),
        )
    }
}

/// Resolved physical leaf target of a single-column filter
/// (`max_rep_level == 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PhysicalTarget {
    /// Parquet leaf column index.
    pub(crate) leaf: usize,
    /// Decoded type of this leaf (may be `Dictionary(K, V)`).
    pub(crate) data_type: IrType,
    /// Lossy target conversion marker from `ParquetField::lossy()`, if any.
    pub(crate) lossy: Option<LossyTarget>,
}

impl PhysicalTarget {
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
pub(crate) fn fixed_byte_width(val_ty: &IrType) -> Option<usize> {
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
pub(crate) struct PruningCapabilities {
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

impl PruningCapabilities {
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
/// - For floating-point instantiations ([`FloatPredicate`]), no bound or set member
///   is `NaN`, `-0.0` literals are canonicalized to `+0.0`, and `Range` never
///   folds to `AlwaysTrue`/`IsNotNull`, because `NaN` fails every `Range` even
///   when both bounds are unbounded (`[-inf, +inf]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Comparison<T, B = T> {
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
pub(crate) type OrdPredicate<T> = Comparison<T>;

/// SQL floating-point predicate on `F16`, `f32`, or `f64` with `(bound, inclusive)` bounds.
pub(crate) type FloatPredicate<T> = Comparison<T, (T, bool)>;

impl<T, B> Comparison<T, B> {
    /// `x IN values`, or `x NOT IN values` when `negated`, of sorted and
    /// deduplicated `values`: an `Eq` or `NotEq` of one value, and `None` of
    /// no value (see [`PhysicalPredicateKind::fold_no_points`]).
    pub(crate) fn of_set(mut values: Vec<T>, negated: bool) -> Option<Self> {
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
    ) -> Comparison<U, C> {
        let mut map_vec = |vs: &[T]| {
            let mut out = Vec::with_capacity(vs.len());
            for v in vs {
                out.push(fv(v));
            }
            out
        };
        match self {
            Self::Eq(v) => Comparison::Eq(fv(v)),
            Self::NotEq(v) => Comparison::NotEq(fv(v)),
            Self::Range { lower, upper } => Comparison::Range {
                lower: lower.as_ref().map(&mut fb),
                upper: upper.as_ref().map(fb),
            },
            Self::In(vs) => Comparison::In(map_vec(vs)),
            Self::NotIn(vs) => Comparison::NotIn(map_vec(vs)),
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

impl<T: Copy> OrdPredicate<T> {
    /// Maps every stored value with `f`, preserving the predicate shape.
    #[inline(never)]
    pub(crate) fn map<U>(&self, f: fn(T) -> U) -> OrdPredicate<U> {
        self.map_with(|v| f(*v), |b| f(*b))
    }
}

impl OrdPredicate<i64> {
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

impl<T: Copy> FloatPredicate<T> {
    /// Maps every stored value with `f`, preserving the predicate shape.
    #[inline(never)]
    pub(crate) fn map<U>(&self, f: fn(T) -> U) -> FloatPredicate<U> {
        self.map_with(|v| f(*v), |&(v, inc)| (f(v), inc))
    }
}

impl<T: FloatValue> FloatPredicate<T> {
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

impl<T> Comparison<T, (T, bool)> {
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
pub(crate) enum BytesPredicate {
    /// Equality, inequality, unsigned lexicographical range, or set membership.
    Cmp(Comparison<Bytes, (Bytes, bool)>),
    /// Equality, inequality, range, or set membership after ASCII lowercasing.
    /// Literals are stored in ASCII lowercase.
    AsciiCaseInsensitive(Comparison<Bytes, (Bytes, bool)>),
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

impl BytesPredicate {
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
            Self::Cmp(Comparison::Eq(bytes)) if bytes.is_empty() => Some(true),
            Self::Cmp(Comparison::NotEq(bytes)) if bytes.is_empty() => Some(false),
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

/// Invokes `$mac!` with the eight integer `(TypedPredicate variant, scalar type)` pairs.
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
pub(crate) enum TypedPredicate {
    /// Boolean predicate.
    Bool(OrdPredicate<bool>),
    /// Signed 8-bit integer.
    Int8(OrdPredicate<i8>),
    /// Signed 16-bit integer.
    Int16(OrdPredicate<i16>),
    /// Signed 32-bit integer (also `Date32`, `Time32`, `Interval(YearMonth)`, unscaled `Decimal32`).
    Int32(OrdPredicate<i32>),
    /// Signed 64-bit integer (also `INT64 -> Date64`, `Time64`, `Timestamp`, `Duration`, unscaled `Decimal64`).
    Int64(OrdPredicate<i64>),
    /// `INT32 DATE` read as `Date64`: bounds are stored in exact physical
    /// `i32` days for direct stats/page-index/bloom pruning, and scaled by
    /// `MS_PER_DAY` during residual evaluation on `Date64`.
    Date64FromDays(OrdPredicate<i32>),
    /// Unsigned 8-bit integer.
    UInt8(OrdPredicate<u8>),
    /// Unsigned 16-bit integer.
    UInt16(OrdPredicate<u16>),
    /// Unsigned 32-bit integer.
    UInt32(OrdPredicate<u32>),
    /// Unsigned 64-bit integer.
    UInt64(OrdPredicate<u64>),
    /// IEEE 754 binary16 (exact `f16` bounds after adjacent rounding).
    Float16(FloatPredicate<F16>, FloatOrder),
    /// IEEE 754 binary32 (exact `f32` bounds).
    Float32(FloatPredicate<f32>, FloatOrder),
    /// IEEE 754 binary64.
    Float64(FloatPredicate<f64>, FloatOrder),
    /// Unscaled `Decimal128`.
    Decimal128(OrdPredicate<i128>),
    /// Unscaled `Decimal256`.
    Decimal256(OrdPredicate<Int256>),
    /// Unsigned byte-order predicate (`Utf8*`, `Binary*`, `FixedSizeBinary`, `Uuid`).
    Bytes(BytesPredicate),
}

impl TypedPredicate {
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

/// Canonical normalized form of a compiled single-column comparison, used
/// directly by both [`PhysicalPredicate`] (bound to a physical leaf with pruning
/// capabilities) and host-side [`IrColumn`](par1_ir::IrColumn) evaluation.
///
/// Terminal predicates (`AlwaysTrue`, `AlwaysFalse`, `IsNull`, `IsNotNull`)
/// omit `null_allowed` so contradictory pairings cannot be constructed.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PhysicalPredicateKind {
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
        pred: TypedPredicate,
        /// Whether a logically NULL row passes.
        null_allowed: bool,
    },
}

impl PhysicalPredicateKind {
    #[inline]
    pub(crate) const fn fold_empty(null_allowed: bool) -> Self {
        if null_allowed {
            Self::IsNull
        } else {
            Self::AlwaysFalse
        }
    }

    #[inline]
    pub(crate) const fn fold_non_null_tautology(null_allowed: bool) -> Self {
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
    pub(crate) const fn fold_no_points(negated: bool, null_allowed: bool) -> Self {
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

/// A compiled single-column structured predicate bound to a [`PhysicalTarget`]
/// with metadata-pruning capabilities.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PhysicalPredicate {
    /// Resolved physical leaf target and logical type.
    pub(crate) target: PhysicalTarget,
    /// Canonical domain-bound, NULL-aware folded predicate.
    pub(crate) kind: PhysicalPredicateKind,
    /// Metadata pruning eligibility flags (stats, page index, bloom filters).
    pub(crate) caps: PruningCapabilities,
}

impl PhysicalPredicate {
    /// Constructs a folded terminal predicate with [`PruningCapabilities::NONE`].
    #[inline]
    pub(crate) const fn terminal(target: PhysicalTarget, kind: PhysicalPredicateKind) -> Self {
        debug_assert!(!matches!(kind, PhysicalPredicateKind::Value { .. }));
        Self {
            target,
            kind,
            caps: PruningCapabilities::NONE,
        }
    }

    /// Whether this predicate is constant or nullability-only.
    #[inline]
    pub(crate) const fn is_terminal(&self) -> bool {
        !matches!(self.kind, PhysicalPredicateKind::Value { .. })
    }

    /// Whether a logically NULL row passes this predicate.
    #[inline]
    pub(crate) const fn passes_null(&self) -> bool {
        self.kind.passes_null()
    }

    /// Moves this predicate out of an owned AST slot that implements [`Drop`],
    /// leaving a zero-allocation `AlwaysFalse` placeholder behind.
    #[inline]
    pub(crate) fn take(&mut self) -> Self {
        std::mem::replace(
            self,
            Self::terminal(
                PhysicalTarget {
                    leaf: 0,
                    data_type: IrType::Null,
                    lossy: None,
                },
                PhysicalPredicateKind::AlwaysFalse,
            ),
        )
    }
}

/// Canonical normalized predicate over a non-null virtual `Int64` column.
///
/// Compiled through `bind_predicate(&IrType::Int64, None, None, pred, false)`
/// with zero duplicated integer coercion or bound-tightening logic:
/// `IsNull` folds to `AlwaysFalse`; `IsNotNull` folds to `AlwaysTrue`;
/// `Value { pred: TypedPredicate::Int64(ord), .. }` maps to `Ord(ord)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VirtualPredicateKind {
    /// Every row passes.
    AlwaysTrue,
    /// Zero rows pass.
    AlwaysFalse,
    /// Discrete `i64` comparison predicate.
    Ord(OrdPredicate<i64>),
}

impl VirtualPredicateKind {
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
pub(crate) struct VirtualPredicate {
    /// Target virtual column discriminant (carrying any custom `RowNumber` offset).
    pub(crate) target: VirtualColumnKind,
    /// Normalized predicate over the virtual column's `i64` domain.
    pub(crate) kind: VirtualPredicateKind,
}

impl VirtualPredicate {
    /// Moves this predicate out of an owned AST slot that implements [`Drop`],
    /// leaving a zero-allocation `AlwaysFalse` placeholder behind.
    #[inline]
    pub(crate) fn take(&mut self) -> Self {
        let placeholder = Self {
            target: self.target,
            kind: VirtualPredicateKind::AlwaysFalse,
        };
        std::mem::replace(self, placeholder)
    }
}

/// Resolved physical and virtual columns supplied to one `ScanFilter::Batch` or
/// `ScanFilter::Expr` program.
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

    /// Sorted unique physical Parquet leaf indices required by this filter.
    #[inline]
    pub(crate) fn leaves(&self) -> &[usize] {
        &self.physical.leaves
    }
}
