//! Shared Parquet statistics trust validation and typed bound decoding.
//!
//! Used by both the public [`StatisticsConverter`](super::StatisticsConverter)
//! and internal row-group/page pruning so both enforce identical rules for
//! footer `column_orders`, legacy `PARQUET-251`/`297`/`686`/`1026` bounds,
//! `FIXED_LEN_BYTE_ARRAY` widths, variable-length `BYTE_ARRAY` decimals,
//! `min <= max` sanity, and floating-point `NaN`/`±0.0` normalization.

use std::cmp::Ordering;

use par1_format::metadata::{ColumnChunkRef, ColumnIndex, FileMetaData};
use par1_format::schema::ColumnDescriptor;
use par1_format::statistics::{MinMaxEncoding, Statistics};
use par1_format::types::{ColumnOrder, ConvertedType, LogicalType, PhysicalType, SortOrder};
use par1_ir::column::Int256;

use super::StatisticsTrustPolicy;
use crate::metadata::value_types::{is_decimal_column, is_float_column};
use par1_format::F16;

/// Validated ordering contract governing a column's `min`/`max` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrustedOrder {
    /// Parquet `TYPE_DEFINED_ORDER` (or validated legacy signed order): for
    /// floating-point columns, `NaN` is forbidden as min/max and `+0.0` min /
    /// `-0.0` max are widened to `-0.0` / `+0.0`.
    TypeDefined(SortOrder),
    /// Parquet `IEEE_754_TOTAL_ORDER` (floating-point columns only): stores
    /// `-NaN < -inf < ... < -0.0 < +0.0 < ... < +inf < +NaN`.
    IeeeTotalOrder,
}

/// Decoded, validated bound value from Parquet statistics bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum StatValueRef<'a> {
    /// `BOOLEAN`.
    Bool(bool),
    /// Signed `INT32` (including signed narrow ints, `DATE`, `TIME_MILLIS`).
    Int32(i32),
    /// Signed `INT64` (including `TIME_MICROS`, `TIME_NANOS`, `TIMESTAMP_*`).
    Int64(i64),
    /// Unsigned `INT32` (`UINT_8`, `UINT_16`, `UINT_32`).
    UInt32(u32),
    /// Unsigned `INT64` (`UINT_64`).
    UInt64(u64),
    /// `FIXED_LEN_BYTE_ARRAY(2)` `FLOAT16`.
    Float16(F16),
    /// `FLOAT`.
    Float32(f32),
    /// `DOUBLE`.
    Float64(f64),
    /// Unscaled signed `DECIMAL` (`INT32`, `INT64`, `FLBA`, or `BYTE_ARRAY`).
    Decimal(Int256),
    /// Unsigned byte-ordered `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`.
    Bytes(&'a [u8]),
}

/// Defines for each variant the accessor of its value, which is `None` for a
/// bound of any other variant.
macro_rules! stat_value_accessors {
    ($($name:ident: $variant:ident => $value:ty,)*) => {
        impl<'a> StatValueRef<'a> {
            $(
                #[doc = concat!("The value of a [`Self::", stringify!($variant), "`] bound.")]
                #[inline]
                pub(crate) fn $name(self) -> Option<$value> {
                    match self {
                        Self::$variant(value) => Some(value),
                        _ => None,
                    }
                }
            )*
        }
    };
}

stat_value_accessors! {
    as_bool: Bool => bool,
    as_i32: Int32 => i32,
    as_i64: Int64 => i64,
    as_u32: UInt32 => u32,
    as_u64: UInt64 => u64,
    as_f16: Float16 => F16,
    as_f32: Float32 => f32,
    as_f64: Float64 => f64,
    as_decimal: Decimal => Int256,
    as_bytes: Bytes => &'a [u8],
}

/// Validated statistics summary for one row-group column chunk or one page.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedStats<'a> {
    /// Total number of values (including NULLs), if known.
    pub(crate) num_values: Option<u64>,
    /// Number of NULL values, if known.
    pub(crate) null_count: Option<u64>,
    /// `true` iff every slot in the unit is proven NULL (e.g. `null_pages[i]`
    /// or `null_count == Some(num_values)` with `num_values > 0`).
    pub(crate) all_null: bool,
    /// Number of `NaN` values for floating-point columns (`Some(0)` always for
    /// non-float columns).
    pub(crate) nan_count: Option<u64>,
    /// `true` iff every non-NULL value in the unit is proven `NaN`.
    pub(crate) all_non_null_are_nan: bool,
    /// Validated lower bound for non-NULL, non-NaN values (when trusted).
    pub(crate) min: Option<StatValueRef<'a>>,
    /// Validated upper bound for non-NULL, non-NaN values (when trusted).
    pub(crate) max: Option<StatValueRef<'a>>,
    /// Raw lower bound for [`StatisticsConverter`](super::StatisticsConverter)
    /// (preserves `NaN` extremes under `IEEE_754_TOTAL_ORDER`, applies
    /// `+0.0 -> -0.0` widening under `TYPE_DEFINED_ORDER`).
    pub(crate) converter_min: Option<StatValueRef<'a>>,
    /// Raw upper bound for [`StatisticsConverter`](super::StatisticsConverter).
    pub(crate) converter_max: Option<StatValueRef<'a>>,
    /// `true` when `min` was widened synthetically from `+0.0` to `-0.0` under
    /// `TYPE_DEFINED_ORDER`.
    pub(crate) min_synthesized: bool,
    /// `true` when `max` was widened synthetically from `-0.0` to `+0.0` under
    /// `TYPE_DEFINED_ORDER`.
    pub(crate) max_synthesized: bool,
}

impl ResolvedStats<'_> {
    /// Unknown statistics (no counts, no bounds, not proven all-null).
    pub(crate) fn unknown(is_float: bool) -> Self {
        Self {
            num_values: None,
            null_count: None,
            all_null: false,
            nan_count: (!is_float).then_some(0),
            all_non_null_are_nan: false,
            min: None,
            max: None,
            converter_min: None,
            converter_max: None,
            min_synthesized: false,
            max_synthesized: false,
        }
    }

    /// The statistics, with no bounds yet, of a unit of `num_values` values
    /// of which `null_count` are NULL and, in a float column, `nan_count` NaN.
    fn of_counts(
        is_float: bool,
        num_values: Option<u64>,
        null_count: Option<u64>,
        nan_count: Option<u64>,
    ) -> Self {
        let all_null = match (num_values, null_count) {
            (Some(nv), Some(nc)) if nv > 0 => nc >= nv,
            _ => false,
        };
        let nan_count = if is_float { nan_count } else { Some(0) };
        let all_non_null_are_nan = is_float
            && match (num_values, null_count, nan_count) {
                (Some(nv), Some(nc), Some(nans)) => {
                    let non_null = nv.saturating_sub(nc);
                    non_null > 0 && nans >= non_null
                }
                _ => false,
            };
        Self {
            num_values,
            null_count,
            all_null,
            nan_count,
            all_non_null_are_nan,
            ..Self::unknown(is_float)
        }
    }
}

/// Whether `descr` has a forbidden/undefined ordering for min/max statistics
/// (`INT96`, `INTERVAL`, `GEOMETRY`, `GEOGRAPHY`, `VARIANT`, `UNKNOWN`, etc.).
#[inline]
fn has_undefined_order(descr: &ColumnDescriptor) -> bool {
    descr.physical_type() == PhysicalType::INT96
        || descr.converted_type() == Some(ConvertedType::INTERVAL)
        || descr.sort_order() == SortOrder::UNDEFINED
}

/// Returns the trusted [`TrustedOrder`] for modern statistics (`min_value` /
/// `max_value` and `ColumnIndex`) by checking the actual footer
/// `FileMetaData.column_orders` (never substituting `descr.sort_order()` when
/// footer `column_orders` is absent).
pub(crate) fn modern_column_order(
    file_meta: &FileMetaData,
    leaf: usize,
    descr: &ColumnDescriptor,
) -> Option<TrustedOrder> {
    if has_undefined_order(descr) {
        return None;
    }
    let order = file_meta.column_order(leaf)?;
    let type_defined_sort = ColumnOrder::sort_order_for_type(
        descr.logical_type(),
        descr.converted_type(),
        descr.physical_type(),
        true,
    );
    match order {
        ColumnOrder::TYPE_DEFINED_ORDER(order_sort) => {
            if order_sort == SortOrder::UNDEFINED || order_sort != type_defined_sort {
                return None;
            }
            Some(TrustedOrder::TypeDefined(order_sort))
        }
        ColumnOrder::IEEE_754_TOTAL_ORDER => {
            is_float_column(descr).then_some(TrustedOrder::IeeeTotalOrder)
        }
        ColumnOrder::INT96_TIMESTAMP_ORDER | ColumnOrder::_Unknown => None,
    }
}

/// Explicit allowlist of physical + logical combinations where legacy signed
/// physical comparison (`PARQUET-686`) agrees with the column's true sort
/// order.
///
/// Explicitly excludes:
/// - All `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` types, including legacy
///   `DECIMAL` (two's-complement big-endian compares byte 0 signed and later
///   bytes unsigned, so signed byte-by-byte comparison reverses e.g.
///   `[00 7f]` (127) vs `[00 80]` (128)) and `FLOAT16` / `UTF8` / `BINARY`.
/// - Unsigned integer annotations (`UINT_8`/`16`/`32`/`64`).
/// - `INT96`, `INTERVAL`, and undefined sort orders.
pub(crate) fn legacy_signed_order_matches(descr: &ColumnDescriptor) -> bool {
    if has_undefined_order(descr) {
        return false;
    }
    match descr.physical_type() {
        PhysicalType::BOOLEAN | PhysicalType::FLOAT | PhysicalType::DOUBLE => true,
        PhysicalType::INT32 | PhysicalType::INT64 => descr.sort_order() == SortOrder::SIGNED,
        PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY | PhysicalType::INT96 => {
            false
        }
    }
}

/// Determines the trusted [`TrustedOrder`] for a specific row-group
/// [`Statistics`] instance under `policy`.
pub(crate) fn trusted_order_for_stats(
    file_meta: &FileMetaData,
    leaf: usize,
    descr: &ColumnDescriptor,
    stats: &Statistics,
    policy: StatisticsTrustPolicy,
) -> Option<TrustedOrder> {
    if has_undefined_order(descr) {
        return None;
    }
    if stats.min_max_encoding().writes_current() {
        return modern_column_order(file_meta, leaf, descr);
    }

    // `MinMaxEncoding::DeprecatedOnly` (Thrift fields 1/2):
    // 1. PARQUET-251 / PARQUET-297 writer buffer-reuse corruption check.
    //    Must run BEFORE the PARQUET-1026 `min == max` exception because
    //    in-place buffer reuse can make corrupted `min` and `max` equal.
    if policy == StatisticsTrustPolicy::SpecCompliant
        && file_meta
            .writer_version()
            .writes_corrupt_binary_min_max(descr.physical_type())
    {
        return None;
    }

    let type_defined_sort = ColumnOrder::sort_order_for_type(
        descr.logical_type(),
        descr.converted_type(),
        descr.physical_type(),
        true,
    );

    // 2. PARQUET-686 legacy signed comparison allowlist.
    if legacy_signed_order_matches(descr) {
        return Some(TrustedOrder::TypeDefined(type_defined_sort));
    }

    // 3. PARQUET-1026 exception: when raw `min == max` on a column with a
    //    defined sort order that passed writer corruption guards, all non-null
    //    values are identical so comparison order does not matter.
    if let (Some(min_b), Some(max_b)) = (stats.min_bytes(), stats.max_bytes())
        && min_b == max_b
    {
        return Some(TrustedOrder::TypeDefined(type_defined_sort));
    }

    None
}

/// Column-level trust summary for [`StatisticsConverter::min_max_trusted`].
///
/// Returns `false` when no row group or page index min/max for this column can
/// be trusted under `policy` (guaranteeing that `row_group_mins`/`maxes` and
/// `page_mins`/`maxes` are all NULL whenever this returns `false`).
pub(crate) fn column_min_max_trusted(
    file_meta: &FileMetaData,
    row_groups: &[par1_format::metadata::RowGroupMetaData],
    leaf: usize,
    descr: &ColumnDescriptor,
    policy: StatisticsTrustPolicy,
) -> bool {
    if has_undefined_order(descr) {
        return false;
    }
    if modern_column_order(file_meta, leaf, descr).is_some() {
        return true;
    }
    // No trusted modern column_order: check whether deprecated stats are trusted.
    if policy == StatisticsTrustPolicy::SpecCompliant
        && file_meta
            .writer_version()
            .writes_corrupt_binary_min_max(descr.physical_type())
    {
        return false;
    }
    if legacy_signed_order_matches(descr) {
        return true;
    }
    // Otherwise only PARQUET-1026 (`min == max`) on an existing RG can be trusted.
    row_groups.iter().any(|rg| {
        rg.get_column(leaf).is_some_and(|chunk| {
            chunk.statistics().is_some_and(|s| {
                s.min_max_encoding() == MinMaxEncoding::DeprecatedOnly
                    && matches!(
                        (s.min_bytes(), s.max_bytes()),
                        (Some(min_b), Some(max_b)) if min_b == max_b
                    )
            })
        })
    })
}

/// Resolves and validates statistics for one row-group column chunk.
pub(crate) fn resolve_row_group_stats<'a>(
    file_meta: &FileMetaData,
    leaf: usize,
    descr: &ColumnDescriptor,
    chunk: ColumnChunkRef<'a>,
    policy: StatisticsTrustPolicy,
) -> ResolvedStats<'a> {
    let is_float = is_float_column(descr);
    let num_values = u64::try_from(chunk.num_values()).ok();
    let Some(stats) = chunk.statistics() else {
        return ResolvedStats {
            num_values,
            ..ResolvedStats::unknown(is_float)
        };
    };

    let mut out =
        ResolvedStats::of_counts(is_float, num_values, stats.null_count(), stats.nan_count());
    if out.all_null {
        return out;
    }

    let order = trusted_order_for_stats(file_meta, leaf, descr, stats, policy);
    if let Some(order) = order {
        apply_bounds(descr, order, stats.min_bytes(), stats.max_bytes(), &mut out);
    }
    out
}

/// Resolves and validates statistics for page `page_idx` of a [`ColumnIndex`].
pub(crate) fn resolve_page_stats<'a>(
    file_meta: &FileMetaData,
    leaf: usize,
    descr: &ColumnDescriptor,
    column_index: &'a ColumnIndex,
    page_idx: usize,
    page_value_count: Option<u64>,
) -> ResolvedStats<'a> {
    let is_float = is_float_column(descr);
    let is_null_page = column_index.is_null_page(page_idx);
    let null_count = column_index
        .null_counts()
        .and_then(|cs| cs.get(page_idx).copied())
        .and_then(|c| u64::try_from(c).ok());
    let nan_count = column_index
        .nan_counts()
        .and_then(|cs| cs.get(page_idx).copied())
        .and_then(|c| u64::try_from(c).ok());

    let mut out = ResolvedStats::of_counts(is_float, page_value_count, null_count, nan_count);
    out.all_null |= is_null_page;
    if out.all_null {
        return out;
    }

    // ColumnIndex always uses modern footer `column_orders`.
    if let Some(order) = modern_column_order(file_meta, leaf, descr) {
        apply_bounds(
            descr,
            order,
            column_index.min_value(page_idx),
            column_index.max_value(page_idx),
            &mut out,
        );
    }
    out
}

/// Decodes, validates (`FLBA` length, `min <= max`, float `NaN`/`±0.0`), and
/// populates bound fields on `out`.
fn apply_bounds<'a>(
    descr: &ColumnDescriptor,
    order: TrustedOrder,
    raw_min: Option<&'a [u8]>,
    raw_max: Option<&'a [u8]>,
    out: &mut ResolvedStats<'a>,
) {
    let min_val = raw_min.and_then(|b| decode_stat_bytes(descr, b));
    let max_val = raw_max.and_then(|b| decode_stat_bytes(descr, b));

    // If a raw bound was present but failed decoding (e.g. truncated width or
    // wrong FLBA length), discard both bounds conservatively.
    if (raw_min.is_some() && min_val.is_none()) || (raw_max.is_some() && max_val.is_none()) {
        return;
    }

    // Float-specific NaN / ±0.0 validation and normalization.
    if is_float_column(descr) {
        apply_float_bounds(order, min_val, max_val, out);
        return;
    }

    // Non-float `min <= max` check.
    if let (Some(mn), Some(mx)) = (min_val, max_val)
        && cmp_non_float_bounds(mn, mx) == Ordering::Greater
    {
        return;
    }

    out.min = min_val;
    out.max = max_val;
    out.converter_min = min_val;
    out.converter_max = max_val;
}

/// Floating-point bound operations shared across `F16`, `f32`, and `f64`.
trait FloatBound: Copy + PartialOrd {
    const ZERO: Self;
    const NEG_ZERO: Self;

    fn is_nan(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn total_cmp(&self, other: &Self) -> Ordering;
    fn from_stat(value: StatValueRef<'_>) -> Option<Self>;
    fn into_stat<'a>(self) -> StatValueRef<'a>;
}

macro_rules! impl_float_bound {
    ($float:ty, $variant:ident, $of_bound:ident, $zero:expr, $neg_zero:expr) => {
        impl FloatBound for $float {
            const ZERO: Self = $zero;
            const NEG_ZERO: Self = $neg_zero;

            #[inline]
            fn is_nan(self) -> bool {
                <$float>::is_nan(self)
            }

            #[inline]
            fn is_sign_negative(self) -> bool {
                <$float>::is_sign_negative(self)
            }

            #[inline]
            fn total_cmp(&self, other: &Self) -> Ordering {
                <$float>::total_cmp(self, other)
            }

            #[inline]
            fn from_stat(value: StatValueRef<'_>) -> Option<Self> {
                value.$of_bound()
            }

            #[inline]
            fn into_stat<'a>(self) -> StatValueRef<'a> {
                StatValueRef::$variant(self)
            }
        }
    };
}

impl_float_bound!(F16, Float16, as_f16, F16::ZERO, F16::NEG_ZERO);
impl_float_bound!(f32, Float32, as_f32, 0.0, -0.0);
impl_float_bound!(f64, Float64, as_f64, 0.0, -0.0);

fn apply_float_bounds<'a>(
    order: TrustedOrder,
    min_val: Option<StatValueRef<'a>>,
    max_val: Option<StatValueRef<'a>>,
    out: &mut ResolvedStats<'a>,
) {
    match min_val.or(max_val) {
        Some(StatValueRef::Float16(_)) => {
            apply_typed_float_bounds::<F16>(order, min_val, max_val, out)
        }
        Some(StatValueRef::Float32(_)) => {
            apply_typed_float_bounds::<f32>(order, min_val, max_val, out)
        }
        Some(StatValueRef::Float64(_)) => {
            apply_typed_float_bounds::<f64>(order, min_val, max_val, out)
        }
        _ => {}
    }
}

fn float_bounds_ordered<T: FloatBound>(
    min_val: StatValueRef<'_>,
    max_val: StatValueRef<'_>,
    ieee_total: bool,
) -> bool {
    let (Some(mn), Some(mx)) = (T::from_stat(min_val), T::from_stat(max_val)) else {
        return false;
    };
    if ieee_total {
        mn.total_cmp(&mx) != Ordering::Greater
    } else {
        !mn.is_nan() && !mx.is_nan() && mn <= mx
    }
}

fn apply_typed_float_bounds<'a, T: FloatBound>(
    order: TrustedOrder,
    min_val: Option<StatValueRef<'a>>,
    max_val: Option<StatValueRef<'a>>,
    out: &mut ResolvedStats<'a>,
) {
    let (min_v, max_v) = (
        min_val.and_then(T::from_stat),
        max_val.and_then(T::from_stat),
    );
    // A bound of another type than `T`: neither bound is trusted.
    if min_v.is_some() != min_val.is_some() || max_v.is_some() != max_val.is_some() {
        return;
    }
    match order {
        TrustedOrder::TypeDefined(_) => {
            // TYPE_DEFINED_ORDER forbids NaN in min or max.
            if min_v.is_some_and(T::is_nan) || max_v.is_some_and(T::is_nan) {
                return;
            }
            if let (Some(mn), Some(mx)) = (min_v, max_v)
                && mn > mx
            {
                return;
            }
            // Widen min == +0.0 -> -0.0 and max == -0.0 -> +0.0 per Parquet spec.
            let norm_min = min_v.map(|v| {
                if v == T::ZERO && !v.is_sign_negative() {
                    out.min_synthesized = true;
                    T::NEG_ZERO
                } else {
                    v
                }
            });
            let norm_max = max_v.map(|v| {
                if v == T::ZERO && v.is_sign_negative() {
                    out.max_synthesized = true;
                    T::ZERO
                } else {
                    v
                }
            });
            out.min = norm_min.map(T::into_stat);
            out.max = norm_max.map(T::into_stat);
            out.converter_min = out.min;
            out.converter_max = out.max;
        }
        TrustedOrder::IeeeTotalOrder => {
            if let (Some(mn), Some(mx)) = (min_v, max_v)
                && mn.total_cmp(&mx) == Ordering::Greater
            {
                return;
            }
            out.converter_min = min_v.map(T::into_stat);
            out.converter_max = max_v.map(T::into_stat);
            // In IEEE 754 total order:
            //   -NaN < -inf < ... < -0.0 < +0.0 < ... < +inf < +NaN.
            // If min or max is NaN, at least one NaN exists (do not trust a
            // contradictory `nan_count == Some(0)`). Conversely, if both min
            // and max are non-NaN under total order, every non-null value lies
            // between them, proving zero NaNs.
            let min_is_nan = min_v.is_some_and(T::is_nan);
            let max_is_nan = max_v.is_some_and(T::is_nan);
            if (min_is_nan || max_is_nan) && out.nan_count == Some(0) {
                out.nan_count = None;
            } else if min_v.is_some()
                && max_v.is_some()
                && !min_is_nan
                && !max_is_nan
                && out.nan_count.is_none()
            {
                out.nan_count = Some(0);
            }
            // If min is +NaN (every value >= +NaN) or max is -NaN (every value <= -NaN),
            // every non-null value is NaN.
            if min_v.is_some_and(|v| v.is_nan() && !v.is_sign_negative())
                || max_v.is_some_and(|v| v.is_nan() && v.is_sign_negative())
            {
                out.all_non_null_are_nan = true;
                return;
            }
            // If min is -NaN, finite/inf values down to -inf may exist, so
            // regular-value lower bound is unknown; similarly +NaN upper bound.
            out.min = min_v.filter(|&v| !v.is_nan()).map(T::into_stat);
            out.max = max_v.filter(|&v| !v.is_nan()).map(T::into_stat);
        }
    }
}

/// Validates that a non-null `ColumnIndex` page's raw `min_b` and `max_b`
/// payloads match `descr`'s width and encoding rules and, for columns with a
/// defined ordering, satisfy `min <= max` (rejecting `NaN` floats unless
/// `ieee_total` is `true`).
pub(crate) fn validate_stat_bounds(
    descr: &ColumnDescriptor,
    min_b: &[u8],
    max_b: &[u8],
    ieee_total: bool,
) -> bool {
    if descr.physical_type() == PhysicalType::INT96 {
        return min_b.len() == 12 && max_b.len() == 12;
    }
    let (Some(min_val), Some(max_val)) = (
        decode_stat_bytes(descr, min_b),
        decode_stat_bytes(descr, max_b),
    ) else {
        return false;
    };
    if has_undefined_order(descr) {
        return true;
    }
    match min_val {
        StatValueRef::Float16(_) => float_bounds_ordered::<F16>(min_val, max_val, ieee_total),
        StatValueRef::Float32(_) => float_bounds_ordered::<f32>(min_val, max_val, ieee_total),
        StatValueRef::Float64(_) => float_bounds_ordered::<f64>(min_val, max_val, ieee_total),
        _ => cmp_non_float_bounds(min_val, max_val) != Ordering::Greater,
    }
}

/// Decodes raw Parquet statistics bytes into a typed [`StatValueRef`],
/// validating byte width (including `FIXED_LEN_BYTE_ARRAY` declared length)
/// and handling empty `BYTE_ARRAY` decimals as `0`.
pub(crate) fn decode_stat_bytes<'a>(
    descr: &ColumnDescriptor,
    bytes: &'a [u8],
) -> Option<StatValueRef<'a>> {
    let is_decimal = is_decimal_column(descr);
    let sort = descr.sort_order();

    match descr.physical_type() {
        PhysicalType::BOOLEAN => {
            if bytes.len() != 1 {
                return None;
            }
            Some(StatValueRef::Bool(bytes[0] != 0))
        }
        PhysicalType::INT32 => {
            let arr: [u8; 4] = bytes.try_into().ok()?;
            let v = i32::from_le_bytes(arr);
            if is_decimal {
                Some(StatValueRef::Decimal(Int256::from_i128(i128::from(v))))
            } else if sort == SortOrder::UNSIGNED {
                Some(StatValueRef::UInt32(u32::from_le_bytes(arr)))
            } else {
                Some(StatValueRef::Int32(v))
            }
        }
        PhysicalType::INT64 => {
            let arr: [u8; 8] = bytes.try_into().ok()?;
            let v = i64::from_le_bytes(arr);
            if is_decimal {
                Some(StatValueRef::Decimal(Int256::from_i128(i128::from(v))))
            } else if sort == SortOrder::UNSIGNED {
                Some(StatValueRef::UInt64(u64::from_le_bytes(arr)))
            } else {
                Some(StatValueRef::Int64(v))
            }
        }
        PhysicalType::FLOAT => {
            let arr: [u8; 4] = bytes.try_into().ok()?;
            Some(StatValueRef::Float32(f32::from_le_bytes(arr)))
        }
        PhysicalType::DOUBLE => {
            let arr: [u8; 8] = bytes.try_into().ok()?;
            Some(StatValueRef::Float64(f64::from_le_bytes(arr)))
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let expected_len = usize::try_from(descr.type_length()?).ok()?;
            if expected_len == 0 || bytes.len() != expected_len {
                return None;
            }
            if matches!(descr.logical_type(), Some(LogicalType::Float16)) && expected_len == 2 {
                Some(StatValueRef::Float16(F16::from_le_bytes([
                    bytes[0], bytes[1],
                ])))
            } else if is_decimal {
                Int256::from_be_signed(bytes).map(StatValueRef::Decimal)
            } else {
                Some(StatValueRef::Bytes(bytes))
            }
        }
        PhysicalType::BYTE_ARRAY => {
            if is_decimal {
                Int256::from_be_signed(bytes).map(StatValueRef::Decimal)
            } else {
                Some(StatValueRef::Bytes(bytes))
            }
        }
        PhysicalType::INT96 => None,
    }
}

fn cmp_non_float_bounds(a: StatValueRef<'_>, b: StatValueRef<'_>) -> Ordering {
    match (a, b) {
        (StatValueRef::Bool(x), StatValueRef::Bool(y)) => x.cmp(&y),
        (StatValueRef::Int32(x), StatValueRef::Int32(y)) => x.cmp(&y),
        (StatValueRef::Int64(x), StatValueRef::Int64(y)) => x.cmp(&y),
        (StatValueRef::UInt32(x), StatValueRef::UInt32(y)) => x.cmp(&y),
        (StatValueRef::UInt64(x), StatValueRef::UInt64(y)) => x.cmp(&y),
        (StatValueRef::Decimal(x), StatValueRef::Decimal(y)) => x.cmp(&y),
        (StatValueRef::Bytes(x), StatValueRef::Bytes(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}
