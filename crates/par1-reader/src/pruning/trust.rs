//! Shared Parquet statistics trust validation and typed bound decoding.
//!
//! Used by both the public [`StatisticsConverter`](super::StatisticsConverter)
//! and internal row-group/page pruning so both enforce identical rules for
//! footer `column_orders`, legacy `PARQUET-251`/`297`/`686`/`1026` bounds,
//! `FIXED_LEN_BYTE_ARRAY` widths, variable-length `BYTE_ARRAY` decimals,
//! `min <= max` sanity, and floating-point `NaN`/`±0.0` normalization.

use std::cmp::Ordering;

use arrow_buffer::i256;
use par1_format::metadata::{ColumnChunkMetaData, ColumnIndex, FileMetaData};
use par1_format::schema::ColumnDescriptor;
use par1_format::statistics::{MinMaxEncoding, Statistics};
use par1_format::types::{
    ColumnOrder, ConvertedType, LogicalType, SortOrder, Type as PhysicalType,
};

use super::StatisticsTrustPolicy;
use crate::filter::compile::F16;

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
    Decimal(i256),
    /// Unsigned byte-ordered `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`.
    Bytes(&'a [u8]),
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
}

/// Whether `descr` is a floating-point Parquet column (`FLOAT`, `DOUBLE`, or
/// `FIXED_LEN_BYTE_ARRAY(2)` annotated with `FLOAT16`).
#[inline]
pub(crate) fn is_float_column(descr: &ColumnDescriptor) -> bool {
    match descr.physical_type() {
        PhysicalType::FLOAT | PhysicalType::DOUBLE => true,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            matches!(descr.logical_type(), Some(LogicalType::Float16))
                && descr.type_length() == Some(2)
        }
        _ => false,
    }
}

/// Whether `descr` is a `DECIMAL` column (by `LogicalType` or `ConvertedType`).
#[inline]
pub(crate) fn is_decimal_column(descr: &ColumnDescriptor) -> bool {
    matches!(descr.logical_type(), Some(LogicalType::Decimal(_)))
        || descr.converted_type() == Some(ConvertedType::DECIMAL)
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
        rg.columns.get(leaf).is_some_and(|chunk| {
            chunk.statistics.as_ref().is_some_and(|s| {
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
    chunk: &'a ColumnChunkMetaData,
    policy: StatisticsTrustPolicy,
) -> ResolvedStats<'a> {
    let is_float = is_float_column(descr);
    let num_values = u64::try_from(chunk.num_values).ok();
    let Some(stats) = chunk.statistics.as_ref() else {
        return ResolvedStats {
            num_values,
            ..ResolvedStats::unknown(is_float)
        };
    };

    let null_count = stats.null_count();
    let all_null = match (num_values, null_count) {
        (Some(nv), Some(nc)) if nv > 0 => nc >= nv,
        _ => false,
    };

    let nan_count = if is_float { stats.nan_count() } else { Some(0) };
    let mut all_non_null_are_nan = false;
    if is_float && let (Some(nv), Some(nc), Some(nans)) = (num_values, null_count, nan_count) {
        let non_null = nv.saturating_sub(nc);
        if non_null > 0 && nans >= non_null {
            all_non_null_are_nan = true;
        }
    }

    let order = trusted_order_for_stats(file_meta, leaf, descr, stats, policy);
    let mut out = ResolvedStats {
        num_values,
        null_count,
        all_null,
        nan_count,
        all_non_null_are_nan,
        min: None,
        max: None,
        converter_min: None,
        converter_max: None,
        min_synthesized: false,
        max_synthesized: false,
    };

    if all_null {
        return out;
    }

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
    let all_null = is_null_page
        || match (page_value_count, null_count) {
            (Some(nv), Some(nc)) if nv > 0 => nc >= nv,
            _ => false,
        };
    let nan_count = if is_float {
        column_index
            .nan_counts()
            .and_then(|cs| cs.get(page_idx).copied())
            .and_then(|c| u64::try_from(c).ok())
    } else {
        Some(0)
    };
    let mut all_non_null_are_nan = false;
    if is_float && let (Some(nv), Some(nc), Some(nans)) = (page_value_count, null_count, nan_count)
    {
        let non_null = nv.saturating_sub(nc);
        if non_null > 0 && nans >= non_null {
            all_non_null_are_nan = true;
        }
    }

    let mut out = ResolvedStats {
        num_values: page_value_count,
        null_count,
        all_null,
        nan_count,
        all_non_null_are_nan,
        min: None,
        max: None,
        converter_min: None,
        converter_max: None,
        min_synthesized: false,
        max_synthesized: false,
    };

    if all_null {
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

fn apply_float_bounds<'a>(
    order: TrustedOrder,
    min_val: Option<StatValueRef<'a>>,
    max_val: Option<StatValueRef<'a>>,
    out: &mut ResolvedStats<'a>,
) {
    match (min_val, max_val) {
        (None, None) => {}
        (Some(StatValueRef::Float16(mn)), Some(StatValueRef::Float16(mx))) => {
            apply_typed_float_bounds(
                order,
                Some(mn),
                Some(mx),
                F16::is_nan,
                F16::is_sign_negative,
                F16::is_sign_positive,
                |v| v == F16::ZERO,
                F16::NEG_ZERO,
                F16::ZERO,
                F16::total_cmp,
                StatValueRef::Float16,
                out,
            );
        }
        (Some(StatValueRef::Float16(mn)), None) => {
            apply_typed_float_bounds(
                order,
                Some(mn),
                None,
                F16::is_nan,
                F16::is_sign_negative,
                F16::is_sign_positive,
                |v| v == F16::ZERO,
                F16::NEG_ZERO,
                F16::ZERO,
                F16::total_cmp,
                StatValueRef::Float16,
                out,
            );
        }
        (None, Some(StatValueRef::Float16(mx))) => {
            apply_typed_float_bounds(
                order,
                None,
                Some(mx),
                F16::is_nan,
                F16::is_sign_negative,
                F16::is_sign_positive,
                |v| v == F16::ZERO,
                F16::NEG_ZERO,
                F16::ZERO,
                F16::total_cmp,
                StatValueRef::Float16,
                out,
            );
        }
        (Some(StatValueRef::Float32(mn)), Some(StatValueRef::Float32(mx))) => {
            apply_typed_float_bounds(
                order,
                Some(mn),
                Some(mx),
                f32::is_nan,
                f32::is_sign_negative,
                f32::is_sign_positive,
                |v| v == 0.0,
                -0.0_f32,
                0.0_f32,
                f32::total_cmp,
                StatValueRef::Float32,
                out,
            );
        }
        (Some(StatValueRef::Float32(mn)), None) => {
            apply_typed_float_bounds(
                order,
                Some(mn),
                None,
                f32::is_nan,
                f32::is_sign_negative,
                f32::is_sign_positive,
                |v| v == 0.0,
                -0.0_f32,
                0.0_f32,
                f32::total_cmp,
                StatValueRef::Float32,
                out,
            );
        }
        (None, Some(StatValueRef::Float32(mx))) => {
            apply_typed_float_bounds(
                order,
                None,
                Some(mx),
                f32::is_nan,
                f32::is_sign_negative,
                f32::is_sign_positive,
                |v| v == 0.0,
                -0.0_f32,
                0.0_f32,
                f32::total_cmp,
                StatValueRef::Float32,
                out,
            );
        }
        (Some(StatValueRef::Float64(mn)), Some(StatValueRef::Float64(mx))) => {
            apply_typed_float_bounds(
                order,
                Some(mn),
                Some(mx),
                f64::is_nan,
                f64::is_sign_negative,
                f64::is_sign_positive,
                |v| v == 0.0,
                -0.0_f64,
                0.0_f64,
                f64::total_cmp,
                StatValueRef::Float64,
                out,
            );
        }
        (Some(StatValueRef::Float64(mn)), None) => {
            apply_typed_float_bounds(
                order,
                Some(mn),
                None,
                f64::is_nan,
                f64::is_sign_negative,
                f64::is_sign_positive,
                |v| v == 0.0,
                -0.0_f64,
                0.0_f64,
                f64::total_cmp,
                StatValueRef::Float64,
                out,
            );
        }
        (None, Some(StatValueRef::Float64(mx))) => {
            apply_typed_float_bounds(
                order,
                None,
                Some(mx),
                f64::is_nan,
                f64::is_sign_negative,
                f64::is_sign_positive,
                |v| v == 0.0,
                -0.0_f64,
                0.0_f64,
                f64::total_cmp,
                StatValueRef::Float64,
                out,
            );
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared generic helper for f16/f32/f64 float bound validation"
)]
fn apply_typed_float_bounds<'a, T: Copy + PartialOrd>(
    order: TrustedOrder,
    min_v: Option<T>,
    max_v: Option<T>,
    is_nan: fn(T) -> bool,
    is_neg: fn(T) -> bool,
    is_pos: fn(T) -> bool,
    is_zero: fn(T) -> bool,
    neg_zero: T,
    pos_zero: T,
    total_cmp: fn(&T, &T) -> Ordering,
    wrap: fn(T) -> StatValueRef<'a>,
    out: &mut ResolvedStats<'a>,
) {
    match order {
        TrustedOrder::TypeDefined(_) => {
            // TYPE_DEFINED_ORDER forbids NaN in min or max.
            if min_v.is_some_and(is_nan) || max_v.is_some_and(is_nan) {
                return;
            }
            if let (Some(mn), Some(mx)) = (min_v, max_v)
                && mn > mx
            {
                return;
            }
            // Widen min == +0.0 -> -0.0 and max == -0.0 -> +0.0 per Parquet spec.
            let norm_min = min_v.map(|v| {
                if is_zero(v) && is_pos(v) {
                    out.min_synthesized = true;
                    neg_zero
                } else {
                    v
                }
            });
            let norm_max = max_v.map(|v| {
                if is_zero(v) && is_neg(v) {
                    out.max_synthesized = true;
                    pos_zero
                } else {
                    v
                }
            });
            out.min = norm_min.map(wrap);
            out.max = norm_max.map(wrap);
            out.converter_min = out.min;
            out.converter_max = out.max;
        }
        TrustedOrder::IeeeTotalOrder => {
            if let (Some(mn), Some(mx)) = (min_v, max_v)
                && total_cmp(&mn, &mx) == Ordering::Greater
            {
                return;
            }
            out.converter_min = min_v.map(wrap);
            out.converter_max = max_v.map(wrap);
            // In IEEE 754 total order:
            //   -NaN < -inf < ... < -0.0 < +0.0 < ... < +inf < +NaN.
            // If min or max is NaN, at least one NaN exists (do not trust a
            // contradictory `nan_count == Some(0)`). Conversely, if both min
            // and max are non-NaN under total order, every non-null value lies
            // between them, proving zero NaNs.
            let min_is_nan = min_v.is_some_and(is_nan);
            let max_is_nan = max_v.is_some_and(is_nan);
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
            if min_v.is_some_and(|v| is_nan(v) && is_pos(v))
                || max_v.is_some_and(|v| is_nan(v) && is_neg(v))
            {
                out.all_non_null_are_nan = true;
                return;
            }
            // If min is -NaN, finite/inf values down to -inf may exist, so
            // regular-value lower bound is unknown; similarly +NaN upper bound.
            out.min = min_v.filter(|&v| !is_nan(v)).map(wrap);
            out.max = max_v.filter(|&v| !is_nan(v)).map(wrap);
        }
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
                Some(StatValueRef::Decimal(i256::from_i128(i128::from(v))))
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
                Some(StatValueRef::Decimal(i256::from_i128(i128::from(v))))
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
                decode_be_signed_i256(bytes).map(StatValueRef::Decimal)
            } else {
                Some(StatValueRef::Bytes(bytes))
            }
        }
        PhysicalType::BYTE_ARRAY => {
            if is_decimal {
                decode_be_signed_i256(bytes).map(StatValueRef::Decimal)
            } else {
                Some(StatValueRef::Bytes(bytes))
            }
        }
        PhysicalType::INT96 => None,
    }
}

/// Decodes a signed two's-complement big-endian byte slice into `i256`.
///
/// An empty byte slice represents `0` (guarding against `bytes[0]` panics on
/// empty `BYTE_ARRAY` decimals). Returns `None` if the value overflows `i256`.
pub(crate) fn decode_be_signed_i256(bytes: &[u8]) -> Option<i256> {
    if bytes.is_empty() {
        return Some(i256::ZERO);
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
        return None;
    }
    let mut buf = [pad; 32];
    buf[32 - trimmed.len()..].copy_from_slice(trimmed);
    Some(i256::from_be_bytes(buf))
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
