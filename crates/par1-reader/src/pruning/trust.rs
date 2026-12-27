//! Shared Parquet statistics trust validation and typed bound decoding.
//!
//! Used by both the public [`StatisticsConverter`](super::StatisticsConverter)
//! and internal row-group/page pruning so both enforce identical rules for
//! footer `column_orders`, legacy `PARQUET-251`/`297`/`686`/`1026` bounds,
//! `FIXED_LEN_BYTE_ARRAY` widths, variable-length `BYTE_ARRAY` decimals,
//! `min <= max` sanity, and floating-point `NaN`/`±0.0` normalization.

use std::cmp::Ordering;

use par1_format::geospatial::GeospatialStatistics;
use par1_format::metadata::{ColumnChunk, ColumnIndex, FileProperties, FooterView};
use par1_format::schema::ColumnDescriptor;
use par1_format::statistics::{MinMaxEncoding, Statistics};
use par1_format::types::{ColumnOrder, PhysicalType, SortOrder};

use super::StatisticsTrustPolicy;
use crate::stat_bounds::{
    FloatBound, cmp_non_float_bounds, flba_bounds_consistent, has_undefined_order, is_float_column,
    is_plain_flba,
};
pub(crate) use crate::stat_bounds::{StatValueRef, decode_stat_bytes};
use par1_format::F16;

/// Validated ordering contract governing a column's `min`/`max` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrustedOrder {
    /// Parquet `TYPE_DEFINED_ORDER` (or validated legacy signed order): for
    /// floating-point columns, `NaN` is forbidden as min/max and `+0.0` min /
    /// `-0.0` max are widened to `-0.0` / `+0.0`.
    TypeDefined(SortOrder),
    /// Parquet `IEEE_754_TOTAL_ORDER` (floating-point columns only): orders
    /// values by IEEE 754 `totalOrder` (`-0.0 < +0.0`), excluding `NaN` from
    /// `min`/`max` whenever any non-`NaN` value exists, and storing extreme
    /// `NaN` bounds only when every non-NULL value is `NaN`.
    IeeeTotalOrder,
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
    /// `true` when `min` is guaranteed inexact (widened from `+0.0` to `-0.0`
    /// under `TYPE_DEFINED_ORDER`, or prefix-truncated below `type_length` on
    /// plain `FIXED_LEN_BYTE_ARRAY`).
    pub(crate) min_synthesized: bool,
    /// `true` when `max` is guaranteed inexact (widened from `-0.0` to `+0.0`
    /// under `TYPE_DEFINED_ORDER`, or prefix-truncated below `type_length` on
    /// plain `FIXED_LEN_BYTE_ARRAY`).
    pub(crate) max_synthesized: bool,
    /// Optional row-group column-chunk geospatial statistics (`None` for pages).
    pub(crate) geo_stats: Option<&'a GeospatialStatistics>,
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
            geo_stats: None,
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
        let (null_count, all_null) = match (num_values, null_count) {
            (Some(nv), Some(nc)) if nc > nv => (None, false),
            (Some(nv), Some(nc)) if nv > 0 && nc == nv => (Some(nc), true),
            (_, nc) => (nc, false),
        };
        let nan_count = if !is_float {
            Some(0)
        } else if nan_count_exceeds_capacity(num_values, null_count, nan_count) {
            None
        } else {
            nan_count
        };
        let all_non_null_are_nan = is_float
            && match (num_values, null_count, nan_count) {
                (Some(nv), Some(nc), Some(nans)) => {
                    let non_null = nv.saturating_sub(nc);
                    non_null > 0 && nans == non_null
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

/// Returns `true` iff `nan_count` exceeds the maximum possible non-NULL values
/// (`num_values - null_count`, or `num_values` when `null_count` is unknown).
fn nan_count_exceeds_capacity(
    num_values: Option<u64>,
    null_count: Option<u64>,
    nan_count: Option<u64>,
) -> bool {
    match (num_values, null_count, nan_count) {
        (Some(nv), Some(nc), Some(nans)) => nans > nv.saturating_sub(nc),
        (Some(nv), None, Some(nans)) => nans > nv,
        _ => false,
    }
}

/// Returns the trusted [`TrustedOrder`] for modern statistics (`min_value` /
/// `max_value` and `ColumnIndex`) by checking the actual footer
/// `FileMetaData.column_orders` (never substituting `descr.sort_order()` when
/// footer `column_orders` is absent).
pub(crate) fn modern_column_order(
    file_meta: &FileProperties,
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
    file_meta: &FileProperties,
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

/// Column-level trust summary for
/// [`StatisticsConverter::min_max_trusted`](super::StatisticsConverter::min_max_trusted).
///
/// Returns `false` when no row group or page index min/max for this column can
/// be trusted under `policy` (guaranteeing that `row_group_mins`/`maxes` and
/// `page_mins`/`maxes` are all NULL whenever this returns `false`).
pub(crate) fn column_min_max_trusted(
    footer: FooterView<'_>,
    leaf: usize,
    descr: &ColumnDescriptor,
    policy: StatisticsTrustPolicy,
) -> bool {
    let file_meta = footer.properties();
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
    (0..footer.num_row_groups()).any(|rg| {
        let rg_view = footer.row_group(rg);
        leaf < rg_view.num_columns()
            && rg_view.try_column(leaf).is_ok_and(|chunk| {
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
    file_meta: &FileProperties,
    leaf: usize,
    descr: &ColumnDescriptor,
    chunk: &'a ColumnChunk<'_>,
    policy: StatisticsTrustPolicy,
) -> ResolvedStats<'a> {
    let is_float = is_float_column(descr);
    let is_required = descr.max_def_level() == 0;
    let num_values = u64::try_from(chunk.num_values()).ok();
    let geo_stats = chunk.geospatial_statistics();
    let Some(stats) = chunk.statistics() else {
        return ResolvedStats {
            num_values,
            null_count: is_required.then_some(0),
            geo_stats,
            ..ResolvedStats::unknown(is_float)
        };
    };

    // A leaf with `max_def_level == 0` has no definition levels and cannot
    // contain NULLs. Any non-zero `null_count` marks this `Statistics` struct
    // corrupt, so keep `null_count = Some(0)` and drop its bounds and `nan_count`.
    let raw_null_count = stats.null_count();
    if is_required && raw_null_count.is_some_and(|nc| nc > 0) {
        return ResolvedStats {
            num_values,
            null_count: Some(0),
            geo_stats,
            ..ResolvedStats::unknown(is_float)
        };
    }

    if !is_required && matches!((num_values, raw_null_count), (Some(nv), Some(nc)) if nc > nv) {
        // Impossible `null_count > num_values`; fail closed on the chunk's
        // statistics (including geospatial statistics).
        return ResolvedStats {
            num_values,
            ..ResolvedStats::unknown(is_float)
        };
    }

    let null_count = if is_required { Some(0) } else { raw_null_count };
    let raw_nan_count = stats.nan_count();
    if is_float && nan_count_exceeds_capacity(num_values, null_count, raw_nan_count) {
        return ResolvedStats {
            num_values,
            null_count: is_required.then_some(0),
            geo_stats,
            ..ResolvedStats::unknown(is_float)
        };
    }

    let mut out = ResolvedStats::of_counts(is_float, num_values, null_count, raw_nan_count);
    if out.all_null && geo_stats.is_some_and(|g| !g.is_empty()) {
        // Contradictory metadata: Statistics claims every value is NULL while
        // GeospatialStatistics records non-null geospatial metadata. Fail
        // closed on both payloads.
        return ResolvedStats {
            num_values,
            ..ResolvedStats::unknown(is_float)
        };
    }
    out.geo_stats = geo_stats;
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
    file_meta: &FileProperties,
    leaf: usize,
    descr: &ColumnDescriptor,
    column_index: &'a ColumnIndex,
    page_idx: usize,
    page_value_count: Option<u64>,
) -> ResolvedStats<'a> {
    let is_float = is_float_column(descr);
    let is_required = descr.max_def_level() == 0;
    let is_null_page = column_index.is_null_page(page_idx);
    let raw_null_i64 = column_index
        .null_counts()
        .and_then(|cs| cs.get(page_idx).copied());
    let raw_null_count = raw_null_i64.and_then(|c| u64::try_from(c).ok());
    let raw_nan_i64 = column_index
        .nan_counts()
        .and_then(|cs| cs.get(page_idx).copied());
    let nan_count = raw_nan_i64.and_then(|c| u64::try_from(c).ok());

    // A leaf with `max_def_level == 0` cannot contain NULLs; treat any
    // `null_pages[i] == true` or non-zero `null_counts[i]` as corrupt page
    // statistics and drop its bounds and `nan_count`.
    if is_required && (is_null_page || raw_null_i64.is_some_and(|nc| nc != 0)) {
        return ResolvedStats {
            num_values: page_value_count,
            null_count: Some(0),
            ..ResolvedStats::unknown(is_float)
        };
    }

    if !is_required
        && (raw_null_i64.is_some_and(|nc| nc < 0)
            || matches!((page_value_count, raw_null_count), (Some(nv), Some(nc)) if nc > nv)
            || (is_null_page
                && matches!((page_value_count, raw_null_count), (Some(nv), Some(nc)) if nv > 0 && nc < nv)))
    {
        return ResolvedStats {
            num_values: page_value_count,
            ..ResolvedStats::unknown(is_float)
        };
    }

    let null_count = if is_required { Some(0) } else { raw_null_count };
    let corrupt_nan_count = is_float
        && (raw_nan_i64.is_some_and(|c| c < 0)
            || nan_count_exceeds_capacity(page_value_count, null_count, nan_count)
            || (is_null_page && nan_count.is_some_and(|nans| nans > 0)));
    if corrupt_nan_count {
        return ResolvedStats {
            num_values: page_value_count,
            null_count: is_required.then_some(0),
            ..ResolvedStats::unknown(is_float)
        };
    }

    let mut out = ResolvedStats::of_counts(is_float, page_value_count, null_count, nan_count);
    out.all_null |= !is_required && is_null_page;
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

    if !flba_bounds_consistent(descr, raw_min, raw_max) {
        return;
    }

    // Non-float `min <= max` check.
    if let (Some(mn), Some(mx)) = (min_val, max_val)
        && cmp_non_float_bounds(mn, mx) == Ordering::Greater
    {
        return;
    }

    if is_plain_flba(descr)
        && let Some(expected_len) = descr.type_length().and_then(|l| usize::try_from(l).ok())
    {
        if raw_min.is_some_and(|b| b.len() < expected_len) {
            out.min_synthesized = true;
        }
        if raw_max.is_some_and(|b| b.len() < expected_len) {
            out.max_synthesized = true;
        }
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
    let counts_claim_all_nan = out.all_non_null_are_nan
        || matches!(
            (out.num_values, out.nan_count),
            (Some(nv), Some(nans)) if nv > 0 && nans >= nv
        );
    match order {
        TrustedOrder::TypeDefined(_) => {
            let any_nan = min_v.is_some_and(T::is_nan) || max_v.is_some_and(T::is_nan);
            let any_non_nan =
                min_v.is_some_and(|v| !v.is_nan()) || max_v.is_some_and(|v| !v.is_nan());
            if any_non_nan && counts_claim_all_nan {
                out.all_non_null_are_nan = false;
                out.nan_count = None;
                return;
            }
            // TYPE_DEFINED_ORDER forbids NaN in min or max.
            if any_nan {
                if out.nan_count == Some(0) {
                    out.nan_count = None;
                }
                return;
            }
            if let (Some(mn), Some(mx)) = (min_v, max_v)
                && mn > mx
            {
                out.nan_count = None;
                out.all_non_null_are_nan = false;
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
            // Under IEEE_754_TOTAL_ORDER, writers exclude NaN from min/max
            // whenever any non-NaN value exists, and write the total-order
            // smallest/largest NaN values only when every non-NULL value is
            // NaN. Non-NaN bounds therefore never prove `nan_count == 0`: an
            // omitted `nan_count` / `ColumnIndex.nan_counts` must remain
            // `None` so pruning assumes NaNs may be present.
            let min_is_nan = min_v.is_some_and(T::is_nan);
            let max_is_nan = max_v.is_some_and(T::is_nan);
            let any_nan = min_is_nan || max_is_nan;
            let any_non_nan =
                min_v.is_some_and(|v| !v.is_nan()) || max_v.is_some_and(|v| !v.is_nan());

            // Mixing a NaN bound with a non-NaN bound violates
            // IEEE_754_TOTAL_ORDER; discard bounds and NaN counts.
            if any_nan && any_non_nan {
                out.nan_count = None;
                out.all_non_null_are_nan = false;
                return;
            }

            if any_non_nan && counts_claim_all_nan {
                out.nan_count = None;
                out.all_non_null_are_nan = false;
                return;
            }

            if let (Some(mn), Some(mx)) = (min_v, max_v)
                && mn.total_cmp(&mx) == Ordering::Greater
            {
                out.nan_count = None;
                out.all_non_null_are_nan = false;
                return;
            }

            if any_nan {
                // Every present bound is NaN, which under IEEE_754_TOTAL_ORDER
                // means every non-NULL value is NaN. Discard if counts claim
                // zero NaNs, disagree with the non-NULL count, or exceed total
                // values.
                let counts_contradict_all_nan = out.nan_count == Some(0)
                    || matches!(
                        (out.num_values, out.null_count, out.nan_count),
                        (Some(nv), Some(nc), Some(nans)) if nans != nv.saturating_sub(nc)
                    )
                    || matches!(
                        (out.num_values, out.nan_count),
                        (Some(nv), Some(nans)) if nans > nv
                    );
                if counts_contradict_all_nan {
                    out.nan_count = None;
                    out.all_non_null_are_nan = false;
                    return;
                }
                out.converter_min = min_v.map(T::into_stat);
                out.converter_max = max_v.map(T::into_stat);
                // Both bounds being NaN (including mixed `-NaN`..`+NaN`), or a
                // single `+NaN` min / `-NaN` max, proves every non-NULL value
                // is NaN. Leave an unpaired `-NaN` min or `+NaN` max
                // conservative unless counts already proved all-NaN.
                if (min_is_nan && max_is_nan)
                    || min_v.is_some_and(|v| !v.is_sign_negative())
                    || max_v.is_some_and(T::is_sign_negative)
                {
                    out.all_non_null_are_nan = true;
                }
                return;
            }

            // Preserve `out.nan_count` unchanged (`None` stays `None`,
            // explicit `Some(0)` stays `Some(0)`). No `±0.0` widening is
            // needed because IEEE 754 total order orders `-0.0 < +0.0`.
            out.min = min_v.map(T::into_stat);
            out.max = max_v.map(T::into_stat);
            out.converter_min = out.min;
            out.converter_max = out.max;
        }
    }
}
