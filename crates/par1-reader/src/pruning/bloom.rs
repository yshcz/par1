//! Whole-SBBF Parquet bloom filter probing: public
//! [`check_bloom_filter`](super::check_bloom_filter) and
//! row-group predicate evaluation helpers.
//!
//! Uses `par1_kernel::bloom::hash_bytes` (`xxHash64`, seed `0`) over canonical
//! Parquet PLAIN encodings. For floating-point columns (`FLOAT`, `DOUBLE`, and
//! `FLOAT16`), `NaN` conservatively returns `true`, and `±0.0` probes both
//! `+0.0` and `-0.0` bit patterns so SQL `-0.0 == +0.0` equality never falsely
//! excludes a row group.

use std::collections::HashMap;

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ColumnChunk, FileProperties, FooterView};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ConvertedType, LogicalType, PhysicalType, SortOrder, TimeUnit};
use par1_ir::column::Int256;
use par1_kernel::bloom::hash_bytes;

use super::StatisticsTrustPolicy;
use super::stats::stats_in_domain;
use super::trust::resolve_row_group_stats;
use crate::file::footer::RowGroupChunkCache;
use crate::filter::ScalarValue;
use crate::filter::bind::float::exact_f16;
use crate::filter::bind::scalar::{
    exact_scaled_tick, format_time_unit_nanos, scalar_as_time_scaled, scalar_as_timestamp_scaled,
    try_scalar_as_i128,
};
use crate::filter::compile::ScanFilterPlan;
use crate::filter::predicate::{
    MAX_BLOOM_IN_VALUES, PhysicalPredicate, PhysicalPredicateKind, TypedPredicate,
};
use crate::stat_bounds::is_decimal_column;
use par1_format::F16;

/// Outcome of evaluating bloom filters for one row group.
///
/// A bloom filter hit never proves `AllMatched` (false positives are possible
/// and bloom filters only represent a subset of predicates).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BloomPruningResult {
    /// No bloom filter ruled the row group out.
    Keep,
    /// A static `Eq`/`In` filter missed on every candidate -> `SkipReason::BloomPruned`.
    Excluded,
    /// A dynamic `Eq`/`In` filter snapshot missed on every candidate ->
    /// `SkipReason::DynamicFilterPruned`.
    DynamicExcluded,
}

/// Checks whether `value` may exist in `filter` for a column described by
/// `descr` (`false` proves `value` is absent).
///
/// Encodes `value` in Parquet PLAIN format for `descr.physical_type()` and
/// hashes it with xxHash64 (seed 0). Rejects `BOOLEAN` columns and mismatched
/// scalar types or byte lengths with
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
///
/// Floating-point semantics (`FLOAT`, `DOUBLE`, `FLOAT16`):
/// - `NaN` conservatively returns `Ok(true)`.
/// - `+0.0` and `-0.0` dual-probe both `+0.0` and `-0.0` bit patterns and
///   return `Ok(true)` if either hits.
pub(crate) fn check_bloom_filter_impl(
    filter: &Sbbf,
    value: &ScalarValue,
    descr: &ColumnDescriptor,
) -> Result<bool> {
    let invalid = |msg: String| ParquetError::invalid_input(msg);
    let unsigned = descr.sort_order() == SortOrder::UNSIGNED && !is_decimal_column(descr);

    match descr.physical_type() {
        PhysicalType::BOOLEAN => Err(invalid(
            "Bloom filters are not supported for BOOLEAN columns".to_string(),
        )),
        PhysicalType::INT32 if unsigned => {
            let v: u32 = scalar_int(value, "unsigned INT32")?;
            Ok(probe_bytes(filter, &v.to_le_bytes()))
        }
        PhysicalType::INT32 => {
            match scalar_temporal_tick::<i32>(
                value,
                descr,
                i128::from(i32::MIN),
                i128::from(i32::MAX),
            )? {
                TemporalTick::Exact(tick) => Ok(probe_bytes(filter, &tick.to_le_bytes())),
                TemporalTick::Unrepresentable => Ok(false),
                TemporalTick::NotTemporal => {
                    let v: i32 = scalar_int(value, "INT32")?;
                    Ok(probe_bytes(filter, &v.to_le_bytes()))
                }
            }
        }
        PhysicalType::INT64 if unsigned => {
            let v: u64 = scalar_int(value, "unsigned INT64")?;
            Ok(probe_bytes(filter, &v.to_le_bytes()))
        }
        PhysicalType::INT64 => {
            match scalar_temporal_tick::<i64>(
                value,
                descr,
                i128::from(i64::MIN),
                i128::from(i64::MAX),
            )? {
                TemporalTick::Exact(tick) => Ok(probe_bytes(filter, &tick.to_le_bytes())),
                TemporalTick::Unrepresentable => Ok(false),
                TemporalTick::NotTemporal => {
                    let v: i64 = scalar_int(value, "INT64")?;
                    Ok(probe_bytes(filter, &v.to_le_bytes()))
                }
            }
        }
        PhysicalType::FLOAT => match *value {
            ScalarValue::Float32(v) => Ok(probe_f32(filter, v)),
            _ => Err(invalid(format!(
                "Scalar {value:?} does not match FLOAT column"
            ))),
        },
        PhysicalType::DOUBLE => match *value {
            ScalarValue::Float64(v) => Ok(probe_f64(filter, v)),
            _ => Err(invalid(format!(
                "Scalar {value:?} does not match DOUBLE column"
            ))),
        },
        PhysicalType::INT96 => match value {
            ScalarValue::Bytes(b) if b.len() == 12 => Ok(probe_bytes(filter, b)),
            ScalarValue::Bytes(b) => Err(invalid(format!(
                "INT96 bloom probe requires 12 bytes, got {}",
                b.len()
            ))),
            _ => Err(invalid(format!(
                "Scalar {value:?} does not match INT96 column"
            ))),
        },
        PhysicalType::BYTE_ARRAY => match value {
            ScalarValue::Bytes(b) => Ok(probe_bytes(filter, b)),
            _ => Err(invalid(format!(
                "Scalar {value:?} does not match BYTE_ARRAY column"
            ))),
        },
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let expected = descr
                .type_length()
                .and_then(|l| usize::try_from(l).ok())
                .filter(|&l| l > 0)
                .ok_or_else(|| {
                    invalid("FIXED_LEN_BYTE_ARRAY column has invalid type length".to_string())
                })?;

            if matches!(descr.logical_type(), Some(LogicalType::Float16)) && expected == 2 {
                // An `f32` widens to `f64` exactly, so one path serves both.
                let wide = match *value {
                    ScalarValue::Float32(v) => Some(f64::from(v)),
                    ScalarValue::Float64(v) => Some(v),
                    _ => None,
                };
                if let Some(v) = wide {
                    if v.is_nan() {
                        return Ok(true);
                    }
                    // A value `f16` cannot represent equals no stored value.
                    return Ok(exact_f16(v).is_some_and(|f16| probe_f16(filter, f16)));
                }
                return match value {
                    ScalarValue::Bytes(b) if b.len() == 2 => {
                        let f16 = F16::from_le_bytes([b[0], b[1]]);
                        Ok(probe_f16(filter, f16))
                    }
                    _ => Err(invalid(format!(
                        "Scalar {value:?} does not match FLOAT16 (FIXED_LEN_BYTE_ARRAY(2)) column"
                    ))),
                };
            }

            match value {
                ScalarValue::Bytes(b) if b.len() == expected => Ok(probe_bytes(filter, b)),
                ScalarValue::Bytes(b) => Err(invalid(format!(
                    "FIXED_LEN_BYTE_ARRAY({expected}) bloom probe requires {expected} bytes, got {}",
                    b.len()
                ))),
                ScalarValue::Int32(_) | ScalarValue::Int64(_) | ScalarValue::Int128(_)
                    if is_decimal_column(descr) =>
                {
                    let v: i128 = scalar_int(value, "DECIMAL")?;
                    let encoded = encode_be_signed_fixed(Int256::from_i128(v), expected)
                        .ok_or_else(|| {
                            invalid(format!(
                                "Decimal value {v} does not fit in FIXED_LEN_BYTE_ARRAY({expected})"
                            ))
                        })?;
                    Ok(probe_bytes(filter, &encoded))
                }
                _ => Err(invalid(format!(
                    "Scalar {value:?} does not match FIXED_LEN_BYTE_ARRAY({expected}) column"
                ))),
            }
        }
    }
}

enum TemporalTick<T> {
    NotTemporal,
    Unrepresentable,
    Exact(T),
}

/// Resolves `TimeNanos` / `TimestampNanos` scalars for a bloom filter probe.
fn scalar_temporal_tick<T: TryFrom<i128>>(
    value: &ScalarValue,
    descr: &ColumnDescriptor,
    dom_min: i128,
    dom_max: i128,
) -> Result<TemporalTick<T>> {
    let (nanos, scale) = match *value {
        ScalarValue::TimeNanos(_) | ScalarValue::TimeLeapSecond { .. } => {
            let unit = match (descr.logical_type(), descr.converted_type()) {
                (Some(LogicalType::Time(t)), _) => Some(t.unit),
                (None, Some(ConvertedType::TIME_MILLIS)) => Some(TimeUnit::MILLIS),
                (None, Some(ConvertedType::TIME_MICROS)) => Some(TimeUnit::MICROS),
                _ => None,
            };
            let Some(unit) = unit else {
                return Err(ParquetError::invalid_input(format!(
                    "Scalar {value:?} does not match non-TIME column"
                )));
            };
            scalar_as_time_scaled(value, format_time_unit_nanos(unit))?
        }
        ScalarValue::TimestampNanos { .. } | ScalarValue::TimestampLeapSecond { .. } => {
            let info = match (descr.logical_type(), descr.converted_type()) {
                (Some(LogicalType::Timestamp(t)), _) => Some((t.unit, t.is_adjusted_to_utc)),
                (None, Some(ConvertedType::TIMESTAMP_MILLIS)) => Some((TimeUnit::MILLIS, true)),
                (None, Some(ConvertedType::TIMESTAMP_MICROS)) => Some((TimeUnit::MICROS, true)),
                _ => None,
            };
            let Some((unit, col_utc)) = info else {
                return Err(ParquetError::invalid_input(format!(
                    "Scalar {value:?} does not match non-TIMESTAMP column"
                )));
            };
            scalar_as_timestamp_scaled(value, format_time_unit_nanos(unit), col_utc)?
        }
        _ => return Ok(TemporalTick::NotTemporal),
    };
    Ok(exact_scaled_tick(nanos, scale, dom_min, dom_max)
        .and_then(|tick| T::try_from(tick).ok())
        .map_or(TemporalTick::Unrepresentable, TemporalTick::Exact))
}

/// The integer scalar `value` as the `T` of a `what` column.
fn scalar_int<T: TryFrom<i128>>(value: &ScalarValue, what: &str) -> Result<T> {
    let wide = try_scalar_as_i128(value).ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "Scalar {value:?} does not match {what} column"
        ))
    })?;
    T::try_from(wide).map_err(|_| {
        ParquetError::invalid_input_fmt(format_args!("Scalar {value:?} out of range for {what}"))
    })
}

/// Returns sorted, deduplicated Parquet leaf indices in `row_group` that have a
/// bloom filter recorded and at least one Bloom-eligible active predicate.
pub(crate) fn bloom_probe_targets(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    policy: StatisticsTrustPolicy,
) -> Result<Vec<usize>> {
    let file_meta = footer.properties();
    let schema = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();
    let mut leaves = Vec::new();
    let mut consider = |pred: &PhysicalPredicate| -> Result<()> {
        let leaf = pred.target.leaf;
        if leaf >= num_cols {
            return Ok(());
        }
        let Some(descr) = schema.columns().get(leaf) else {
            return Ok(());
        };
        let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
        if chunk.bloom_filter_offset().is_none() {
            return Ok(());
        }
        if is_bloom_eligible(pred, file_meta, leaf, descr, &chunk, policy) {
            leaves.push(leaf);
        }
        Ok(())
    };

    // Merged same-leaf conjunctions (`x IN (1, 2) AND x IN (2, 3)`) need
    // fewer probes, and never revive a filter that `skip_filter` marks.
    for pred in compiled_filters.merged_static(skip_filter) {
        consider(&pred)?;
    }
    for pred in compiled_filters.dynamic_snapshots(skip_filter) {
        consider(&pred)?;
    }

    par1_ir::sort::sort_usize(&mut leaves);
    leaves.dedup();
    Ok(leaves)
}

/// Evaluates loaded bloom filters (`filters_by_leaf`, keyed by Parquet leaf
/// index) against active static and dynamic predicates for `row_group`.
///
/// Uses AND-conjunct short-circuiting across filters: an `In(S)` predicate
/// excludes the row group only when ALL candidates (and equivalent `±0.0`
/// encodings) miss.
pub(crate) fn probe_bloom(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    filters_by_leaf: &HashMap<usize, Sbbf>,
    policy: StatisticsTrustPolicy,
) -> Result<BloomPruningResult> {
    if filters_by_leaf.is_empty() {
        return Ok(BloomPruningResult::Keep);
    }

    for pred in compiled_filters.merged_static(skip_filter) {
        if probe_compiled_excluded(footer, row_group, rg_chunks, filters_by_leaf, &pred, policy)? {
            return Ok(BloomPruningResult::Excluded);
        }
    }
    for pred in compiled_filters.dynamic_snapshots(skip_filter) {
        if probe_compiled_excluded(footer, row_group, rg_chunks, filters_by_leaf, &pred, policy)? {
            return Ok(BloomPruningResult::DynamicExcluded);
        }
    }

    Ok(BloomPruningResult::Keep)
}

fn probe_compiled_excluded(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    filters_by_leaf: &HashMap<usize, Sbbf>,
    pred: &PhysicalPredicate,
    policy: StatisticsTrustPolicy,
) -> Result<bool> {
    let leaf = pred.target.leaf;
    let Some(sbbf) = filters_by_leaf.get(&leaf) else {
        return Ok(false);
    };
    if leaf >= footer.row_group(row_group).num_columns() {
        return Ok(false);
    }
    let Some(descr) = footer.schema().columns().get(leaf) else {
        return Ok(false);
    };
    let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
    if !is_bloom_eligible(pred, footer.properties(), leaf, descr, &chunk, policy) {
        return Ok(false);
    }
    let PhysicalPredicateKind::Value { pred: typed, .. } = &pred.kind else {
        return Ok(false);
    };
    Ok(!probe_bloom_any_hit(sbbf, descr, typed))
}

/// Whether `pred` is eligible for bloom filter pruning given the chunk's
/// metadata and trusted row-group statistics.
fn is_bloom_eligible(
    pred: &PhysicalPredicate,
    file_meta: &FileProperties,
    leaf: usize,
    descr: &ColumnDescriptor,
    chunk: &ColumnChunk<'_>,
    policy: StatisticsTrustPolicy,
) -> bool {
    if !pred.caps.bloom {
        return false;
    }
    // If NULL passes the predicate, a Bloom miss on non-NULL values cannot
    // exclude the row group unless null_count is proven 0.
    let null_count = if descr.max_def_level() == 0 {
        Some(0)
    } else {
        chunk.statistics().and_then(|s| s.null_count())
    };
    if pred.passes_null() && null_count != Some(0) {
        return false;
    }
    // Narrow-integer targets backed by INT32 require trusted row-group stats
    // proving every stored physical value lies inside the target domain so no
    // wrapped preimage can hide in the row group.
    if let Some(guard) = pred.caps.domain_guard {
        let resolved = resolve_row_group_stats(file_meta, leaf, descr, chunk, policy);
        if !stats_in_domain(&resolved, guard) {
            return false;
        }
    }
    let PhysicalPredicateKind::Value { pred: typed, .. } = &pred.kind else {
        return false;
    };
    !matches!(typed, TypedPredicate::Bool(_))
        && typed
            .point_count()
            .is_some_and(|n| (1..=MAX_BLOOM_IN_VALUES).contains(&n))
}

/// Returns `true` if ANY candidate value of `pred` hits `sbbf` (or cannot be
/// canonically encoded), and `false` only when ALL candidates miss.
fn probe_bloom_any_hit(sbbf: &Sbbf, descr: &ColumnDescriptor, pred: &TypedPredicate) -> bool {
    /// Whether `hit` holds for any of `points`, the values of an `Eq` or
    /// `In`; `true` for a predicate of another kind, which has none.
    fn any<T>(points: Option<&[T]>, hit: impl Fn(&T) -> bool) -> bool {
        points.is_none_or(|points| points.iter().any(hit))
    }
    let phys = descr.physical_type();
    let type_length = descr.type_length();
    let is_dec = is_decimal_column(descr);
    let decimal = |v: Int256| probe_decimal(sbbf, phys, type_length, v);
    macro_rules! probe_int {
        ($p:expr, $phys:expr) => {
            phys != $phys || any($p.points(), |v| probe_bytes(sbbf, &v.to_le_bytes()))
        };
        ($p:expr, $phys:expr, $wide:ty) => {
            phys != $phys
                || any($p.points(), |&v| {
                    probe_bytes(sbbf, &<$wide>::from(v).to_le_bytes())
                })
        };
    }
    match pred {
        TypedPredicate::Bool(_) => true,
        TypedPredicate::Int8(p) => probe_int!(p, PhysicalType::INT32, i32),
        TypedPredicate::Int16(p) => probe_int!(p, PhysicalType::INT32, i32),
        TypedPredicate::Int32(p) if is_dec => {
            any(p.points(), |&v| decimal(Int256::from_i128(i128::from(v))))
        }
        TypedPredicate::Int32(p) | TypedPredicate::Date64FromDays(p) => {
            probe_int!(p, PhysicalType::INT32)
        }
        TypedPredicate::Int64(p) if is_dec => {
            any(p.points(), |&v| decimal(Int256::from_i128(i128::from(v))))
        }
        TypedPredicate::Int64(p) => any(p.points(), |&v| probe_int64_physical(sbbf, phys, v)),
        TypedPredicate::UInt8(p) => probe_int!(p, PhysicalType::INT32, u32),
        TypedPredicate::UInt16(p) => probe_int!(p, PhysicalType::INT32, u32),
        TypedPredicate::UInt32(p) => probe_int!(p, PhysicalType::INT32),
        TypedPredicate::UInt64(p) => probe_int!(p, PhysicalType::INT64),
        TypedPredicate::Float16(p, _) => any(p.points(), |&v| probe_f16(sbbf, v)),
        TypedPredicate::Float32(p, _) => any(p.points(), |&v| probe_f32(sbbf, v)),
        TypedPredicate::Float64(p, _) => any(p.points(), |&v| probe_f64(sbbf, v)),
        TypedPredicate::Decimal128(p) => any(p.points(), |&v| decimal(Int256::from_i128(v))),
        TypedPredicate::Decimal256(p) => any(p.points(), |&v| decimal(v)),
        TypedPredicate::Bytes(p) => any(p.points(), |b| probe_bytes(sbbf, b.as_ref())),
    }
}

#[inline]
fn probe_bytes(filter: &Sbbf, bytes: &[u8]) -> bool {
    filter.check_hash(hash_bytes(bytes))
}

/// Probes an `Int64`-domain value against `sbbf` using the column's physical
/// encoding (`INT64` as 8B LE, or `INT32` widened to `Timestamp` as 4B LE).
#[inline]
fn probe_int64_physical(filter: &Sbbf, physical: PhysicalType, v: i64) -> bool {
    match physical {
        PhysicalType::INT64 => probe_bytes(filter, &v.to_le_bytes()),
        PhysicalType::INT32 => {
            i32::try_from(v).is_ok_and(|x| probe_bytes(filter, &x.to_le_bytes()))
        }
        _ => true,
    }
}

/// Defines the probe of a float: a NaN always hits, and a zero hits if the
/// encoding of either zero does.
macro_rules! probe_float {
    ($($name:ident: $float:ty, $zero:expr, $neg_zero:expr;)*) => {$(
        #[inline]
        fn $name(filter: &Sbbf, v: $float) -> bool {
            if v.is_nan() {
                return true;
            }
            if v == $zero {
                return probe_bytes(filter, &$zero.to_le_bytes())
                    || probe_bytes(filter, &$neg_zero.to_le_bytes());
            }
            probe_bytes(filter, &v.to_le_bytes())
        }
    )*};
}

probe_float! {
    probe_f16: F16, F16::ZERO, F16::NEG_ZERO;
    probe_f32: f32, 0.0f32, -0.0f32;
    probe_f64: f64, 0.0f64, -0.0f64;
}

fn probe_decimal(
    sbbf: &Sbbf,
    physical: PhysicalType,
    type_length: Option<i32>,
    val: Int256,
) -> bool {
    match physical {
        PhysicalType::INT32 => {
            let Some(v) = val.to_i128().and_then(|x| i32::try_from(x).ok()) else {
                return false;
            };
            probe_bytes(sbbf, &v.to_le_bytes())
        }
        PhysicalType::INT64 => {
            let Some(v) = val.to_i128().and_then(|x| i64::try_from(x).ok()) else {
                return false;
            };
            probe_bytes(sbbf, &v.to_le_bytes())
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let Some(len) = type_length.and_then(|l| usize::try_from(l).ok()) else {
                return true;
            };
            match encode_be_signed_fixed(val, len) {
                Some(bytes) => probe_bytes(sbbf, &bytes),
                None => false,
            }
        }
        // BYTE_ARRAY decimal has variable-length representations; never prune.
        _ => true,
    }
}

/// Encodes `val` as signed two's-complement big-endian bytes of exact width
/// `len` (`1..=32`), returning `None` if `val` does not fit in `len` signed
/// bytes.
fn encode_be_signed_fixed(val: Int256, len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return None;
    }
    let full = val.to_be_bytes();
    let negative = val.high < 0;
    let pad = if negative { 0xFF } else { 0x00 };
    if len >= 32 {
        let mut out = vec![pad; len];
        out[len - 32..].copy_from_slice(&full);
        return Some(out);
    }
    let prefix_len = 32 - len;
    if full[..prefix_len].iter().any(|&b| b != pad) {
        return None;
    }
    let sign_bit_neg = (full[prefix_len] & 0x80) != 0;
    if sign_bit_neg != negative {
        return None;
    }
    Some(full[prefix_len..].to_vec())
}
