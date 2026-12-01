//! Whole-SBBF Parquet bloom filter probing: public [`check_bloom_filter`] and
//! row-group predicate evaluation helpers.
//!
//! Uses `par1_kernel::bloom::hash_bytes` (`xxHash64`, seed `0`) over canonical
//! Parquet PLAIN encodings. For floating-point columns (`FLOAT`, `DOUBLE`, and
//! `FLOAT16`), `NaN` conservatively returns `true`, and `±0.0` probes both
//! `+0.0` and `-0.0` bit patterns so SQL `-0.0 == +0.0` equality never falsely
//! excludes a row group.

use std::collections::{BTreeMap, HashMap};

use arrow_buffer::i256;
use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetaData;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_format::types::{LogicalType, SortOrder, Type as PhysicalType};
use par1_kernel::bloom::hash_bytes;

use crate::filter::ScalarValue;
use crate::filter::compile::{
    BytesPred, CompiledColumnPredicate, CompiledFilter, CompiledFilters, F16, FloatPred, OrdPred,
    TypedPredicate,
};
use crate::pruning::trust::is_decimal_column;

/// Maximum `IN (...)` set cardinality probed against a bloom filter.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by FileDecoder bloom pruning in the follow-up I/O wiring commit"
    )
)]
pub(crate) const MAX_BLOOM_IN_VALUES: usize = 100;

/// Outcome of evaluating bloom filters for one row group.
///
/// A bloom filter hit never proves `AllMatched` (false positives are possible
/// and bloom filters only represent a subset of predicates).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by FileDecoder bloom pruning in the follow-up I/O wiring commit"
    )
)]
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
/// scalar types or byte lengths with [`ParquetError::InvalidInput`].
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
    let invalid = |msg: String| ParquetError::InvalidInput(msg);
    let unsigned = descr.sort_order() == SortOrder::UNSIGNED && !is_decimal_column(descr);

    match descr.physical_type() {
        PhysicalType::BOOLEAN => Err(invalid(
            "Bloom filters are not supported for BOOLEAN columns".to_string(),
        )),
        PhysicalType::INT32 => {
            let bytes = if unsigned {
                let v: u32 = match *value {
                    ScalarValue::Int32(x) => u32::try_from(x),
                    ScalarValue::Int64(x) => u32::try_from(x),
                    ScalarValue::Int128(x) => u32::try_from(x),
                    _ => {
                        return Err(invalid(format!(
                            "Scalar {value:?} does not match unsigned INT32 column"
                        )));
                    }
                }
                .map_err(|_| {
                    invalid(format!("Scalar {value:?} out of range for unsigned INT32"))
                })?;
                v.to_le_bytes()
            } else {
                let v: i32 = match *value {
                    ScalarValue::Int32(x) => Ok(x),
                    ScalarValue::Int64(x) => i32::try_from(x).map_err(|_| ()),
                    ScalarValue::Int128(x) => i32::try_from(x).map_err(|_| ()),
                    _ => {
                        return Err(invalid(format!(
                            "Scalar {value:?} does not match INT32 column"
                        )));
                    }
                }
                .map_err(|()| invalid(format!("Scalar {value:?} out of range for INT32")))?;
                v.to_le_bytes()
            };
            Ok(probe_bytes(filter, &bytes))
        }
        PhysicalType::INT64 => {
            let bytes = if unsigned {
                let v: u64 = match *value {
                    ScalarValue::Int32(x) => u64::try_from(x),
                    ScalarValue::Int64(x) => u64::try_from(x),
                    ScalarValue::Int128(x) => u64::try_from(x),
                    _ => {
                        return Err(invalid(format!(
                            "Scalar {value:?} does not match unsigned INT64 column"
                        )));
                    }
                }
                .map_err(|_| {
                    invalid(format!("Scalar {value:?} out of range for unsigned INT64"))
                })?;
                v.to_le_bytes()
            } else {
                let v: i64 = match *value {
                    ScalarValue::Int32(x) => Ok(i64::from(x)),
                    ScalarValue::Int64(x) => Ok(x),
                    ScalarValue::Int128(x) => i64::try_from(x).map_err(|_| ()),
                    _ => {
                        return Err(invalid(format!(
                            "Scalar {value:?} does not match INT64 column"
                        )));
                    }
                }
                .map_err(|()| invalid(format!("Scalar {value:?} out of range for INT64")))?;
                v.to_le_bytes()
            };
            Ok(probe_bytes(filter, &bytes))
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
                return match value {
                    ScalarValue::Float32(v) => {
                        if v.is_nan() {
                            return Ok(true);
                        }
                        if *v == 0.0 {
                            return Ok(probe_f16(filter, F16::ZERO));
                        }
                        let f16 = F16::from_f32(*v);
                        if f16.to_f32() != *v {
                            // Non-representable f32 cannot equal any stored f16 value.
                            return Ok(false);
                        }
                        Ok(probe_f16(filter, f16))
                    }
                    ScalarValue::Float64(v) => {
                        if v.is_nan() {
                            return Ok(true);
                        }
                        if *v == 0.0 {
                            return Ok(probe_f16(filter, F16::ZERO));
                        }
                        let f16 = F16::from_f64(*v);
                        if f16.to_f64() != *v {
                            // Non-representable f64 cannot equal any stored f16 value.
                            return Ok(false);
                        }
                        Ok(probe_f16(filter, f16))
                    }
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
                ScalarValue::Int32(v) if is_decimal_column(descr) => {
                    let encoded = encode_be_signed_fixed(i256::from_i128(i128::from(*v)), expected)
                        .ok_or_else(|| {
                            invalid(format!(
                                "Decimal value {v} does not fit in FIXED_LEN_BYTE_ARRAY({expected})"
                            ))
                        })?;
                    Ok(probe_bytes(filter, &encoded))
                }
                ScalarValue::Int64(v) if is_decimal_column(descr) => {
                    let encoded = encode_be_signed_fixed(i256::from_i128(i128::from(*v)), expected)
                        .ok_or_else(|| {
                            invalid(format!(
                                "Decimal value {v} does not fit in FIXED_LEN_BYTE_ARRAY({expected})"
                            ))
                        })?;
                    Ok(probe_bytes(filter, &encoded))
                }
                ScalarValue::Int128(v) if is_decimal_column(descr) => {
                    let encoded = encode_be_signed_fixed(i256::from_i128(*v), expected)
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

/// Collects active (non-skipped) static single-column predicates, intersecting
/// consecutive predicates on the same leaf when possible so tighter static
/// conjunctions (e.g. `x IN (1, 2) AND x IN (2, 3)`) produce fewer Bloom probes
/// without ever reviving filters already proven `AllMatched` in `skip_filter`.
fn active_static_column_predicates(
    compiled_filters: &CompiledFilters,
    skip_filter: &[bool],
) -> Vec<CompiledColumnPredicate> {
    let mut by_leaf: BTreeMap<usize, Vec<CompiledColumnPredicate>> = BTreeMap::new();
    for cf in compiled_filters.filters() {
        if skip_filter.get(cf.id()).copied().unwrap_or(false) {
            continue;
        }
        if let CompiledFilter::Column { compiled, .. } = cf {
            let entry = by_leaf.entry(compiled.target.leaf).or_default();
            if let Some(last) = entry.last_mut()
                && let Some(merged) = last.intersect(compiled)
            {
                *last = merged;
            } else {
                entry.push(compiled.clone());
            }
        }
    }
    by_leaf.into_values().flatten().collect()
}

/// Returns sorted, deduplicated Parquet leaf indices in `rg_meta` that have a
/// bloom filter recorded and at least one Bloom-eligible active predicate.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by FileDecoder bloom pruning in the follow-up I/O wiring commit"
    )
)]
pub(crate) fn bloom_probe_targets(
    rg_meta: &RowGroupMetaData,
    compiled_filters: &CompiledFilters,
    skip_filter: &[bool],
) -> Vec<usize> {
    let mut leaves = Vec::new();
    let mut consider = |pred: &CompiledColumnPredicate| {
        let leaf = pred.target.leaf;
        let Some(chunk) = rg_meta.columns.get(leaf) else {
            return;
        };
        if chunk.bloom_filter_offset.is_none() {
            return;
        }
        let null_count = chunk.statistics.as_ref().and_then(|s| s.null_count());
        if is_bloom_eligible(pred, null_count) {
            leaves.push(leaf);
        }
    };

    for pred in active_static_column_predicates(compiled_filters, skip_filter) {
        consider(&pred);
    }
    for cf in compiled_filters.filters() {
        if skip_filter.get(cf.id()).copied().unwrap_or(false) {
            continue;
        }
        if let CompiledFilter::DynamicColumn { source, .. } = cf
            && let Some(pred) = source.current()
            && let Ok(Some(compiled)) = cf.compile_dynamic_snapshot(Some(&pred))
        {
            consider(&compiled);
        }
    }

    leaves.sort_unstable();
    leaves.dedup();
    leaves
}

/// Evaluates loaded bloom filters (`filters_by_leaf`, keyed by Parquet leaf
/// index) against active static and dynamic predicates for `rg_meta`.
///
/// Uses AND-conjunct short-circuiting across filters: an `In(S)` predicate
/// excludes the row group only when ALL candidates (and equivalent `±0.0`
/// encodings) miss.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by FileDecoder bloom pruning in the follow-up I/O wiring commit"
    )
)]
pub(crate) fn eval_bloom_filters(
    rg_meta: &RowGroupMetaData,
    schema: &SchemaDescriptor,
    compiled_filters: &CompiledFilters,
    skip_filter: &[bool],
    filters_by_leaf: &HashMap<usize, Sbbf>,
) -> BloomPruningResult {
    if filters_by_leaf.is_empty() {
        return BloomPruningResult::Keep;
    }

    for pred in active_static_column_predicates(compiled_filters, skip_filter) {
        if probe_compiled_excluded(rg_meta, schema, filters_by_leaf, &pred) {
            return BloomPruningResult::Excluded;
        }
    }

    for cf in compiled_filters.filters() {
        if skip_filter.get(cf.id()).copied().unwrap_or(false) {
            continue;
        }
        if let CompiledFilter::DynamicColumn { source, .. } = cf
            && let Some(pred) = source.current()
            && let Ok(Some(compiled)) = cf.compile_dynamic_snapshot(Some(&pred))
            && probe_compiled_excluded(rg_meta, schema, filters_by_leaf, &compiled)
        {
            return BloomPruningResult::DynamicExcluded;
        }
    }

    BloomPruningResult::Keep
}

fn probe_compiled_excluded(
    rg_meta: &RowGroupMetaData,
    schema: &SchemaDescriptor,
    filters_by_leaf: &HashMap<usize, Sbbf>,
    pred: &CompiledColumnPredicate,
) -> bool {
    let leaf = pred.target.leaf;
    let Some(sbbf) = filters_by_leaf.get(&leaf) else {
        return false;
    };
    let Some(chunk) = rg_meta.columns.get(leaf) else {
        return false;
    };
    let Some(descr) = schema.columns().get(leaf) else {
        return false;
    };
    let null_count = chunk.statistics.as_ref().and_then(|s| s.null_count());
    if !is_bloom_eligible(pred, null_count) {
        return false;
    }
    !eval_bloom_predicate_any_hit(sbbf, descr, &pred.predicate)
}

/// Whether `pred` is eligible for bloom filter pruning given the chunk's
/// `null_count`.
fn is_bloom_eligible(pred: &CompiledColumnPredicate, null_count: Option<u64>) -> bool {
    if !pred.capabilities.can_prune_bloom {
        return false;
    }
    // If NULL passes the predicate, a Bloom miss on non-NULL values cannot
    // exclude the row group unless null_count is proven 0.
    if pred.passes_null() && null_count != Some(0) {
        return false;
    }
    match &pred.predicate {
        TypedPredicate::Int32(OrdPred::Eq(_))
        | TypedPredicate::Date64FromDays(OrdPred::Eq(_))
        | TypedPredicate::Int64(OrdPred::Eq(_))
        | TypedPredicate::UInt32(OrdPred::Eq(_))
        | TypedPredicate::UInt64(OrdPred::Eq(_))
        | TypedPredicate::Decimal32(OrdPred::Eq(_))
        | TypedPredicate::Decimal64(OrdPred::Eq(_))
        | TypedPredicate::Decimal128(OrdPred::Eq(_))
        | TypedPredicate::Decimal256(OrdPred::Eq(_))
        | TypedPredicate::Float16(FloatPred::Eq(_))
        | TypedPredicate::Float32(FloatPred::Eq(_))
        | TypedPredicate::Float64(FloatPred::Eq(_))
        | TypedPredicate::Bytes(BytesPred::Eq(_)) => true,
        TypedPredicate::Int32(OrdPred::In(s)) | TypedPredicate::Date64FromDays(OrdPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Int64(OrdPred::In(s)) => !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES,
        TypedPredicate::UInt32(OrdPred::In(s)) => !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES,
        TypedPredicate::UInt64(OrdPred::In(s)) => !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES,
        TypedPredicate::Decimal32(OrdPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Decimal64(OrdPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Decimal128(OrdPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Decimal256(OrdPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Float16(FloatPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Float32(FloatPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Float64(FloatPred::In(s)) => {
            !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES
        }
        TypedPredicate::Bytes(BytesPred::In(s)) => !s.is_empty() && s.len() <= MAX_BLOOM_IN_VALUES,
        _ => false,
    }
}

/// Returns `true` if ANY candidate value of `pred` hits `sbbf` (or cannot be
/// canonically encoded), and `false` only when ALL candidates miss.
fn eval_bloom_predicate_any_hit(
    sbbf: &Sbbf,
    descr: &ColumnDescriptor,
    pred: &TypedPredicate,
) -> bool {
    let phys = descr.physical_type();
    match pred {
        TypedPredicate::Int32(OrdPred::Eq(v)) | TypedPredicate::Date64FromDays(OrdPred::Eq(v)) => {
            if phys == PhysicalType::INT32 {
                probe_bytes(sbbf, &v.to_le_bytes())
            } else {
                true
            }
        }
        TypedPredicate::Int32(OrdPred::In(s)) | TypedPredicate::Date64FromDays(OrdPred::In(s)) => {
            if phys == PhysicalType::INT32 {
                s.iter().any(|v| probe_bytes(sbbf, &v.to_le_bytes()))
            } else {
                true
            }
        }
        TypedPredicate::Int64(OrdPred::Eq(v)) => probe_int64_physical(sbbf, phys, *v),
        TypedPredicate::Int64(OrdPred::In(s)) => {
            s.iter().any(|&v| probe_int64_physical(sbbf, phys, v))
        }
        TypedPredicate::UInt32(OrdPred::Eq(v)) => {
            if phys == PhysicalType::INT32 {
                probe_bytes(sbbf, &v.to_le_bytes())
            } else {
                true
            }
        }
        TypedPredicate::UInt32(OrdPred::In(s)) => {
            if phys == PhysicalType::INT32 {
                s.iter().any(|v| probe_bytes(sbbf, &v.to_le_bytes()))
            } else {
                true
            }
        }
        TypedPredicate::UInt64(OrdPred::Eq(v)) => {
            if phys == PhysicalType::INT64 {
                probe_bytes(sbbf, &v.to_le_bytes())
            } else {
                true
            }
        }
        TypedPredicate::UInt64(OrdPred::In(s)) => {
            if phys == PhysicalType::INT64 {
                s.iter().any(|v| probe_bytes(sbbf, &v.to_le_bytes()))
            } else {
                true
            }
        }
        TypedPredicate::Float16(FloatPred::Eq(v)) => probe_f16(sbbf, *v),
        TypedPredicate::Float16(FloatPred::In(s)) => s.iter().any(|&v| probe_f16(sbbf, v)),
        TypedPredicate::Float32(FloatPred::Eq(v)) => probe_f32(sbbf, *v),
        TypedPredicate::Float32(FloatPred::In(s)) => s.iter().any(|&v| probe_f32(sbbf, v)),
        TypedPredicate::Float64(FloatPred::Eq(v)) => probe_f64(sbbf, *v),
        TypedPredicate::Float64(FloatPred::In(s)) => s.iter().any(|&v| probe_f64(sbbf, v)),
        TypedPredicate::Decimal32(OrdPred::Eq(v)) => probe_decimal(
            sbbf,
            phys,
            descr.type_length(),
            i256::from_i128(i128::from(*v)),
        ),
        TypedPredicate::Decimal32(OrdPred::In(s)) => s.iter().any(|&v| {
            probe_decimal(
                sbbf,
                phys,
                descr.type_length(),
                i256::from_i128(i128::from(v)),
            )
        }),
        TypedPredicate::Decimal64(OrdPred::Eq(v)) => probe_decimal(
            sbbf,
            phys,
            descr.type_length(),
            i256::from_i128(i128::from(*v)),
        ),
        TypedPredicate::Decimal64(OrdPred::In(s)) => s.iter().any(|&v| {
            probe_decimal(
                sbbf,
                phys,
                descr.type_length(),
                i256::from_i128(i128::from(v)),
            )
        }),
        TypedPredicate::Decimal128(OrdPred::Eq(v)) => {
            probe_decimal(sbbf, phys, descr.type_length(), i256::from_i128(*v))
        }
        TypedPredicate::Decimal128(OrdPred::In(s)) => s
            .iter()
            .any(|&v| probe_decimal(sbbf, phys, descr.type_length(), i256::from_i128(v))),
        TypedPredicate::Decimal256(OrdPred::Eq(v)) => {
            probe_decimal(sbbf, phys, descr.type_length(), *v)
        }
        TypedPredicate::Decimal256(OrdPred::In(s)) => s
            .iter()
            .any(|&v| probe_decimal(sbbf, phys, descr.type_length(), v)),
        TypedPredicate::Bytes(BytesPred::Eq(b)) => probe_bytes(sbbf, b.as_ref()),
        TypedPredicate::Bytes(BytesPred::In(s)) => s.iter().any(|b| probe_bytes(sbbf, b.as_ref())),
        // Narrow ints have `can_prune_bloom == false` due to wrapping; any
        // unexpected variant conservatively reports hit (`true`).
        _ => true,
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

#[inline]
fn probe_f16(filter: &Sbbf, v: F16) -> bool {
    if v.is_nan() {
        return true;
    }
    if v == F16::ZERO {
        return probe_bytes(filter, &F16::ZERO.to_le_bytes())
            || probe_bytes(filter, &F16::NEG_ZERO.to_le_bytes());
    }
    probe_bytes(filter, &v.to_le_bytes())
}

#[inline]
fn probe_f32(filter: &Sbbf, v: f32) -> bool {
    if v.is_nan() {
        return true;
    }
    if v == 0.0 {
        return probe_bytes(filter, &0.0f32.to_le_bytes())
            || probe_bytes(filter, &(-0.0f32).to_le_bytes());
    }
    probe_bytes(filter, &v.to_le_bytes())
}

#[inline]
fn probe_f64(filter: &Sbbf, v: f64) -> bool {
    if v.is_nan() {
        return true;
    }
    if v == 0.0 {
        return probe_bytes(filter, &0.0f64.to_le_bytes())
            || probe_bytes(filter, &(-0.0f64).to_le_bytes());
    }
    probe_bytes(filter, &v.to_le_bytes())
}

fn probe_decimal(sbbf: &Sbbf, physical: PhysicalType, type_length: Option<i32>, val: i256) -> bool {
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
fn encode_be_signed_fixed(val: i256, len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return None;
    }
    let full = val.to_be_bytes();
    let pad = if val.is_negative() { 0xFF } else { 0x00 };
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
    if sign_bit_neg != val.is_negative() {
        return None;
    }
    Some(full[prefix_len..].to_vec())
}
