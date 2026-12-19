//! Low-level Parquet value-type classification and raw statistics bound
//! decoding/validation shared by metadata `ColumnIndex` validation and
//! pruning.

use std::cmp::Ordering;

use par1_format::F16;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ConvertedType, LogicalType, PhysicalType, SortOrder};
use par1_ir::column::Int256;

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

/// Whether `descr` is an unannotated `FIXED_LEN_BYTE_ARRAY` column whose
/// unsigned lexicographic statistics may be prefix-truncated (`1..=type_length`).
#[inline]
pub(crate) fn is_plain_flba(descr: &ColumnDescriptor) -> bool {
    descr.physical_type() == PhysicalType::FIXED_LEN_BYTE_ARRAY
        && descr.logical_type().is_none()
        && descr.converted_type().is_none()
}

/// Validates prefix-truncated upper-bound invariants for plain unannotated
/// `FIXED_LEN_BYTE_ARRAY(N)` statistics (`max_b.len() < N`).
///
/// Because every column value has exact width `N > max_b.len()`, any valid
/// value `v <= max_b` satisfies `v < max_b` strictly, which requires `max_b`
/// to contain at least one non-zero byte and (when `min_b` is present)
/// `min_b < max_b` strictly.
pub(crate) fn flba_bounds_consistent(
    descr: &ColumnDescriptor,
    min_b: Option<&[u8]>,
    max_b: Option<&[u8]>,
) -> bool {
    if !is_plain_flba(descr) {
        return true;
    }
    let Some(expected_len) = descr.type_length().and_then(|l| usize::try_from(l).ok()) else {
        return false;
    };
    if let Some(mx) = max_b
        && mx.len() < expected_len
    {
        if mx.iter().all(|&b| b == 0) {
            return false;
        }
        if min_b.is_some_and(|mn| mn >= mx) {
            return false;
        }
    }
    true
}

/// Whether `descr` has a forbidden/undefined ordering for min/max statistics
/// (`INT96`, `INTERVAL`, `GEOMETRY`, `GEOGRAPHY`, `VARIANT`, `UNKNOWN`, etc.).
#[inline]
pub(crate) fn has_undefined_order(descr: &ColumnDescriptor) -> bool {
    descr.physical_type() == PhysicalType::INT96
        || descr.converted_type() == Some(ConvertedType::INTERVAL)
        || descr.sort_order() == SortOrder::UNDEFINED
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

/// Floating-point bound operations shared across `F16`, `f32`, and `f64`.
pub(crate) trait FloatBound: Copy + PartialOrd {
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

fn float_bounds_ordered<T: FloatBound>(
    min_val: StatValueRef<'_>,
    max_val: StatValueRef<'_>,
    ieee_total: bool,
) -> bool {
    let (Some(mn), Some(mx)) = (T::from_stat(min_val), T::from_stat(max_val)) else {
        return false;
    };
    if ieee_total {
        // Under IEEE_754_TOTAL_ORDER, NaN appears in min/max only when every
        // non-NULL value is NaN, so both bounds must agree on NaN-ness.
        mn.is_nan() == mx.is_nan() && mn.total_cmp(&mx) != Ordering::Greater
    } else {
        !mn.is_nan() && !mx.is_nan() && mn <= mx
    }
}

/// Returns `true` iff `bytes` decodes to a floating-point `NaN` for `descr`.
pub(crate) fn is_float_stat_nan(descr: &ColumnDescriptor, bytes: &[u8]) -> bool {
    match decode_stat_bytes(descr, bytes) {
        Some(StatValueRef::Float16(v)) => v.is_nan(),
        Some(StatValueRef::Float32(v)) => v.is_nan(),
        Some(StatValueRef::Float64(v)) => v.is_nan(),
        _ => false,
    }
}

/// Validates that a non-null `ColumnIndex` page's raw `min_b` and `max_b`
/// payloads match `descr`'s width and encoding rules and, for columns with a
/// defined ordering, satisfy `min <= max` (rejecting `NaN` floats unless
/// `ieee_total` is `true`, in which case both bounds must be `NaN` together
/// or both non-`NaN`).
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
    if !flba_bounds_consistent(descr, Some(min_b), Some(max_b)) {
        return false;
    }
    match min_val {
        StatValueRef::Float16(_) => float_bounds_ordered::<F16>(min_val, max_val, ieee_total),
        StatValueRef::Float32(_) => float_bounds_ordered::<f32>(min_val, max_val, ieee_total),
        StatValueRef::Float64(_) => float_bounds_ordered::<f64>(min_val, max_val, ieee_total),
        _ => cmp_non_float_bounds(min_val, max_val) != Ordering::Greater,
    }
}

/// Decodes raw Parquet statistics bytes into a typed [`StatValueRef`],
/// validating byte width (accepting `1..=type_length` prefix-truncated bounds
/// for plain unannotated `FIXED_LEN_BYTE_ARRAY`, and requiring exact width for
/// annotated `FIXED_LEN_BYTE_ARRAY` types such as `UUID`, `DECIMAL`, and
/// `FLOAT16`) and handling empty `BYTE_ARRAY` decimals as `0`.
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
            if expected_len == 0 {
                return None;
            }
            if matches!(descr.logical_type(), Some(LogicalType::Float16)) && expected_len == 2 {
                let arr: [u8; 2] = bytes.try_into().ok()?;
                Some(StatValueRef::Float16(F16::from_le_bytes(arr)))
            } else if is_decimal {
                if bytes.len() != expected_len {
                    return None;
                }
                Int256::from_be_signed(bytes).map(StatValueRef::Decimal)
            } else if is_plain_flba(descr) {
                if bytes.is_empty() || bytes.len() > expected_len {
                    return None;
                }
                Some(StatValueRef::Bytes(bytes))
            } else {
                if bytes.len() != expected_len {
                    return None;
                }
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

/// Compares two non-floating-point decoded statistics bounds of matching variant.
pub(crate) fn cmp_non_float_bounds(a: StatValueRef<'_>, b: StatValueRef<'_>) -> Ordering {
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

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn every_binary16_pattern_matches_reference() {
        let mut actual: Vec<_> = (0..=u16::MAX).map(F16::from_bits).collect();
        let mut expected: Vec<_> = (0..=u16::MAX).map(f16::from_bits).collect();
        for (&native, &reference) in actual.iter().zip(&expected) {
            assert_eq!(native.is_nan(), reference.is_nan());
            let (widened, target) = (native.to_f64(), reference.to_f64());
            if target.is_nan() {
                assert!(widened.is_nan());
            } else {
                assert_eq!(widened.to_bits(), target.to_bits());
                assert_eq!(F16::from_f64(target).to_bits(), reference.to_bits());
            }
            for bits in [
                0,
                0x8000,
                0x7c00,
                0xfc00,
                0x7e01,
                native.to_bits(),
                native.to_bits() ^ 1,
                !native.to_bits(),
            ] {
                let other = F16::from_bits(bits);
                let other_ref = f16::from_bits(bits);
                assert_eq!(native == other, reference == other_ref);
                assert_eq!(
                    native.partial_cmp(&other),
                    reference.partial_cmp(&other_ref)
                );
            }
        }
        actual.sort_unstable_by(F16::total_cmp);
        expected.sort_unstable_by(f16::total_cmp);
        assert!(
            actual
                .into_iter()
                .map(F16::to_bits)
                .eq(expected.into_iter().map(f16::to_bits))
        );
    }

    #[test]
    fn rounds_at_every_binary16_midpoint() {
        for lower in 0..F16::INFINITY.to_bits() {
            let upper = lower + 1;
            let a = f16::from_bits(lower).to_f64();
            let b = if upper == F16::INFINITY.to_bits() {
                65_536.0
            } else {
                f16::from_bits(upper).to_f64()
            };
            let mid = f64::midpoint(a, b);
            let tie = f16::from_f64(mid).to_bits();
            assert_eq!(tie, if lower & 1 == 0 { lower } else { upper });
            for (x, expected) in [(mid.next_down(), lower), (mid, tie), (mid.next_up(), upper)] {
                assert_eq!(F16::from_f64(x).to_bits(), expected);
                assert_eq!(F16::from_f64(-x).to_bits(), expected | 0x8000);
            }
        }
        assert!(F16::from_f64(f64::from_bits(0x7ff0_0000_0000_0001)).is_nan());
    }
}
