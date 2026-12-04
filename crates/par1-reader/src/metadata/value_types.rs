//! Column value-type classification (float and decimal columns) and signed
//! big-endian decimal byte decoding.
//!
//! Shared by filter compilation, statistics pruning, and page-index
//! validation, so it depends only on `par1_format` and `arrow_buffer`,
//! and on no other module of this crate.

use arrow_buffer::i256;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ConvertedType, LogicalType, Type as PhysicalType};
use std::cmp::Ordering;

/// IEEE 754 binary16 bits, with numeric comparison for predicates and
/// explicit total ordering for statistics.
#[derive(Debug, Clone, Copy)]
pub(crate) struct F16(u16);

impl F16 {
    pub(crate) const ZERO: Self = Self(0);
    pub(crate) const NEG_ZERO: Self = Self(0x8000);
    pub(crate) const INFINITY: Self = Self(0x7c00);
    pub(crate) const NEG_INFINITY: Self = Self(0xfc00);

    pub(crate) const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    pub(crate) const fn to_bits(self) -> u16 {
        self.0
    }

    pub(crate) const fn from_le_bytes(bytes: [u8; 2]) -> Self {
        Self(u16::from_le_bytes(bytes))
    }

    pub(crate) const fn to_le_bytes(self) -> [u8; 2] {
        self.0.to_le_bytes()
    }

    pub(crate) const fn is_sign_negative(self) -> bool {
        self.0 & 0x8000 != 0
    }

    pub(crate) const fn is_nan(self) -> bool {
        self.0 & 0x7fff > Self::INFINITY.0
    }

    pub(crate) fn to_f64(self) -> f64 {
        let fraction = self.0 & 0x03ff;
        let exponent = (self.0 >> 10) & 0x1f;
        let sign = u64::from(self.0 & 0x8000) << 48;
        let magnitude = match exponent {
            0 => (f64::from(fraction) * (1.0 / 16_777_216.0)).to_bits(),
            31 => {
                let quiet = if fraction == 0 { 0 } else { 1 << 51 };
                f64::INFINITY.to_bits() | (u64::from(fraction) << 42) | quiet
            }
            _ => (u64::from(exponent + 1008) << 52) | (u64::from(fraction) << 42),
        };
        f64::from_bits(sign | magnitude)
    }

    /// Converts a binary64 value with round-to-nearest, ties-to-even.
    pub(crate) fn from_f64(value: f64) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 48) as u16) & 0x8000;
        let fraction = bits & ((1 << 52) - 1);
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let significand = fraction | (1 << 52);
        let magnitude = match exponent {
            1024 if fraction != 0 => Self::INFINITY.0 | 0x0200 | (fraction >> 42) as u16,
            16.. => Self::INFINITY.0,
            ..=-26 => 0,
            -25..=-15 => {
                // Subnormal units are 2^-24, including the tie at 2^-25.
                round_even(significand, (28 - exponent) as u32)
            }
            _ => {
                // The implicit leading bit also carries into the exponent
                // when rounding reaches the next binade (or infinity).
                (((exponent + 14) as u16) << 10) + round_even(significand, 42)
            }
        };
        Self(sign | magnitude)
    }

    #[cfg(test)]
    pub(crate) fn from_f32(value: f32) -> Self {
        Self::from_f64(f64::from(value))
    }

    fn order_key(self) -> u16 {
        if self.is_sign_negative() {
            !self.0
        } else {
            self.0 | 0x8000
        }
    }

    pub(crate) fn total_cmp(&self, other: &Self) -> Ordering {
        self.order_key().cmp(&other.order_key())
    }
}

fn round_even(bits: u64, shift: u32) -> u16 {
    let whole = bits >> shift;
    let fraction = bits & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    (whole + u64::from(fraction > half || (fraction == half && whole & 1 != 0))) as u16
}

impl PartialEq for F16 {
    fn eq(&self, other: &Self) -> bool {
        !self.is_nan() && (self.0 == other.0 || (self.0 | other.0) & 0x7fff == 0)
    }
}

impl PartialOrd for F16 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            None
        } else if (self.0 | other.0) & 0x7fff == 0 {
            Some(Ordering::Equal)
        } else {
            Some(self.total_cmp(other))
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
                native.0,
                native.0 ^ 1,
                !native.0,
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
        for lower in 0..F16::INFINITY.0 {
            let upper = lower + 1;
            let a = f16::from_bits(lower).to_f64();
            let b = if upper == F16::INFINITY.0 {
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
