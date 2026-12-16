//! IEEE 754 binary16 value wrapper (`FLOAT16` Parquet logical type).

use std::cmp::Ordering;

/// IEEE 754 binary16 bits, with numeric comparison semantics and explicit
/// total ordering for Parquet metadata bounds and statistics.
#[derive(Debug, Clone, Copy)]
pub struct F16(u16);

impl F16 {
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self(0);
    /// Negative zero (`-0.0`).
    pub const NEG_ZERO: Self = Self(0x8000);
    /// Positive infinity (`+inf`).
    pub const INFINITY: Self = Self(0x7c00);
    /// Negative infinity (`-inf`).
    pub const NEG_INFINITY: Self = Self(0xfc00);

    /// Wraps raw IEEE 754 binary16 bits.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Returns the underlying IEEE 754 binary16 bits.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Decodes a binary16 value from its little-endian wire bytes.
    #[inline]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; 2]) -> Self {
        Self(u16::from_le_bytes(bytes))
    }

    /// Encodes this binary16 value as little-endian wire bytes.
    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 2] {
        self.0.to_le_bytes()
    }

    /// Returns `true` if the sign bit is set (including `-0.0` and negative NaNs).
    #[inline]
    #[must_use]
    pub const fn is_sign_negative(self) -> bool {
        self.0 & 0x8000 != 0
    }

    /// Returns `true` if this value is NaN.
    #[inline]
    #[must_use]
    pub const fn is_nan(self) -> bool {
        self.0 & 0x7fff > Self::INFINITY.0
    }

    /// Widens this binary16 value losslessly to binary64.
    #[must_use]
    pub fn to_f64(self) -> f64 {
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
    #[must_use]
    pub fn from_f64(value: f64) -> Self {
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

    /// Converts a binary32 value with round-to-nearest, ties-to-even.
    #[inline]
    #[must_use]
    pub fn from_f32(value: f32) -> Self {
        Self::from_f64(f64::from(value))
    }

    fn order_key(self) -> u16 {
        if self.is_sign_negative() {
            !self.0
        } else {
            self.0 | 0x8000
        }
    }

    /// Returns the IEEE 754 total ordering between `self` and `other`.
    #[inline]
    #[must_use]
    pub fn total_cmp(&self, other: &Self) -> Ordering {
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
