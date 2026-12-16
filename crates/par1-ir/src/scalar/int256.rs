use std::cmp::Ordering;

/// A signed 256-bit integer, as a low unsigned and a high signed limb.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Int256 {
    /// Low 128 bits.
    pub low: u128,
    /// High 128 bits.
    pub high: i128,
}

impl Ord for Int256 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.high
            .cmp(&other.high)
            .then_with(|| self.low.cmp(&other.low))
    }
}

impl PartialOrd for Int256 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Int256 {
    /// Zero.
    pub const ZERO: Self = Self { low: 0, high: 0 };
    /// The smallest signed 256-bit integer.
    pub const MIN: Self = Self {
        low: 0,
        high: i128::MIN,
    };
    /// The largest signed 256-bit integer.
    pub const MAX: Self = Self {
        low: u128::MAX,
        high: i128::MAX,
    };

    /// Sign-extends a signed 128-bit integer.
    #[must_use]
    pub const fn from_i128(value: i128) -> Self {
        Self {
            low: value as u128,
            high: value >> 127,
        }
    }

    /// Narrows this integer, returning `None` if it does not fit in `i128`.
    #[must_use]
    pub const fn to_i128(self) -> Option<i128> {
        let low = self.low as i128;
        if self.high == low >> 127 {
            Some(low)
        } else {
            None
        }
    }

    /// Decodes a full-width big-endian two's-complement integer.
    #[must_use]
    pub fn from_be_bytes(bytes: [u8; 32]) -> Self {
        let (high, low) = bytes.split_at(16);
        Self {
            low: u128::from_be_bytes(low.try_into().expect("16 bytes")),
            high: i128::from_be_bytes(high.try_into().expect("16 bytes")),
        }
    }

    /// Encodes this integer as full-width big-endian two's complement.
    #[must_use]
    pub fn to_be_bytes(self) -> [u8; 32] {
        let mut bytes = [0; 32];
        let (high, low) = bytes.split_at_mut(16);
        high.copy_from_slice(&self.high.to_be_bytes());
        low.copy_from_slice(&self.low.to_be_bytes());
        bytes
    }

    /// Decodes a big-endian two's-complement integer of arbitrary width.
    ///
    /// An empty slice represents zero. Returns `None` if bytes beyond the
    /// last 32 are not all redundant sign extension.
    #[must_use]
    pub fn from_be_signed(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return Some(Self::ZERO);
        }
        let (prefix, tail) = bytes.split_at(bytes.len().saturating_sub(32));
        let pad = if tail[0] & 0x80 == 0 { 0 } else { 0xff };
        if prefix.iter().any(|&byte| byte != pad) {
            return None;
        }
        let mut full = [pad; 32];
        full[32 - tail.len()..].copy_from_slice(tail);
        Some(Self::from_be_bytes(full))
    }

    /// Returns the next larger integer, or `None` at [`Self::MAX`].
    #[must_use]
    pub fn checked_next(self) -> Option<Self> {
        let (low, carry) = self.low.overflowing_add(1);
        let high = self.high.checked_add(i128::from(carry))?;
        Some(Self { low, high })
    }

    /// Returns the next smaller integer, or `None` at [`Self::MIN`].
    #[must_use]
    pub fn checked_prev(self) -> Option<Self> {
        let (low, borrow) = self.low.overflowing_sub(1);
        let high = self.high.checked_sub(i128::from(borrow))?;
        Some(Self { low, high })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_signed_high_then_unsigned_low() {
        let expected = [
            Int256::MIN,
            Int256 {
                high: -2,
                low: u128::MAX,
            },
            Int256 { high: -1, low: 0 },
            Int256::from_i128(-1),
            Int256::ZERO,
            Int256 {
                high: 0,
                low: 1 << 127,
            },
            Int256 {
                high: 0,
                low: u128::MAX,
            },
            Int256 { high: 1, low: 0 },
            Int256::MAX,
        ];
        let mut reversed = expected;
        reversed.reverse();
        reversed.sort_unstable();
        assert_eq!(reversed, expected);
        for [a, b] in expected.windows(2).map(|pair| [pair[0], pair[1]]) {
            assert!(a < b);
        }
    }

    #[test]
    fn narrows_only_if_high_is_the_sign_extension() {
        for value in [i128::MIN, -1, 0, 1, i128::MAX] {
            let wide = Int256::from_i128(value);
            assert_eq!(wide.low, value as u128);
            assert_eq!(wide.high, if value < 0 { -1 } else { 0 });
            assert_eq!(wide.to_i128(), Some(value));
        }
        let under = Int256::from_i128(i128::MIN).checked_prev().unwrap();
        let over = Int256::from_i128(i128::MAX).checked_next().unwrap();
        for value in [Int256::MIN, under, over, Int256::MAX] {
            assert_eq!(value.to_i128(), None);
        }
    }

    #[test]
    fn steps_across_limb_boundaries_without_wrapping() {
        for high in [i128::MIN, -2, -1, 0, 1, i128::MAX - 1] {
            let last = Int256 {
                high,
                low: u128::MAX,
            };
            let next = Int256 {
                high: high + 1,
                low: 0,
            };
            assert_eq!(last.checked_next(), Some(next));
            assert_eq!(next.checked_prev(), Some(last));
        }
        assert_eq!(Int256::MIN.checked_prev(), None);
        assert_eq!(Int256::MAX.checked_next(), None);
        assert_eq!(
            Int256::MIN.checked_next(),
            Some(Int256 {
                low: 1,
                ..Int256::MIN
            })
        );
        assert_eq!(
            Int256::MAX.checked_prev(),
            Some(Int256 {
                low: u128::MAX - 1,
                ..Int256::MAX
            })
        );
    }

    #[test]
    fn reads_big_endian_bytes_at_any_width_in_range() {
        for (bytes, value) in [
            (&[][..], 0),
            (&[0x7f], 127),
            (&[0x80], -128),
            (&[0xff], -1),
            (&[0, 0x80], 128),
            (&[0xff, 0x7f], -129),
        ] {
            assert_eq!(
                Int256::from_be_signed(bytes),
                Some(Int256::from_i128(value))
            );
        }
        let mut min = [0; 32];
        min[0] = 0x80;
        let mut max = [0xff; 32];
        max[0] = 0x7f;
        for (bytes, value, extension) in [(min, Int256::MIN, 0xff), (max, Int256::MAX, 0)] {
            assert_eq!(Int256::from_be_bytes(bytes), value);
            assert_eq!(value.to_be_bytes(), bytes);
            assert_eq!(Int256::from_be_signed(&bytes), Some(value));
            let mut extended = [extension; 33];
            extended[1..].copy_from_slice(&bytes);
            assert_eq!(Int256::from_be_signed(&extended), Some(value));
            extended[0] = !extension;
            assert_eq!(Int256::from_be_signed(&extended), None);
            let mut extended = [extension; 96];
            extended[64..].copy_from_slice(&bytes);
            assert_eq!(Int256::from_be_signed(&extended), Some(value));
            extended[32] ^= 1;
            assert_eq!(Int256::from_be_signed(&extended), None);
        }
    }

    #[test]
    fn preserves_big_endian_limb_order() {
        let bytes = std::array::from_fn(|i| i as u8 | 0x80);
        let value = Int256::from_be_bytes(bytes);
        assert_eq!(value.high as u128, 0x808182838485868788898a8b8c8d8e8f);
        assert_eq!(value.low, 0x909192939495969798999a9b9c9d9e9f);
        assert_eq!(value.to_be_bytes(), bytes);
    }
}
