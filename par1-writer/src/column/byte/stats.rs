//! Statistics of byte string values, `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY`:
//! sort orders, running min / max, and min/max truncation rules. Byte arrays
//! of the supported Arrow types are never decimals, so they compare as
//! unsigned bytes.

use par1_format::statistics::{StatValue, Statistics};

use crate::stats::IndexOrder;

/// The order of a column's values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Order {
    Unsigned,
    Signed,
    Float16,
}

impl Order {
    /// `a > b` for values of equal length.
    pub(crate) fn greater(self, a: &[u8], b: &[u8]) -> bool {
        match self {
            Self::Unsigned => a > b,
            Self::Signed => match (a.split_first(), b.split_first()) {
                (Some((x, a)), Some((y, b))) if x == y => a > b,
                (Some((x, _)), Some((y, _))) => (*x as i8) > (*y as i8),
                _ => a.len() > b.len(),
            },
            Self::Float16 => f16_key(f16_bits(a)) > f16_key(f16_bits(b)),
        }
    }

    /// [`Self::greater`] as an [`IndexOrder`].
    pub(crate) fn index_order(self) -> IndexOrder {
        match self {
            Self::Unsigned => |a, b| Order::Unsigned.greater(a, b),
            Self::Signed => |a, b| Order::Signed.greater(a, b),
            Self::Float16 => |a, b| Order::Float16.greater(a, b),
        }
    }

    pub(crate) fn is_nan(self, v: &[u8]) -> bool {
        self == Self::Float16 && f16_is_nan(f16_bits(v))
    }
}

#[inline(always)]
pub(super) fn f16_bits(v: &[u8]) -> u16 {
    u16::from_le_bytes([v[0], v[1]])
}

#[inline(always)]
pub(crate) fn f16_is_nan(bits: u16) -> bool {
    bits & 0x7FFF > 0x7C00
}

/// Maps `Float16` bits to an integer ordered like `total_cmp`. The mapping
/// is its own inverse.
#[inline(always)]
pub(crate) fn f16_key(bits: u16) -> i16 {
    let b = bits as i16;
    b ^ ((((b >> 15) as u16) >> 1) as i16)
}

/// Running min and max of byte values: a non-NaN value always replaces a NaN,
/// and a NaN never replaces a non-NaN value.
#[derive(Debug, Default)]
pub(crate) struct ByteMinMax {
    min: Vec<u8>,
    max: Vec<u8>,
    set: bool,
}

impl ByteMinMax {
    pub(crate) fn merge(&mut self, min: &[u8], max: &[u8], order: Order) {
        let replace = |cur: &[u8], val: &[u8], val_is_greater: bool| match (
            order.is_nan(cur),
            order.is_nan(val),
        ) {
            (false, true) => false,
            (true, false) => true,
            _ if val_is_greater => order.greater(val, cur),
            _ => order.greater(cur, val),
        };

        if !self.set || replace(&self.min, min, false) {
            self.min.clear();
            self.min.extend_from_slice(min);
        }

        if !self.set || replace(&self.max, max, true) {
            self.max.clear();
            self.max.extend_from_slice(max);
        }

        self.set = true;
    }

    pub(crate) fn get(&self) -> Option<(&[u8], &[u8])> {
        self.set
            .then_some((self.min.as_slice(), self.max.as_slice()))
    }

    pub(crate) fn clear(&mut self) {
        self.set = false;
    }
}

/// How min / max values are truncated.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Truncation {
    /// The column holds UTF-8, so truncation keeps whole characters.
    pub(crate) utf8: bool,
    /// For chunk and page header statistics.
    pub(crate) statistics: Option<usize>,
    /// For the column index.
    pub(crate) column_index: Option<usize>,
}

/// Truncates `data` to at most `length` bytes, returning whether it did.
pub(crate) fn truncate_min(data: &[u8], length: Option<usize>, utf8: bool) -> (Vec<u8>, bool) {
    length
        .filter(|l| data.len() > *l)
        .and_then(
            |l| match utf8.then(|| std::str::from_utf8(data).ok()).flatten() {
                Some(s) => truncate_utf8(s, l),
                None => Some(data[..l].to_vec()),
            },
        )
        .map(|t| (t, true))
        .unwrap_or_else(|| (data.to_vec(), false))
}

/// Truncates `data` to at most `length` bytes and increments it, so that it
/// stays an upper bound, returning whether it did.
pub(crate) fn truncate_max(data: &[u8], length: Option<usize>, utf8: bool) -> (Vec<u8>, bool) {
    length
        .filter(|l| data.len() > *l)
        .and_then(
            |l| match utf8.then(|| std::str::from_utf8(data).ok()).flatten() {
                Some(s) => truncate_and_increment_utf8(s, l),
                None => increment(data[..l].to_vec()),
            },
        )
        .map(|t| (t, true))
        .unwrap_or_else(|| (data.to_vec(), false))
}

/// The longest non-empty prefix of at most `length` bytes on a character
/// boundary. `data` is longer than `length`.
fn truncate_utf8(data: &str, length: usize) -> Option<Vec<u8>> {
    let split = (1..=length).rfind(|x| data.is_char_boundary(*x))?;
    Some(data.as_bytes()[..split].to_vec())
}

fn truncate_and_increment_utf8(data: &str, length: usize) -> Option<Vec<u8>> {
    // A character has at most 4 bytes
    let lower_bound = length.saturating_sub(3);
    let split = (lower_bound..=length).rfind(|x| data.is_char_boundary(*x))?;
    increment_utf8(data.get(..split)?)
}

/// Increments the last character that can be incremented without changing its
/// encoded length, dropping the characters after it.
fn increment_utf8(data: &str) -> Option<Vec<u8>> {
    for (idx, original) in data.char_indices().rev() {
        let len = original.len_utf8();

        if let Some(next) = char::from_u32(original as u32 + 1)
            && next.len_utf8() == len
        {
            let mut result = data.as_bytes()[..idx + len].to_vec();
            next.encode_utf8(&mut result[idx..]);
            return Some(result);
        }
    }

    None
}

/// Increments `data` as a big-endian number, or `None` if all bytes are 0xFF.
fn increment(mut data: Vec<u8>) -> Option<Vec<u8>> {
    for byte in data.iter_mut().rev() {
        let (incremented, overflow) = byte.overflowing_add(1);
        *byte = incremented;
        if !overflow {
            return Some(data);
        }
    }

    None
}

/// Statistics with min and max truncated to `length` for chunks and page headers.
pub(crate) fn truncated_statistics(
    min_max: Option<(&[u8], &[u8])>,
    null_count: u64,
    length: Option<usize>,
    utf8: bool,
    distinct: Option<u64>,
) -> Statistics {
    match min_max {
        Some((min, max)) => {
            let (min, min_truncated) = truncate_min(min, length, utf8);
            let (max, max_truncated) = truncate_max(max, length, utf8);

            Statistics::new(
                Some(StatValue::from_vec(min)),
                Some(StatValue::from_vec(max)),
            )
            .with_distinct_count(distinct)
            .with_null_count(Some(null_count))
            .with_min_is_exact(!min_truncated)
            .with_max_is_exact(!max_truncated)
        }
        None => Statistics::new(None, None)
            .with_distinct_count(distinct)
            .with_null_count(Some(null_count)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_matches_parquet_rules() {
        assert_eq!(
            truncate_min(b"abcdef", Some(3), false),
            (b"abc".to_vec(), true)
        );
        assert_eq!(
            truncate_max(b"abcdef", Some(3), false),
            // Spelled out, as the spell checker takes the word for a typo
            (vec![b'a', b'b', b'd'], true)
        );
        assert_eq!(
            truncate_max(b"ab\xff\xffz", Some(4), false),
            (b"ac\0\0".to_vec(), true)
        );
        assert_eq!(
            truncate_max(b"\xff\xff\xffz", Some(3), false),
            (b"\xff\xff\xffz".to_vec(), false)
        );
        assert_eq!(
            truncate_min(b"abc", Some(3), false),
            (b"abc".to_vec(), false)
        );
        assert_eq!(truncate_min(b"abc", None, false), (b"abc".to_vec(), false));

        // "é" is 2 bytes: whole characters only
        let s = "aéé".as_bytes();
        assert_eq!(truncate_min(s, Some(2), true), (b"a".to_vec(), true));
        assert_eq!(
            truncate_max(s, Some(4), true),
            ("aê".as_bytes().to_vec(), true)
        );
        assert_eq!(truncate_max(s, Some(2), true), (b"b".to_vec(), true));

        // Not valid UTF-8: treated as binary
        assert_eq!(
            truncate_max(b"a\xff\xfe", Some(2), true),
            (b"b\0".to_vec(), true)
        );

        // The largest 1-byte character cannot be incremented within 1 byte
        assert_eq!(
            truncate_max(b"\x7f\x7fz", Some(2), true),
            (b"\x7f\x7fz".to_vec(), false)
        );
    }
}
