//! Statistics of a column chunk or a page: min and max as PLAIN-encoded
//! bytes, null, distinct and NaN counts, and the flags that decide which
//! fields of the Thrift `Statistics` struct are written.
//!
//! Instead of per-type enum variants, [`Statistics`] stores raw PLAIN bytes
//! (interpreted via the column's physical type), and [`StatValue`] keeps
//! values of up to [`INLINE_LEN`] bytes inline so numeric statistics never
//! allocate.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;

use crate::thrift::StructWriter;
use crate::types::Type;

/// The longest value a [`StatValue`] stores without allocating.
pub const INLINE_LEN: usize = 16;

/// A PLAIN-encoded min or max value: little endian for numbers, one byte (0
/// or 1) for a `BOOLEAN`, 12 bytes for an `INT96`, the bytes themselves for
/// byte arrays.
///
/// Values of at most [`INLINE_LEN`] bytes are stored inline.
#[derive(Clone)]
pub struct StatValue(Repr);

#[derive(Clone)]
enum Repr {
    Inline { len: u8, bytes: [u8; INLINE_LEN] },
    Heap(Box<[u8]>),
}

impl StatValue {
    /// A value holding a copy of `bytes`.
    #[inline]
    pub fn new(bytes: &[u8]) -> Self {
        if bytes.len() <= INLINE_LEN {
            let mut inline = [0; INLINE_LEN];
            inline[..bytes.len()].copy_from_slice(bytes);
            Self(Repr::Inline {
                len: bytes.len() as u8,
                bytes: inline,
            })
        } else {
            Self(Repr::Heap(bytes.into()))
        }
    }

    /// A value holding `bytes`, which it keeps unless they fit inline.
    #[inline]
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        if bytes.len() <= INLINE_LEN {
            Self::new(&bytes)
        } else {
            Self(Repr::Heap(bytes.into_boxed_slice()))
        }
    }

    /// The PLAIN-encoded bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.0 {
            Repr::Inline { len, bytes } => &bytes[..usize::from(*len)],
            Repr::Heap(bytes) => bytes,
        }
    }

    /// Whether the value is stored inline, without an allocation.
    #[inline]
    pub fn is_inline(&self) -> bool {
        matches!(self.0, Repr::Inline { .. })
    }
}

impl Default for StatValue {
    fn default() -> Self {
        Self::new(&[])
    }
}

impl Deref for StatValue {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for StatValue {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl PartialEq for StatValue {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for StatValue {}

impl Hash for StatValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl fmt::Debug for StatValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StatValue({:?})", self.as_bytes())
    }
}

impl From<&[u8]> for StatValue {
    fn from(bytes: &[u8]) -> Self {
        Self::new(bytes)
    }
}

impl From<Vec<u8>> for StatValue {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_vec(bytes)
    }
}

impl From<bool> for StatValue {
    fn from(v: bool) -> Self {
        Self::new(&[u8::from(v)])
    }
}

macro_rules! stat_value_from_number {
    ($($ty:ty),*) => {
        $(
            impl From<$ty> for StatValue {
                fn from(v: $ty) -> Self {
                    Self::new(&v.to_le_bytes())
                }
            }
        )*
    };
}

stat_value_from_number!(i32, i64, u32, u64, f32, f64);

/// The width of the PLAIN values of a fixed-width type.
pub(crate) fn fixed_width(t: Type) -> Option<usize> {
    match t {
        Type::BOOLEAN => Some(1),
        Type::INT32 | Type::FLOAT => Some(4),
        Type::INT64 | Type::DOUBLE => Some(8),
        Type::INT96 => Some(12),
        Type::BYTE_ARRAY | Type::FIXED_LEN_BYTE_ARRAY => None,
    }
}

/// Normalizes a min or max value `v` of type `t`: cuts it to the width of a
/// fixed-width type (0 or 1 for `BOOLEAN`), returning `None` if shorter than
/// the width.
pub(crate) fn cut_to_width(v: &[u8], t: Type) -> Option<&[u8]> {
    let Some(width) = fixed_width(t) else {
        return Some(v);
    };
    let v = v.get(..width)?;
    Some(match t {
        Type::BOOLEAN if v[0] != 0 => &[1],
        Type::BOOLEAN => &[0],
        _ => v,
    })
}

/// Which Thrift `Statistics` fields carry min and max on the wire.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MinMaxEncoding {
    /// Write only the current `min_value` and `max_value` fields.
    #[default]
    Current,
    /// Write `min_value`/`max_value` and also the deprecated `min`/`max`
    /// fields (valid for signed sort orders).
    CurrentAndDeprecated,
    /// Write only the deprecated `min` and `max` fields.
    DeprecatedOnly,
}

impl MinMaxEncoding {
    /// Whether `min_value` and `max_value` (fields 6 and 5) are written.
    #[inline]
    pub const fn writes_current(self) -> bool {
        matches!(self, Self::Current | Self::CurrentAndDeprecated)
    }

    /// Whether deprecated `min` and `max` (fields 2 and 1) are written.
    #[inline]
    pub const fn writes_deprecated(self) -> bool {
        matches!(self, Self::CurrentAndDeprecated | Self::DeprecatedOnly)
    }
}

/// The statistics of a column chunk or a page.
///
/// Which Thrift fields carry `min` and `max` is controlled by
/// [`MinMaxEncoding`]. The exactness flags are always written.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Statistics {
    min: Option<StatValue>,
    max: Option<StatValue>,
    distinct_count: Option<u64>,
    null_count: Option<u64>,
    nan_count: Option<u64>,
    is_min_value_exact: bool,
    is_max_value_exact: bool,
    min_max_encoding: MinMaxEncoding,
}

impl Statistics {
    /// Creates statistics with exact `min` and `max` where set, using
    /// [`MinMaxEncoding::Current`] and no counts.
    pub fn new(min: Option<StatValue>, max: Option<StatValue>) -> Self {
        Self {
            is_min_value_exact: min.is_some(),
            is_max_value_exact: max.is_some(),
            min,
            max,
            distinct_count: None,
            null_count: None,
            nan_count: None,
            min_max_encoding: MinMaxEncoding::Current,
        }
    }

    /// Sets the number of null values.
    pub fn with_null_count(self, null_count: Option<u64>) -> Self {
        Self { null_count, ..self }
    }

    /// Sets the number of distinct values.
    pub fn with_distinct_count(self, distinct_count: Option<u64>) -> Self {
        Self {
            distinct_count,
            ..self
        }
    }

    /// Sets whether the min is the exact minimum rather than a lower bound.
    pub fn with_min_is_exact(self, is_min_value_exact: bool) -> Self {
        Self {
            is_min_value_exact,
            ..self
        }
    }

    /// Sets whether the max is the exact maximum rather than an upper bound.
    pub fn with_max_is_exact(self, is_max_value_exact: bool) -> Self {
        Self {
            is_max_value_exact,
            ..self
        }
    }

    /// Sets which Thrift fields carry min and max.
    pub fn with_min_max_encoding(self, min_max_encoding: MinMaxEncoding) -> Self {
        Self {
            min_max_encoding,
            ..self
        }
    }

    /// Sets the NaN count of a floating point column.
    pub fn with_nan_count(self, nan_count: Option<u64>) -> Self {
        Self { nan_count, ..self }
    }

    /// Replaces min and max, keeping every other field.
    pub fn with_min_max(self, min: Option<StatValue>, max: Option<StatValue>) -> Self {
        Self { min, max, ..self }
    }

    /// The min, if known.
    #[inline]
    pub fn min(&self) -> Option<&StatValue> {
        self.min.as_ref()
    }

    /// The max, if known.
    #[inline]
    pub fn max(&self) -> Option<&StatValue> {
        self.max.as_ref()
    }

    /// The PLAIN-encoded min, if known.
    #[inline]
    pub fn min_bytes(&self) -> Option<&[u8]> {
        self.min.as_deref()
    }

    /// The PLAIN-encoded max, if known.
    #[inline]
    pub fn max_bytes(&self) -> Option<&[u8]> {
        self.max.as_deref()
    }

    /// The number of distinct values, if known.
    #[inline]
    pub fn distinct_count(&self) -> Option<u64> {
        self.distinct_count
    }

    /// The number of nulls, if known.
    #[inline]
    pub fn null_count(&self) -> Option<u64> {
        self.null_count
    }

    /// The number of NaNs of a floating point column, if known.
    #[inline]
    pub fn nan_count(&self) -> Option<u64> {
        self.nan_count
    }

    /// Whether the min is set and exact.
    #[inline]
    pub fn min_is_exact(&self) -> bool {
        self.min.is_some() && self.is_min_value_exact
    }

    /// Whether the max is set and exact.
    #[inline]
    pub fn max_is_exact(&self) -> bool {
        self.max.is_some() && self.is_max_value_exact
    }

    /// Which Thrift fields carry min and max.
    #[inline]
    pub fn min_max_encoding(&self) -> MinMaxEncoding {
        self.min_max_encoding
    }

    /// Writes the fields of the Thrift `Statistics` struct and its stop byte:
    /// counts that do not fit an `i64` are left out, and the exactness flags
    /// are always written.
    pub fn write_thrift(&self, w: &mut StructWriter<'_>) {
        let min = self.min_bytes();
        let max = self.max_bytes();
        let encoding = self.min_max_encoding();

        w.opt_binary(1, max.filter(|_| encoding.writes_deprecated()));
        w.opt_binary(2, min.filter(|_| encoding.writes_deprecated()));
        w.opt_i64(3, self.null_count().and_then(|v| i64::try_from(v).ok()));
        w.opt_i64(4, self.distinct_count().and_then(|v| i64::try_from(v).ok()));
        w.opt_binary(5, max.filter(|_| encoding.writes_current()));
        w.opt_binary(6, min.filter(|_| encoding.writes_current()));
        w.opt_bool(7, Some(self.max_is_exact()));
        w.opt_bool(8, Some(self.min_is_exact()));
        w.opt_i64(9, self.nan_count().and_then(|v| i64::try_from(v).ok()));
        w.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_up_to_inline_len_do_not_allocate() {
        for len in 0..40 {
            let bytes: Vec<u8> = (0..len as u8).collect();
            let v = StatValue::new(&bytes);
            assert_eq!(v.as_bytes(), bytes.as_slice());
            assert_eq!(v.is_inline(), len <= INLINE_LEN);
            assert_eq!(StatValue::from_vec(bytes.clone()), v);
        }
        assert_eq!(StatValue::from(-2i32).as_bytes(), (-2i32).to_le_bytes());
        assert_eq!(StatValue::from(true).as_bytes(), [1]);
        assert_eq!(StatValue::from(1.5f64).as_bytes(), 1.5f64.to_le_bytes());
        assert!(std::mem::size_of::<StatValue>() <= 24);
    }
}
