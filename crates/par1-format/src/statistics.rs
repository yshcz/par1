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

use crate::thrift::StructEncoder;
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
/// [`MinMaxEncoding`].
///
/// Each exactness flag has two layers: the Thrift field as written or read
/// ([`Self::raw_min_is_exact`], `None` when the field is absent) and the
/// exactness a reader goes by ([`Self::min_is_exact`]), which for an absent
/// field is the one assumed for the column's type. The flags are written
/// unless absent.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Statistics {
    min: Option<StatValue>,
    max: Option<StatValue>,
    distinct_count: Option<u64>,
    null_count: Option<u64>,
    nan_count: Option<u64>,
    min_exact: Exactness,
    max_exact: Exactness,
    min_max_encoding: MinMaxEncoding,
}

/// An `is_min_value_exact` or `is_max_value_exact` flag.
///
/// Invariant: `raw == Some(b)` implies `exact == b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Exactness {
    /// The Thrift field, `None` when absent.
    raw: Option<bool>,
    /// Whether the value is exact: `raw` if set, else what is assumed.
    exact: bool,
}

impl Exactness {
    const fn explicit(exact: bool) -> Self {
        Self {
            raw: Some(exact),
            exact,
        }
    }

    const fn with_raw(self, raw: Option<bool>) -> Self {
        match raw {
            Some(exact) => Self::explicit(exact),
            None => Self { raw: None, ..self },
        }
    }
}

impl Default for Statistics {
    /// The same as `Statistics::new(None, None)`.
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl Statistics {
    /// Creates statistics with exact `min` and `max` where set, using
    /// [`MinMaxEncoding::Current`] and no counts.
    pub fn new(min: Option<StatValue>, max: Option<StatValue>) -> Self {
        Self {
            min_exact: Exactness::explicit(min.is_some()),
            max_exact: Exactness::explicit(max.is_some()),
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

    /// Sets whether the min is the exact minimum rather than a lower bound,
    /// as an explicit `is_min_value_exact` flag.
    pub fn with_min_is_exact(self, is_min_value_exact: bool) -> Self {
        Self {
            min_exact: Exactness::explicit(is_min_value_exact),
            ..self
        }
    }

    /// Sets whether the max is the exact maximum rather than an upper bound,
    /// as an explicit `is_max_value_exact` flag.
    pub fn with_max_is_exact(self, is_max_value_exact: bool) -> Self {
        Self {
            max_exact: Exactness::explicit(is_max_value_exact),
            ..self
        }
    }

    /// Sets the `is_min_value_exact` Thrift field itself. `Some(exact)` is
    /// [`Self::with_min_is_exact`]; `None` marks the field absent and keeps
    /// the exactness [`Self::min_is_exact`] reports, which is then the one
    /// assumed without the flag. To read an absent flag the way a footer
    /// does, set the assumed exactness first:
    ///
    /// ```
    /// # use par1_format::statistics::{StatValue, Statistics};
    /// let s = Statistics::new(Some(StatValue::from(1i32)), None)
    ///     .with_min_is_exact(true)
    ///     .with_raw_min_is_exact(None);
    /// assert_eq!((s.min_is_exact(), s.raw_min_is_exact()), (true, None));
    /// ```
    pub fn with_raw_min_is_exact(self, raw: Option<bool>) -> Self {
        Self {
            min_exact: self.min_exact.with_raw(raw),
            ..self
        }
    }

    /// Sets the `is_max_value_exact` Thrift field itself, as
    /// [`Self::with_raw_min_is_exact`] does for the min.
    pub fn with_raw_max_is_exact(self, raw: Option<bool>) -> Self {
        Self {
            max_exact: self.max_exact.with_raw(raw),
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

    /// Whether the min is set and exact. Without an `is_min_value_exact`
    /// flag, a footer's min counts as exact for fixed-width types and as a
    /// (possibly truncated) lower bound for byte arrays.
    #[inline]
    pub fn min_is_exact(&self) -> bool {
        self.min.is_some() && self.min_exact.exact
    }

    /// Whether the max is set and exact. Without an `is_max_value_exact`
    /// flag, a footer's max counts as exact for fixed-width types and as a
    /// (possibly truncated) upper bound for byte arrays.
    #[inline]
    pub fn max_is_exact(&self) -> bool {
        self.max.is_some() && self.max_exact.exact
    }

    /// The `is_min_value_exact` Thrift field (8) as read or set, `None` when
    /// absent: whether the min is exact is then unknown (an assumption
    /// [`Self::min_is_exact`] makes). Independent of whether a min is set.
    #[inline]
    pub fn raw_min_is_exact(&self) -> Option<bool> {
        self.min_exact.raw
    }

    /// The `is_max_value_exact` Thrift field (7) as read or set, `None` when
    /// absent: whether the max is exact is then unknown (an assumption
    /// [`Self::max_is_exact`] makes). Independent of whether a max is set.
    #[inline]
    pub fn raw_max_is_exact(&self) -> Option<bool> {
        self.max_exact.raw
    }

    /// The `is_min_value_exact` flag to write: absent if absent, else
    /// [`Self::min_is_exact`] (false without a min).
    #[inline]
    pub(crate) fn min_is_exact_field(&self) -> Option<bool> {
        self.min_exact.raw.map(|_| self.min_is_exact())
    }

    /// The `is_max_value_exact` flag to write: absent if absent, else
    /// [`Self::max_is_exact`] (false without a max).
    #[inline]
    pub(crate) fn max_is_exact_field(&self) -> Option<bool> {
        self.max_exact.raw.map(|_| self.max_is_exact())
    }

    /// Which Thrift fields carry min and max.
    #[inline]
    pub fn min_max_encoding(&self) -> MinMaxEncoding {
        self.min_max_encoding
    }

    /// Writes the fields of the Thrift `Statistics` struct and its stop byte:
    /// counts that do not fit an `i64` are left out, and so are the
    /// exactness flags that are absent ([`Self::raw_min_is_exact`]); a
    /// present flag is written as [`Self::min_is_exact`] (false without a
    /// min).
    pub fn write_thrift(&self, w: &mut StructEncoder<'_>) {
        let min = self.min_bytes();
        let max = self.max_bytes();
        let encoding = self.min_max_encoding();

        w.opt_binary(1, max.filter(|_| encoding.writes_deprecated()));
        w.opt_binary(2, min.filter(|_| encoding.writes_deprecated()));
        w.opt_i64(3, self.null_count().and_then(|v| i64::try_from(v).ok()));
        w.opt_i64(4, self.distinct_count().and_then(|v| i64::try_from(v).ok()));
        w.opt_binary(5, max.filter(|_| encoding.writes_current()));
        w.opt_binary(6, min.filter(|_| encoding.writes_current()));
        w.opt_bool(7, self.max_is_exact_field());
        w.opt_bool(8, self.min_is_exact_field());
        w.opt_i64(9, self.nan_count().and_then(|v| i64::try_from(v).ok()));
        w.end();
    }
}

#[cfg(test)]
mod tests {
    use std::hash::BuildHasher;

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

    /// Fields 7 and 8 (`is_max_value_exact`, `is_min_value_exact`) as
    /// `write_thrift` and `PageStatistics` write them.
    fn written_flags(s: &Statistics) -> (Option<bool>, Option<bool>) {
        let mut out = Vec::new();
        s.write_thrift(&mut StructEncoder::new(&mut out));
        let mut r = crate::thrift::Decoder::new(&out);
        let (mut last, mut flags) = (0, (None, None));
        while let Some(f) = r.next_field(&mut last).unwrap() {
            match f.id {
                7 => flags.0 = Some(f.bool().unwrap()),
                8 => flags.1 = Some(f.bool().unwrap()),
                _ => r.skip(f.ty).unwrap(),
            }
        }
        assert_eq!(r.remaining(), 0);
        let page = crate::page_header::PageStatistics::from_statistics(s);
        assert_eq!((page.is_max_value_exact, page.is_min_value_exact), flags);
        flags
    }

    #[test]
    fn exactness_flags_keep_their_raw_state() {
        let v = || Some(StatValue::from(7i32));
        let s = Statistics::new(v(), None);
        assert_eq!((s.min_is_exact(), s.raw_min_is_exact()), (true, Some(true)));
        assert_eq!(
            (s.max_is_exact(), s.raw_max_is_exact()),
            (false, Some(false))
        );
        assert_eq!(written_flags(&s), (Some(false), Some(true)));
        assert_eq!(Statistics::default(), Statistics::new(None, None));
        assert_eq!(
            written_flags(&Statistics::default()),
            (Some(false), Some(false))
        );

        // Explicit flags.
        for exact in [false, true] {
            let s = Statistics::new(v(), v())
                .with_min_is_exact(exact)
                .with_max_is_exact(!exact);
            assert_eq!((s.min_is_exact(), s.max_is_exact()), (exact, !exact));
            assert_eq!(
                (s.raw_min_is_exact(), s.raw_max_is_exact()),
                (Some(exact), Some(!exact))
            );
            assert_eq!(written_flags(&s), (Some(!exact), Some(exact)));
            let raw = Statistics::new(v(), v())
                .with_raw_min_is_exact(Some(exact))
                .with_raw_max_is_exact(Some(!exact));
            assert_eq!(raw, s);
        }

        // Absent flags keep the assumed exactness and are not written.
        for assumed in [false, true] {
            let s = Statistics::new(v(), v())
                .with_min_is_exact(assumed)
                .with_raw_min_is_exact(None)
                .with_max_is_exact(assumed)
                .with_raw_max_is_exact(None);
            assert_eq!((s.min_is_exact(), s.max_is_exact()), (assumed, assumed));
            assert_eq!((s.raw_min_is_exact(), s.raw_max_is_exact()), (None, None));
            assert_eq!(written_flags(&s), (None, None));
            // Not equal to the same statistics with explicit flags.
            let explicit = s.clone().with_min_is_exact(assumed);
            assert_ne!(s, explicit);
            assert_eq!(explicit.min_is_exact(), s.min_is_exact());
            // Absent stays absent when min and max change.
            let s = s.with_min_max(None, v());
            assert_eq!((s.raw_min_is_exact(), s.min_is_exact()), (None, false));
        }

        // A flag without a value: kept raw, written as false.
        let s = Statistics::new(None, None).with_min_is_exact(true);
        assert_eq!(
            (s.min_is_exact(), s.raw_min_is_exact()),
            (false, Some(true))
        );
        assert_eq!(written_flags(&s).1, Some(false));

        // Equal statistics hash the same.
        let state = std::collections::hash_map::RandomState::new();
        let a = Statistics::new(v(), v()).with_raw_min_is_exact(None);
        let b = Statistics::new(v(), v()).with_raw_min_is_exact(None);
        assert_eq!(a, b);
        assert_eq!(state.hash_one(&a), state.hash_one(&b));
    }
}
