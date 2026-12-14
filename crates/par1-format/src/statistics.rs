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

use crate::types::PhysicalType;

/// The longest value a [`StatValue`] stores without allocating.
pub const INLINE_LEN: usize = 16;

/// A PLAIN-encoded min or max value: little endian for numbers, one byte (0
/// or 1) for a `BOOLEAN`, 12 bytes for an `INT96`, the bytes themselves for
/// byte arrays.
///
/// Values of at most [`INLINE_LEN`] bytes are stored inline.
#[derive(Clone)]
pub struct StatValue(Repr);

#[derive(Clone, Copy)]
#[repr(align(8))]
struct InlineBytes([u8; INLINE_LEN]);

#[derive(Clone)]
enum Repr {
    Inline { len: u8, bytes: InlineBytes },
    Heap(Box<[u8]>),
}

impl StatValue {
    /// A value holding a copy of `bytes`.
    #[inline(always)]
    pub fn new(bytes: &[u8]) -> Self {
        let len = bytes.len();
        if len > INLINE_LEN {
            return Self::new_heap(bytes);
        }
        let mut inline = [0; INLINE_LEN];
        match len {
            0 => {}
            1 => inline[0] = bytes[0],
            4 => inline[..4].copy_from_slice(&bytes[..4]),
            8 => inline[..8].copy_from_slice(&bytes[..8]),
            _ => inline[..len].copy_from_slice(bytes),
        }
        Self(Repr::Inline {
            len: len as u8,
            bytes: InlineBytes(inline),
        })
    }

    #[cold]
    #[inline(never)]
    fn new_heap(bytes: &[u8]) -> Self {
        Self(Repr::Heap(bytes.into()))
    }

    /// Normalizes `v` for physical type `t` and stores it directly, returning
    /// `None` if shorter than a fixed-width type's width.
    ///
    /// Assembles fixed-width inline bytes through `u128` so LLVM emits a
    /// register load and a single 16-byte store rather than zeroing a stack
    /// buffer and partially overwriting it (which stalls store-to-load
    /// forwarding on x86_64).
    #[inline(always)]
    pub(crate) fn from_typed(v: &[u8], t: PhysicalType) -> Option<Self> {
        let (len, word) = match t {
            PhysicalType::BOOLEAN => (1u8, u128::from(u8::from(*v.first()? != 0))),
            PhysicalType::INT32 | PhysicalType::FLOAT => {
                let head: &[u8; 4] = v.first_chunk()?;
                (4u8, u128::from(u32::from_le_bytes(*head)))
            }
            PhysicalType::INT64 | PhysicalType::DOUBLE => {
                let head: &[u8; 8] = v.first_chunk()?;
                (8u8, u128::from(u64::from_le_bytes(*head)))
            }
            PhysicalType::INT96 => {
                let head: &[u8; 12] = v.first_chunk()?;
                let lo = u64::from_le_bytes([
                    head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
                ]);
                let hi = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
                (12u8, u128::from(lo) | (u128::from(hi) << 64))
            }
            PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY => {
                return Some(Self::new(v));
            }
        };
        Some(Self(Repr::Inline {
            len,
            bytes: InlineBytes(word.to_le_bytes()),
        }))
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
            Repr::Inline { len, bytes } => &bytes.0[..usize::from(*len)],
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
#[inline(always)]
pub(crate) const fn fixed_width(t: PhysicalType) -> Option<usize> {
    match t {
        PhysicalType::BOOLEAN => Some(1),
        PhysicalType::INT32 | PhysicalType::FLOAT => Some(4),
        PhysicalType::INT64 | PhysicalType::DOUBLE => Some(8),
        PhysicalType::INT96 => Some(12),
        PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY => None,
    }
}

/// Normalizes a min or max value `v` of type `t`: cuts it to the width of a
/// fixed-width type (0 or 1 for `BOOLEAN`), returning `None` if shorter than
/// the width.
#[inline(always)]
pub(crate) fn cut_to_width(v: &[u8], t: PhysicalType) -> Option<&[u8]> {
    let Some(width) = fixed_width(t) else {
        return Some(v);
    };
    let v = v.get(..width)?;
    Some(match t {
        PhysicalType::BOOLEAN if v[0] != 0 => &[1],
        PhysicalType::BOOLEAN => &[0],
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

const FLAG_HAS_DISTINCT: u8 = 1 << 0;
const FLAG_HAS_NULL: u8 = 1 << 1;
const FLAG_HAS_NAN: u8 = 1 << 2;
const FLAG_MIN_RAW: u8 = 1 << 3;
const FLAG_MIN_EXACT: u8 = 1 << 4;
const FLAG_MAX_RAW: u8 = 1 << 5;
const FLAG_MAX_EXACT: u8 = 1 << 6;

#[inline(always)]
const fn set_flag(flags: u8, mask: u8, on: bool) -> u8 {
    if on { flags | mask } else { flags & !mask }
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
///
/// Unset counts are always kept at `0` so derived `PartialEq`/`Hash` reflect
/// the logical `Option<u64>` values.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Statistics {
    min: Option<StatValue>,
    max: Option<StatValue>,
    distinct_count: u64,
    null_count: u64,
    nan_count: u64,
    flags: u8,
    min_max_encoding: MinMaxEncoding,
}

impl fmt::Debug for Statistics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Statistics")
            .field("min", &self.min)
            .field("max", &self.max)
            .field("distinct_count", &self.distinct_count())
            .field("null_count", &self.null_count())
            .field("nan_count", &self.nan_count())
            .field("min_is_exact", &self.min_is_exact())
            .field("raw_min_is_exact", &self.raw_min_is_exact())
            .field("max_is_exact", &self.max_is_exact())
            .field("raw_max_is_exact", &self.raw_max_is_exact())
            .field("min_max_encoding", &self.min_max_encoding)
            .finish()
    }
}

impl Default for Statistics {
    /// The same as `Statistics::new(None, None)`.
    #[inline]
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl Statistics {
    /// Creates statistics with exact `min` and `max` where set, using
    /// [`MinMaxEncoding::Current`] and no counts.
    #[inline]
    pub fn new(min: Option<StatValue>, max: Option<StatValue>) -> Self {
        let mut flags = FLAG_MIN_RAW | FLAG_MAX_RAW;
        if min.is_some() {
            flags |= FLAG_MIN_EXACT;
        }
        if max.is_some() {
            flags |= FLAG_MAX_EXACT;
        }
        Self {
            min,
            max,
            distinct_count: 0,
            null_count: 0,
            nan_count: 0,
            flags,
            min_max_encoding: MinMaxEncoding::Current,
        }
    }

    /// Direct constructor for Thrift decoding without chained struct updates.
    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn from_decoded(
        min: Option<StatValue>,
        max: Option<StatValue>,
        distinct_count: Option<u64>,
        null_count: Option<u64>,
        nan_count: Option<u64>,
        min_exact: Option<bool>,
        max_exact: Option<bool>,
        assumed_exact: bool,
        min_max_encoding: MinMaxEncoding,
    ) -> Self {
        let mut flags = 0u8;
        let distinct = match distinct_count {
            Some(v) => {
                flags |= FLAG_HAS_DISTINCT;
                v
            }
            None => 0,
        };
        let null = match null_count {
            Some(v) => {
                flags |= FLAG_HAS_NULL;
                v
            }
            None => 0,
        };
        let nan = match nan_count {
            Some(v) => {
                flags |= FLAG_HAS_NAN;
                v
            }
            None => 0,
        };
        if let Some(exact) = min_exact {
            flags |= FLAG_MIN_RAW;
            if exact {
                flags |= FLAG_MIN_EXACT;
            }
        } else if assumed_exact {
            flags |= FLAG_MIN_EXACT;
        }
        if let Some(exact) = max_exact {
            flags |= FLAG_MAX_RAW;
            if exact {
                flags |= FLAG_MAX_EXACT;
            }
        } else if assumed_exact {
            flags |= FLAG_MAX_EXACT;
        }
        Self {
            min,
            max,
            distinct_count: distinct,
            null_count: null,
            nan_count: nan,
            flags,
            min_max_encoding,
        }
    }

    /// Sets the number of null values.
    #[inline]
    pub fn with_null_count(mut self, null_count: Option<u64>) -> Self {
        self.flags = set_flag(self.flags, FLAG_HAS_NULL, null_count.is_some());
        self.null_count = null_count.unwrap_or(0);
        self
    }

    /// Sets the number of distinct values.
    #[inline]
    pub fn with_distinct_count(mut self, distinct_count: Option<u64>) -> Self {
        self.flags = set_flag(self.flags, FLAG_HAS_DISTINCT, distinct_count.is_some());
        self.distinct_count = distinct_count.unwrap_or(0);
        self
    }

    /// Sets whether the min is the exact minimum rather than a lower bound,
    /// as an explicit `is_min_value_exact` flag.
    #[inline]
    pub fn with_min_is_exact(mut self, is_min_value_exact: bool) -> Self {
        self.flags = set_flag(
            self.flags | FLAG_MIN_RAW,
            FLAG_MIN_EXACT,
            is_min_value_exact,
        );
        self
    }

    /// Sets whether the max is the exact maximum rather than an upper bound,
    /// as an explicit `is_max_value_exact` flag.
    #[inline]
    pub fn with_max_is_exact(mut self, is_max_value_exact: bool) -> Self {
        self.flags = set_flag(
            self.flags | FLAG_MAX_RAW,
            FLAG_MAX_EXACT,
            is_max_value_exact,
        );
        self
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
    #[inline]
    pub fn with_raw_min_is_exact(mut self, raw: Option<bool>) -> Self {
        match raw {
            Some(exact) => {
                self.flags = set_flag(self.flags | FLAG_MIN_RAW, FLAG_MIN_EXACT, exact);
            }
            None => self.flags &= !FLAG_MIN_RAW,
        }
        self
    }

    /// Sets the `is_max_value_exact` Thrift field itself, as
    /// [`Self::with_raw_min_is_exact`] does for the min.
    #[inline]
    pub fn with_raw_max_is_exact(mut self, raw: Option<bool>) -> Self {
        match raw {
            Some(exact) => {
                self.flags = set_flag(self.flags | FLAG_MAX_RAW, FLAG_MAX_EXACT, exact);
            }
            None => self.flags &= !FLAG_MAX_RAW,
        }
        self
    }

    /// Sets which Thrift fields carry min and max.
    #[inline]
    pub fn with_min_max_encoding(mut self, min_max_encoding: MinMaxEncoding) -> Self {
        self.min_max_encoding = min_max_encoding;
        self
    }

    /// Sets the NaN count of a floating point column.
    #[inline]
    pub fn with_nan_count(mut self, nan_count: Option<u64>) -> Self {
        self.flags = set_flag(self.flags, FLAG_HAS_NAN, nan_count.is_some());
        self.nan_count = nan_count.unwrap_or(0);
        self
    }

    /// Replaces min and max, keeping every other field.
    #[inline]
    pub fn with_min_max(mut self, min: Option<StatValue>, max: Option<StatValue>) -> Self {
        self.min = min;
        self.max = max;
        self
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
        (self.flags & FLAG_HAS_DISTINCT != 0).then_some(self.distinct_count)
    }

    /// The number of nulls, if known.
    #[inline]
    pub fn null_count(&self) -> Option<u64> {
        (self.flags & FLAG_HAS_NULL != 0).then_some(self.null_count)
    }

    /// The number of NaNs of a floating point column, if known.
    #[inline]
    pub fn nan_count(&self) -> Option<u64> {
        (self.flags & FLAG_HAS_NAN != 0).then_some(self.nan_count)
    }

    /// Whether the min is set and exact. Without an `is_min_value_exact`
    /// flag, a footer's min counts as exact for fixed-width types and as a
    /// (possibly truncated) lower bound for byte arrays.
    #[inline]
    pub fn min_is_exact(&self) -> bool {
        self.min.is_some() && (self.flags & FLAG_MIN_EXACT != 0)
    }

    /// Whether the max is set and exact. Without an `is_max_value_exact`
    /// flag, a footer's max counts as exact for fixed-width types and as a
    /// (possibly truncated) upper bound for byte arrays.
    #[inline]
    pub fn max_is_exact(&self) -> bool {
        self.max.is_some() && (self.flags & FLAG_MAX_EXACT != 0)
    }

    /// The `is_min_value_exact` Thrift field (8) as read or set, `None` when
    /// absent: whether the min is exact is then unknown (an assumption
    /// [`Self::min_is_exact`] makes). Independent of whether a min is set.
    #[inline]
    pub fn raw_min_is_exact(&self) -> Option<bool> {
        (self.flags & FLAG_MIN_RAW != 0).then_some(self.flags & FLAG_MIN_EXACT != 0)
    }

    /// The `is_max_value_exact` Thrift field (7) as read or set, `None` when
    /// absent: whether the max is exact is then unknown (an assumption
    /// [`Self::max_is_exact`] makes). Independent of whether a max is set.
    #[inline]
    pub fn raw_max_is_exact(&self) -> Option<bool> {
        (self.flags & FLAG_MAX_RAW != 0).then_some(self.flags & FLAG_MAX_EXACT != 0)
    }

    /// The `is_min_value_exact` flag to write: absent if absent, else
    /// [`Self::min_is_exact`] (false without a min).
    #[inline]
    pub(crate) fn min_is_exact_field(&self) -> Option<bool> {
        (self.flags & FLAG_MIN_RAW != 0).then_some(self.min_is_exact())
    }

    /// The `is_max_value_exact` flag to write: absent if absent, else
    /// [`Self::max_is_exact`] (false without a max).
    #[inline]
    pub(crate) fn max_is_exact_field(&self) -> Option<bool> {
        (self.flags & FLAG_MAX_RAW != 0).then_some(self.max_is_exact())
    }

    /// Which Thrift fields carry min and max.
    #[inline]
    pub fn min_max_encoding(&self) -> MinMaxEncoding {
        self.min_max_encoding
    }

    /// Whether `min` or `max` owns a heap allocation. Exhaustively names every
    /// field so adding a non-`Copy` field updates this check at compile time.
    #[inline(always)]
    pub(crate) fn has_heap_values(&self) -> bool {
        let Self {
            min,
            max,
            distinct_count: _,
            null_count: _,
            nan_count: _,
            flags: _,
            min_max_encoding: _,
        } = self;
        min.as_ref().is_some_and(|v| !v.is_inline()) || max.as_ref().is_some_and(|v| !v.is_inline())
    }
}

const _: () = {
    assert!(std::mem::size_of::<StatValue>() == 24);
    assert!(std::mem::size_of::<Option<StatValue>>() == 24);
    assert!(std::mem::size_of::<Statistics>() == 80);
    assert!(std::mem::size_of::<Option<Statistics>>() == 80);
};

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
    /// [`crate::metadata::encode_statistics`] and `PageStatistics` write them.
    fn written_flags(s: &Statistics) -> (Option<bool>, Option<bool>) {
        let mut out = Vec::new();
        crate::metadata::encode_statistics(&mut crate::thrift::StructEncoder::new(&mut out), s);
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
        assert_eq!(
            (page.is_max_value_exact(), page.is_min_value_exact()),
            flags
        );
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
