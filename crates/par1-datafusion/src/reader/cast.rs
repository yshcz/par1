//! Order-preservation and injectivity classification for Arrow type casts.
//!
//! Pruning, file sort-ordering inference, and predicate literal inversion all
//! reason about how casting a physical Parquet column to a logical table type
//! affects value ordering:
//!
//! - [`CastProperties::Identity`] and [`CastProperties::StrictlyMonotonic`]
//!   preserve ordering without overflow and never collapse distinct values to
//!   equal values, so composite sort keys after the cast remain ordered.
//! - [`CastProperties::StrictlyMonotonicWhenNanFree`] behaves like
//!   [`CastProperties::StrictlyMonotonic`] when the source column is proven
//!   NaN-free, as in floating-point widening casts where quietizing signaling
//!   NaNs can collapse distinct NaNs or invert their IEEE 754 `total_cmp`
//!   order.
//! - [`CastProperties::Monotonic`] preserves ordering without overflow, so
//!   min/max pruning and the leading sort key remain valid, but distinct
//!   values can map to the same target value and break secondary sort keys.
//! - [`CastProperties::Unknown`] makes no order-preservation guarantee.

use std::cmp::Ordering;

use arrow_schema::{DataType, TimeUnit};

use crate::reader::schema::unwrap_dictionary_type;

/// Ordering and injectivity properties of casting one Arrow [`DataType`] to
/// another across the entire domain of the source type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CastProperties {
    /// Same underlying value type (after unwrapping dictionaries).
    Identity,
    /// Order-preserving, overflow-free, and injective across the full domain:
    /// `a < b` always implies `cast(a) < cast(b)`.
    StrictlyMonotonic,
    /// Order-preserving, overflow-free, and injective when the source column
    /// is proven NaN-free (floating-point widening, where signaling NaNs can
    /// quietize, collapse distinct NaNs, or invert `total_cmp` order).
    StrictlyMonotonicWhenNanFree,
    /// Weakly monotonic and overflow-free: `a <= b` always implies
    /// `cast(a) <= cast(b)`, but distinct values may collapse to equal values.
    Monotonic,
    /// Not proven to preserve order without overflow across the full domain.
    Unknown,
}

impl CastProperties {
    /// Returns whether the cast is provably order-preserving and overflow-free
    /// across the full domain of the source type.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "unconditional full-domain counterpart to preserves_order_with_nan_free"
        )
    )]
    pub(crate) const fn preserves_order(self) -> bool {
        self.preserves_order_with_nan_free(false)
    }

    /// Returns whether the cast is provably order-preserving and overflow-free
    /// given whether the source column is proven `nan_free`.
    #[must_use]
    pub(crate) const fn preserves_order_with_nan_free(self, nan_free: bool) -> bool {
        match self {
            Self::Identity | Self::StrictlyMonotonic | Self::Monotonic => true,
            Self::StrictlyMonotonicWhenNanFree => nan_free,
            Self::Unknown => false,
        }
    }

    /// Returns whether the cast is both order-preserving and injective (never
    /// maps distinct source values to equal target values) across the full
    /// domain of the source type.
    #[must_use]
    pub(crate) const fn is_strictly_monotonic(self) -> bool {
        self.is_strictly_monotonic_with_nan_free(false)
    }

    /// Returns whether the cast is both order-preserving and injective given
    /// whether the source column is proven `nan_free`.
    #[must_use]
    pub(crate) const fn is_strictly_monotonic_with_nan_free(self, nan_free: bool) -> bool {
        match self {
            Self::Identity | Self::StrictlyMonotonic => true,
            Self::StrictlyMonotonicWhenNanFree => nan_free,
            Self::Monotonic | Self::Unknown => false,
        }
    }
}

/// Classifies the ordering and injectivity properties of casting `from_type`
/// to `to_type` across the entire domain of `from_type`.
#[must_use]
pub(crate) fn classify_cast(from_type: &DataType, to_type: &DataType) -> CastProperties {
    let from = unwrap_dictionary_type(from_type);
    let to = unwrap_dictionary_type(to_type);
    if from == to {
        return CastProperties::Identity;
    }

    use DataType::{
        Binary, BinaryView, Date32, Date64, Decimal32, Decimal64, Decimal128, Decimal256, Duration,
        Float16, Float32, Float64, Int8, Int16, Int32, Int64, LargeBinary, LargeUtf8, Time32,
        Time64, Timestamp, UInt8, UInt16, UInt32, UInt64, Utf8, Utf8View,
    };

    match (from, to) {
        // String family <-> string family and string -> binary preserve UTF-8 byte order.
        (
            Utf8 | LargeUtf8 | Utf8View,
            Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView,
        ) => CastProperties::StrictlyMonotonic,

        // Binary family <-> binary family preserves unsigned byte order.
        (Binary | LargeBinary | BinaryView, Binary | LargeBinary | BinaryView) => {
            CastProperties::StrictlyMonotonic
        }

        // Widening signed integers.
        (Int8, Int16 | Int32 | Int64) | (Int16, Int32 | Int64) | (Int32, Int64) => {
            CastProperties::StrictlyMonotonic
        }

        // Widening unsigned integers.
        (UInt8, UInt16 | UInt32 | UInt64) | (UInt16, UInt32 | UInt64) | (UInt32, UInt64) => {
            CastProperties::StrictlyMonotonic
        }

        // Unsigned to strictly wider signed integer.
        (UInt8, Int16 | Int32 | Int64) | (UInt16, Int32 | Int64) | (UInt32, Int64) => {
            CastProperties::StrictlyMonotonic
        }

        // Widening floats: lossless and strictly monotonic when NaN-free, but
        // quietizing signaling NaNs can collapse distinct NaNs or invert
        // IEEE 754 `total_cmp` order.
        (Float16, Float32 | Float64) | (Float32, Float64) => {
            CastProperties::StrictlyMonotonicWhenNanFree
        }

        // Lossless integer -> float widening (no NaN, exact representation).
        (Int8 | Int16 | UInt8 | UInt16, Float32 | Float64) | (Int32 | UInt32, Float64) => {
            CastProperties::StrictlyMonotonic
        }

        // Lossless, overflow-free decimal widening.
        (
            Decimal32(p1, s1) | Decimal64(p1, s1) | Decimal128(p1, s1) | Decimal256(p1, s1),
            Decimal32(p2, s2) | Decimal64(p2, s2) | Decimal128(p2, s2) | Decimal256(p2, s2),
        ) => {
            let int_digits1 = i16::from(*p1) - i16::from(*s1);
            let int_digits2 = i16::from(*p2) - i16::from(*s2);
            if *s2 >= *s1 && int_digits2 >= int_digits1 {
                CastProperties::StrictlyMonotonic
            } else {
                CastProperties::Unknown
            }
        }

        // Date widening that cannot overflow i64.
        (Date32, Date64 | Timestamp(TimeUnit::Second | TimeUnit::Millisecond, None)) => {
            CastProperties::StrictlyMonotonic
        }

        // Naive timestamps to dates preserve order but collapse sub-day values;
        // timezone-aware timestamps are rejected because DST transitions can
        // move local dates backwards.
        (Timestamp(_, None), Date32 | Date64) => CastProperties::Monotonic,

        // Same UTC-ness timestamps: same unit preserves underlying ticks
        // injectively; coarser unit preserves order without overflowing i64
        // while collapsing sub-unit ticks.
        (Timestamp(u1, tz1), Timestamp(u2, tz2)) => {
            let utc1 = tz1.as_deref().is_some_and(|s| !s.is_empty());
            let utc2 = tz2.as_deref().is_some_and(|s| !s.is_empty());
            if utc1 != utc2 {
                CastProperties::Unknown
            } else {
                match time_unit_rank(*u2).cmp(&time_unit_rank(*u1)) {
                    Ordering::Equal => CastProperties::StrictlyMonotonic,
                    Ordering::Greater => CastProperties::Monotonic,
                    Ordering::Less => CastProperties::Unknown,
                }
            }
        }

        // Time-of-day: same unit is injective; coarser unit is weakly monotonic.
        (Time32(u1) | Time64(u1), Time32(u2) | Time64(u2)) => {
            match time_unit_rank(*u2).cmp(&time_unit_rank(*u1)) {
                Ordering::Equal => CastProperties::StrictlyMonotonic,
                Ordering::Greater => CastProperties::Monotonic,
                Ordering::Less => CastProperties::Unknown,
            }
        }

        // Duration coarsening (same-unit Duration is already handled by Identity).
        (Duration(u1), Duration(u2)) => {
            if time_unit_rank(*u2) > time_unit_rank(*u1) {
                CastProperties::Monotonic
            } else {
                CastProperties::Unknown
            }
        }

        _ => CastProperties::Unknown,
    }
}

/// Higher rank means coarser unit (`Nanosecond < Microsecond < Millisecond < Second`).
const fn time_unit_rank(unit: TimeUnit) -> u8 {
    match unit {
        TimeUnit::Nanosecond => 0,
        TimeUnit::Microsecond => 1,
        TimeUnit::Millisecond => 2,
        TimeUnit::Second => 3,
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::{DataType, TimeUnit};

    use super::{CastProperties, classify_cast};

    #[test]
    fn cast_properties_predicates() {
        assert!(CastProperties::Identity.preserves_order());
        assert!(CastProperties::Identity.preserves_order_with_nan_free(false));
        assert!(CastProperties::Identity.preserves_order_with_nan_free(true));
        assert!(CastProperties::Identity.is_strictly_monotonic());
        assert!(CastProperties::Identity.is_strictly_monotonic_with_nan_free(false));
        assert!(CastProperties::Identity.is_strictly_monotonic_with_nan_free(true));

        assert!(CastProperties::StrictlyMonotonic.preserves_order());
        assert!(CastProperties::StrictlyMonotonic.preserves_order_with_nan_free(false));
        assert!(CastProperties::StrictlyMonotonic.preserves_order_with_nan_free(true));
        assert!(CastProperties::StrictlyMonotonic.is_strictly_monotonic());
        assert!(CastProperties::StrictlyMonotonic.is_strictly_monotonic_with_nan_free(false));
        assert!(CastProperties::StrictlyMonotonic.is_strictly_monotonic_with_nan_free(true));

        assert!(!CastProperties::StrictlyMonotonicWhenNanFree.preserves_order());
        assert!(!CastProperties::StrictlyMonotonicWhenNanFree.preserves_order_with_nan_free(false));
        assert!(CastProperties::StrictlyMonotonicWhenNanFree.preserves_order_with_nan_free(true));
        assert!(!CastProperties::StrictlyMonotonicWhenNanFree.is_strictly_monotonic());
        assert!(
            !CastProperties::StrictlyMonotonicWhenNanFree
                .is_strictly_monotonic_with_nan_free(false)
        );
        assert!(
            CastProperties::StrictlyMonotonicWhenNanFree.is_strictly_monotonic_with_nan_free(true)
        );

        assert!(CastProperties::Monotonic.preserves_order());
        assert!(CastProperties::Monotonic.preserves_order_with_nan_free(false));
        assert!(CastProperties::Monotonic.preserves_order_with_nan_free(true));
        assert!(!CastProperties::Monotonic.is_strictly_monotonic());
        assert!(!CastProperties::Monotonic.is_strictly_monotonic_with_nan_free(false));
        assert!(!CastProperties::Monotonic.is_strictly_monotonic_with_nan_free(true));

        assert!(!CastProperties::Unknown.preserves_order());
        assert!(!CastProperties::Unknown.preserves_order_with_nan_free(false));
        assert!(!CastProperties::Unknown.preserves_order_with_nan_free(true));
        assert!(!CastProperties::Unknown.is_strictly_monotonic());
        assert!(!CastProperties::Unknown.is_strictly_monotonic_with_nan_free(false));
        assert!(!CastProperties::Unknown.is_strictly_monotonic_with_nan_free(true));
    }

    #[test]
    fn classifies_identity_casts_including_dictionaries() {
        assert_eq!(
            classify_cast(&DataType::Int32, &DataType::Int32),
            CastProperties::Identity
        );
        assert_eq!(
            classify_cast(
                &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                &DataType::Utf8,
            ),
            CastProperties::Identity
        );
        assert_eq!(
            classify_cast(
                &DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32)),
                &DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Int32)),
            ),
            CastProperties::Identity
        );
        assert_eq!(
            classify_cast(
                &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            ),
            CastProperties::Identity
        );
        assert_eq!(
            classify_cast(
                &DataType::Duration(TimeUnit::Millisecond),
                &DataType::Duration(TimeUnit::Millisecond),
            ),
            CastProperties::Identity
        );
    }

    #[test]
    fn classifies_strictly_monotonic_casts() {
        let cases = [
            // String and binary families.
            (DataType::Utf8, DataType::Utf8View),
            (DataType::LargeUtf8, DataType::Binary),
            (DataType::Utf8View, DataType::BinaryView),
            (DataType::Binary, DataType::LargeBinary),
            (DataType::BinaryView, DataType::Binary),
            // Integer widening.
            (DataType::Int8, DataType::Int16),
            (DataType::Int16, DataType::Int64),
            (DataType::Int32, DataType::Int64),
            (DataType::UInt8, DataType::UInt32),
            (DataType::UInt16, DataType::UInt64),
            (DataType::UInt32, DataType::UInt64),
            (DataType::UInt8, DataType::Int16),
            (DataType::UInt16, DataType::Int32),
            (DataType::UInt32, DataType::Int64),
            // Lossless integer -> float (integer domain contains no NaNs).
            (DataType::Int8, DataType::Float32),
            (DataType::Int16, DataType::Float32),
            (DataType::UInt8, DataType::Float64),
            (DataType::UInt16, DataType::Float32),
            (DataType::Int32, DataType::Float64),
            (DataType::UInt32, DataType::Float64),
            // Lossless decimal widening.
            (DataType::Decimal32(5, 2), DataType::Decimal64(7, 4)),
            (DataType::Decimal128(10, 2), DataType::Decimal128(12, 3)),
            (DataType::Decimal128(10, 2), DataType::Decimal256(10, 2)),
            // Overflow-free date widening.
            (DataType::Date32, DataType::Date64),
            (
                DataType::Date32,
                DataType::Timestamp(TimeUnit::Second, None),
            ),
            (
                DataType::Date32,
                DataType::Timestamp(TimeUnit::Millisecond, None),
            ),
            // Same-unit timestamps with matching UTC-ness.
            (
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
            ),
            (
                DataType::Timestamp(TimeUnit::Millisecond, None),
                DataType::Timestamp(TimeUnit::Millisecond, Some("".into())),
            ),
            // Same-unit Time32 / Time64.
            (
                DataType::Time32(TimeUnit::Millisecond),
                DataType::Time64(TimeUnit::Millisecond),
            ),
            // Dictionary-unwrapped widening.
            (
                DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int32)),
                DataType::Int64,
            ),
        ];

        for (from, to) in cases {
            assert_eq!(
                classify_cast(&from, &to),
                CastProperties::StrictlyMonotonic,
                "expected StrictlyMonotonic for {from:?} -> {to:?}"
            );
        }
    }

    #[test]
    fn classifies_strictly_monotonic_when_nan_free_casts() {
        let cases = [
            (DataType::Float16, DataType::Float32),
            (DataType::Float16, DataType::Float64),
            (DataType::Float32, DataType::Float64),
            (
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float32)),
                DataType::Float64,
            ),
        ];

        for (from, to) in cases {
            assert_eq!(
                classify_cast(&from, &to),
                CastProperties::StrictlyMonotonicWhenNanFree,
                "expected StrictlyMonotonicWhenNanFree for {from:?} -> {to:?}"
            );
        }
    }

    #[test]
    fn classifies_weakly_monotonic_casts() {
        let cases = [
            // Naive timestamp to date.
            (
                DataType::Timestamp(TimeUnit::Microsecond, None),
                DataType::Date32,
            ),
            (
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                DataType::Date64,
            ),
            // Same UTC-ness timestamp coarsening.
            (
                DataType::Timestamp(TimeUnit::Microsecond, None),
                DataType::Timestamp(TimeUnit::Millisecond, None),
            ),
            (
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                DataType::Timestamp(TimeUnit::Second, Some("America/New_York".into())),
            ),
            // Time-of-day coarsening.
            (
                DataType::Time64(TimeUnit::Nanosecond),
                DataType::Time64(TimeUnit::Microsecond),
            ),
            (
                DataType::Time64(TimeUnit::Microsecond),
                DataType::Time32(TimeUnit::Millisecond),
            ),
            (
                DataType::Time32(TimeUnit::Millisecond),
                DataType::Time32(TimeUnit::Second),
            ),
            // Duration coarsening.
            (
                DataType::Duration(TimeUnit::Nanosecond),
                DataType::Duration(TimeUnit::Millisecond),
            ),
            (
                DataType::Duration(TimeUnit::Microsecond),
                DataType::Duration(TimeUnit::Second),
            ),
        ];

        for (from, to) in cases {
            assert_eq!(
                classify_cast(&from, &to),
                CastProperties::Monotonic,
                "expected Monotonic for {from:?} -> {to:?}"
            );
        }
    }

    #[test]
    fn classifies_unknown_casts() {
        let cases = [
            // Narrowing and signedness mismatches.
            (DataType::Int64, DataType::Int32),
            (DataType::UInt32, DataType::UInt16),
            (DataType::UInt32, DataType::Int32),
            (DataType::Int32, DataType::UInt64),
            // Non-order-preserving conversions.
            (DataType::Int32, DataType::Boolean),
            (DataType::Int32, DataType::Binary),
            (DataType::Int32, DataType::Utf8),
            (DataType::Binary, DataType::Utf8),
            // Lossy float conversions.
            (DataType::Float64, DataType::Float32),
            (DataType::Int32, DataType::Float32),
            (DataType::Int64, DataType::Float64),
            (DataType::UInt64, DataType::Float64),
            // Decimal scale decrease or integer-digit decrease.
            (DataType::Decimal128(10, 2), DataType::Decimal128(10, 1)),
            (DataType::Decimal128(10, 2), DataType::Decimal128(10, 3)),
            // Potentially overflowing date -> timestamp or timezone mismatch.
            (
                DataType::Date32,
                DataType::Timestamp(TimeUnit::Microsecond, None),
            ),
            (
                DataType::Date32,
                DataType::Timestamp(TimeUnit::Nanosecond, None),
            ),
            (
                DataType::Date32,
                DataType::Timestamp(TimeUnit::Second, Some("UTC".into())),
            ),
            // Timezone-aware timestamp to date (DST can reverse local dates).
            (
                DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
                DataType::Date32,
            ),
            // Timestamp UTC-ness mismatch or unit refinement.
            (
                DataType::Timestamp(TimeUnit::Microsecond, None),
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            ),
            (
                DataType::Timestamp(TimeUnit::Millisecond, None),
                DataType::Timestamp(TimeUnit::Microsecond, None),
            ),
            // Time-of-day and duration refinement.
            (
                DataType::Time32(TimeUnit::Second),
                DataType::Time32(TimeUnit::Millisecond),
            ),
            (
                DataType::Duration(TimeUnit::Second),
                DataType::Duration(TimeUnit::Millisecond),
            ),
        ];

        for (from, to) in cases {
            assert_eq!(
                classify_cast(&from, &to),
                CastProperties::Unknown,
                "expected Unknown for {from:?} -> {to:?}"
            );
        }
    }
}
