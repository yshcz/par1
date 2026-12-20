//! Shared temporal column builders, readers, and unit markers backing the
//! optional `jiff` and `chrono` features.
//!
//! Writes default to `Time64(Nanosecond)` for wall-clock times and
//! `Timestamp(Microsecond, ...)` for civil datetimes (`None`) and UTC instants
//! (`Some("UTC")`). Sub-unit fractional nanoseconds are floored using Euclidean
//! division (`div_euclid`) so pre-1970 values stay monotonic; values outside
//! the target `i64` range (and leap seconds) return [`ParquetError::invalid_input`].
//!
//! Reads dispatch once on the column's [`TimeUnit`] in [`ParquetValueRead::bind`]
//! and widen losslessly across units while strictly checking the UTC-adjustment
//! flag and target calendar bounds.

use std::marker::PhantomData;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrColumn;
use par1_ir::schema::{IrField, IrType, TimeUnit, time_adjusted_to_utc};

use super::readers::type_mismatch;
use super::{PrimitiveBuilder, PrimitiveReader};
use crate::cols::leaf_col;
use crate::pred::ScalarValue;
use crate::{
    Col, ColumnBuilder, ColumnReader, DateTarget, IntoColScalar, ParquetFieldCol,
    ParquetListElement, ParquetType, ParquetValueRead, ParquetValueWrite, Time32Target,
    Time64Target, TimestampTarget, ZonedTimestampTarget,
};

const NANOS_PER_SEC: i64 = 1_000_000_000;
const NANOS_PER_MILLI: i64 = 1_000_000;
const NANOS_PER_MICRO: i64 = 1_000;
const NANOS_PER_DAY: i64 = 86_400 * NANOS_PER_SEC;

mod sealed {
    use par1_format::errors::Result;

    use crate::pred::ScalarValue;

    pub trait SubSecUnit {
        const SCALE: i128;
        const UNIT: par1_ir::schema::TimeUnit;
        const NAME: &'static str;
    }

    pub trait DateRepr: Sized {
        const LABEL: &'static str;

        fn to_epoch_days(&self) -> i32;
        fn from_epoch_days(days: i32) -> Option<Self>;
    }

    pub trait TimeRepr: Sized {
        const LABEL: &'static str;

        fn to_nanos_since_midnight(&self) -> Result<i64>;
        fn to_scalar(&self) -> ScalarValue;
        fn from_nanos_since_midnight(nanos: i64) -> Option<Self>;
    }

    pub trait TimestampRepr: Sized {
        const LABEL: &'static str;
        const UTC: bool;

        fn to_epoch_nanos(&self) -> Result<i128>;
        fn to_scalar(&self) -> ScalarValue;
        fn from_epoch_nanos(nanos: i128) -> Option<Self>;
    }
}

use sealed::{DateRepr, SubSecUnit, TimeRepr, TimestampRepr};

/// Compile-time unit marker for millisecond encoding (`10^-3 s`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Millis;

/// Compile-time unit marker for microsecond encoding (`10^-6 s`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Micros;

/// Compile-time unit marker for nanosecond encoding (`10^-9 s`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Nanos;

impl SubSecUnit for Millis {
    const SCALE: i128 = 1_000_000;
    const UNIT: TimeUnit = TimeUnit::Millisecond;
    const NAME: &'static str = "milliseconds";
}

impl SubSecUnit for Micros {
    const SCALE: i128 = 1_000;
    const UNIT: TimeUnit = TimeUnit::Microsecond;
    const NAME: &'static str = "microseconds";
}

impl SubSecUnit for Nanos {
    const SCALE: i128 = 1;
    const UNIT: TimeUnit = TimeUnit::Nanosecond;
    const NAME: &'static str = "nanoseconds";
}

fn unwrap_dict(mut ty: &IrType) -> &IrType {
    while let IrType::Dict { value, .. } = ty {
        ty = value;
    }
    ty
}

fn out_of_range(
    name: &str,
    index: usize,
    label: &str,
    value: impl std::fmt::Display,
) -> ParquetError {
    ParquetError::invalid_input(format!(
        "column {name:?}: value {value} at row {index} is out of range for {label}"
    ))
}

/// Column write accumulator encoding calendar dates (`jiff::civil::Date` or
/// `chrono::NaiveDate`) as signed `i32` days since the Unix epoch
/// (`1970-01-01`) in `IrType::Date32`.
#[derive(Debug)]
pub struct DateBuilder<T> {
    inner: PrimitiveBuilder<i32>,
    _ty: PhantomData<fn() -> T>,
}

impl<T> Default for DateBuilder<T> {
    fn default() -> Self {
        Self {
            inner: PrimitiveBuilder::default(),
            _ty: PhantomData,
        }
    }
}

impl<T: DateRepr> ColumnBuilder<T> for DateBuilder<T> {
    fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &T) -> Result<()> {
        self.inner.push(&value.to_epoch_days())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.inner.push_null_slot();
    }

    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.inner.truncate(len);
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.inner.finish()
    }
}

/// Per-batch bound reader decoding `IrType::Date32` (including
/// dictionary-encoded columns) into `T`.
///
/// Returns [`ParquetError::invalid_input`] per row if an epoch-day value falls
/// outside `T`'s representable calendar range.
#[derive(Debug)]
pub struct DateReader<'a, T> {
    name: &'a str,
    inner: PrimitiveReader<'a, i32>,
    _ty: PhantomData<fn() -> T>,
}

impl<'a, T: DateRepr> DateReader<'a, T> {
    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self> {
        let inner = PrimitiveReader::bind_with(field, column, T::LABEL, |ty, col| {
            if matches!(ty, IrType::Date32) {
                col.as_scalar_slice::<i32>()
            } else {
                None
            }
        })?;
        Ok(Self {
            name: field.name(),
            inner,
            _ty: PhantomData,
        })
    }
}

impl<'a, T: DateRepr> ColumnReader<'a, T> for DateReader<'a, T> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.inner.is_null(index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<T> {
        let days = self.inner.read(index)?;
        T::from_epoch_days(days).ok_or_else(|| out_of_range(self.name, index, T::LABEL, days))
    }
}

/// Column write accumulator encoding wall-clock times (`jiff::civil::Time` or
/// `chrono::NaiveTime`) as `IrType::Time32(Millisecond)` using Euclidean floor
/// rounding (`div_euclid`).
///
/// Rejects `chrono` leap seconds and out-of-range values with
/// [`ParquetError::invalid_input`].
#[derive(Debug)]
pub struct TimeMillisBuilder<T> {
    inner: PrimitiveBuilder<i32>,
    _ty: PhantomData<fn() -> T>,
}

impl<T> Default for TimeMillisBuilder<T> {
    fn default() -> Self {
        Self {
            inner: PrimitiveBuilder::default(),
            _ty: PhantomData,
        }
    }
}

impl<T: TimeRepr> ColumnBuilder<T> for TimeMillisBuilder<T> {
    fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &T) -> Result<()> {
        let nanos = value.to_nanos_since_midnight()?;
        let millis = i32::try_from(nanos.div_euclid(NANOS_PER_MILLI)).map_err(|_| {
            ParquetError::invalid_input(format!(
                "{} time {nanos} ns overflows Time32(ms)",
                T::LABEL
            ))
        })?;
        self.inner.push(&millis)
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.inner.push_null_slot();
    }

    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.inner.truncate(len);
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.inner.finish()
    }
}

/// Column write accumulator encoding wall-clock times (`jiff::civil::Time` or
/// `chrono::NaiveTime`) as `IrType::Time64` in unit `U` ([`Micros`] or
/// [`Nanos`]) using Euclidean floor rounding (`div_euclid`).
///
/// Rejects `chrono` leap seconds and `i64` overflow with
/// [`ParquetError::invalid_input`].
#[derive(Debug)]
pub struct Time64Builder<T, U> {
    inner: PrimitiveBuilder<i64>,
    _marker: PhantomData<fn() -> (T, U)>,
}

impl<T, U> Default for Time64Builder<T, U> {
    fn default() -> Self {
        Self {
            inner: PrimitiveBuilder::default(),
            _marker: PhantomData,
        }
    }
}

impl<T: TimeRepr, U: SubSecUnit> ColumnBuilder<T> for Time64Builder<T, U> {
    fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &T) -> Result<()> {
        let nanos = i128::from(value.to_nanos_since_midnight()?);
        let tick = i64::try_from(nanos.div_euclid(U::SCALE)).map_err(|_| {
            ParquetError::invalid_input(format!(
                "{} time {nanos} ns overflows i64 in {}",
                T::LABEL,
                U::NAME
            ))
        })?;
        self.inner.push(&tick)
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.inner.push_null_slot();
    }

    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.inner.truncate(len);
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.inner.finish()
    }
}

#[derive(Debug)]
enum TimeReaderKind<'a> {
    I32 {
        inner: PrimitiveReader<'a, i32>,
        scale: i64,
    },
    I64 {
        inner: PrimitiveReader<'a, i64>,
        scale: i64,
    },
}

/// Per-batch bound reader decoding timezone-naive `Time32` (`Second` or
/// `Millisecond`) and `Time64` (`Microsecond` or `Nanosecond`) columns
/// losslessly into `T`, including dictionary-encoded columns.
///
/// Rejects UTC-adjusted `TIME` columns (`adjusted_to_utc` truthy in field
/// metadata) during bind so UTC-adjusted values are never silently decoded as
/// local wall-clock times. Dispatches once on the column's [`TimeUnit`] during
/// bind and widens to nanoseconds since midnight, rejecting values outside
/// `0..86_400_000_000_000` ns (or `i64` scaling overflow) with
/// [`ParquetError::invalid_input`].
#[derive(Debug)]
pub struct TimeReader<'a, T> {
    name: &'a str,
    kind: TimeReaderKind<'a>,
    _ty: PhantomData<fn() -> T>,
}

impl<'a, T: TimeRepr> TimeReader<'a, T> {
    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self> {
        let ty = unwrap_dict(field.data_type());
        if !matches!(ty, IrType::Time32(_) | IrType::Time64(_)) {
            return Err(type_mismatch(field, T::LABEL));
        }
        if time_adjusted_to_utc(field.metadata()) {
            return Err(ParquetError::invalid_input(format!(
                "column {:?} is UTC-adjusted TIME ({:?}), which cannot be read as timezone-naive {}",
                field.name(),
                field.data_type(),
                T::LABEL
            )));
        }
        let bind_i32 = || {
            PrimitiveReader::bind_with(field, column, T::LABEL, |ty, col| {
                if matches!(ty, IrType::Time32(_)) {
                    col.as_scalar_slice::<i32>()
                } else {
                    None
                }
            })
        };
        let bind_i64 = || {
            PrimitiveReader::bind_with(field, column, T::LABEL, |ty, col| {
                if matches!(ty, IrType::Time64(_)) {
                    col.as_scalar_slice::<i64>()
                } else {
                    None
                }
            })
        };
        let kind = match ty {
            IrType::Time32(TimeUnit::Second) => TimeReaderKind::I32 {
                inner: bind_i32()?,
                scale: NANOS_PER_SEC,
            },
            IrType::Time32(TimeUnit::Millisecond) => TimeReaderKind::I32 {
                inner: bind_i32()?,
                scale: NANOS_PER_MILLI,
            },
            IrType::Time64(TimeUnit::Microsecond) => TimeReaderKind::I64 {
                inner: bind_i64()?,
                scale: NANOS_PER_MICRO,
            },
            IrType::Time64(TimeUnit::Nanosecond) => TimeReaderKind::I64 {
                inner: bind_i64()?,
                scale: 1,
            },
            _ => unreachable!("checked above"),
        };
        Ok(Self {
            name: field.name(),
            kind,
            _ty: PhantomData,
        })
    }
}

impl<'a, T: TimeRepr> ColumnReader<'a, T> for TimeReader<'a, T> {
    #[inline]
    fn len(&self) -> usize {
        match &self.kind {
            TimeReaderKind::I32 { inner, .. } => inner.len(),
            TimeReaderKind::I64 { inner, .. } => inner.len(),
        }
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        match &self.kind {
            TimeReaderKind::I32 { inner, .. } => inner.is_null(index),
            TimeReaderKind::I64 { inner, .. } => inner.is_null(index),
        }
    }

    #[inline]
    fn read(&self, index: usize) -> Result<T> {
        let nanos = match &self.kind {
            TimeReaderKind::I32 { inner, scale } => {
                let raw = i64::from(inner.read(index)?);
                raw.checked_mul(*scale)
                    .ok_or_else(|| out_of_range(self.name, index, T::LABEL, raw))?
            }
            TimeReaderKind::I64 { inner, scale } => {
                let raw = inner.read(index)?;
                raw.checked_mul(*scale)
                    .ok_or_else(|| out_of_range(self.name, index, T::LABEL, raw))?
            }
        };
        if !(0..NANOS_PER_DAY).contains(&nanos) {
            return Err(out_of_range(self.name, index, T::LABEL, nanos));
        }
        T::from_nanos_since_midnight(nanos)
            .ok_or_else(|| out_of_range(self.name, index, T::LABEL, nanos))
    }
}

/// Column write accumulator encoding civil datetimes (`jiff::civil::DateTime`,
/// `chrono::NaiveDateTime`) or UTC instants (`jiff::Timestamp`,
/// `chrono::DateTime<chrono::Utc>`) as `IrType::Timestamp` in unit `U`
/// ([`Millis`], [`Micros`], or [`Nanos`]) using Euclidean floor rounding
/// (`div_euclid`) so pre-1970 values stay monotonic.
///
/// Rejects `chrono` leap seconds and `i64` overflow with
/// [`ParquetError::invalid_input`].
#[derive(Debug)]
pub struct TimestampBuilder<T, U> {
    inner: PrimitiveBuilder<i64>,
    _marker: PhantomData<fn() -> (T, U)>,
}

impl<T, U> Default for TimestampBuilder<T, U> {
    fn default() -> Self {
        Self {
            inner: PrimitiveBuilder::default(),
            _marker: PhantomData,
        }
    }
}

impl<T: TimestampRepr, U: SubSecUnit> ColumnBuilder<T> for TimestampBuilder<T, U> {
    fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &T) -> Result<()> {
        let nanos = value.to_epoch_nanos()?;
        let tick = i64::try_from(nanos.div_euclid(U::SCALE)).map_err(|_| {
            ParquetError::invalid_input(format!(
                "{} value ({nanos} ns since epoch) overflows i64 in {}",
                T::LABEL,
                U::NAME
            ))
        })?;
        self.inner.push(&tick)
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.inner.push_null_slot();
    }

    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.inner.truncate(len);
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.inner.finish()
    }
}

/// Per-batch bound reader decoding `IrType::Timestamp` columns (including
/// dictionary-encoded columns) losslessly across `Second`, `Millisecond`,
/// `Microsecond`, and `Nanosecond` units into `T`.
///
/// Strictly enforces UTC-adjustment matching during bind: UTC instant types
/// require a non-empty timezone string, while civil and naive datetime types
/// require `None` or an empty timezone. Returns [`ParquetError::invalid_input`]
/// per row if a timestamp falls outside `T`'s calendar bounds.
#[derive(Debug)]
pub struct TimestampReader<'a, T> {
    name: &'a str,
    inner: PrimitiveReader<'a, i64>,
    scale: i128,
    _ty: PhantomData<fn() -> T>,
}

impl<'a, T: TimestampRepr> TimestampReader<'a, T> {
    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self> {
        let IrType::Timestamp(unit, tz) = unwrap_dict(field.data_type()) else {
            return Err(type_mismatch(field, T::LABEL));
        };
        let col_utc = tz.as_deref().is_some_and(|s| !s.is_empty());
        if col_utc != T::UTC {
            return Err(type_mismatch(field, T::LABEL));
        }
        let scale = match unit {
            TimeUnit::Second => i128::from(NANOS_PER_SEC),
            TimeUnit::Millisecond => i128::from(NANOS_PER_MILLI),
            TimeUnit::Microsecond => i128::from(NANOS_PER_MICRO),
            TimeUnit::Nanosecond => 1,
        };
        let inner = PrimitiveReader::bind_with(field, column, T::LABEL, |ty, col| {
            if matches!(ty, IrType::Timestamp(..)) {
                col.as_scalar_slice::<i64>()
            } else {
                None
            }
        })?;
        Ok(Self {
            name: field.name(),
            inner,
            scale,
            _ty: PhantomData,
        })
    }
}

impl<'a, T: TimestampRepr> ColumnReader<'a, T> for TimestampReader<'a, T> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.inner.is_null(index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<T> {
        let raw = self.inner.read(index)?;
        let nanos = i128::from(raw) * self.scale;
        T::from_epoch_nanos(nanos).ok_or_else(|| out_of_range(self.name, index, T::LABEL, raw))
    }
}

macro_rules! impl_date_type {
    ($ty:ty) => {
        impl ParquetType for $ty {
            fn data_type() -> IrType {
                IrType::Date32
            }
        }

        impl ParquetListElement for $ty {}

        impl ParquetValueWrite for $ty {
            type Builder = DateBuilder<Self>;
        }

        impl<'a> ParquetValueRead<'a> for $ty {
            type Reader = DateReader<'a, Self>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                DateReader::bind(field, column)
            }
        }

        impl DateTarget for $ty {}

        impl ParquetFieldCol for $ty {
            type Handle = Col<Self>;

            fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
                leaf_col(path, field_id)
            }
        }

        impl IntoColScalar<$ty> for $ty {
            fn into_scalar(self) -> ScalarValue {
                ScalarValue::Int32(self.to_epoch_days())
            }
        }

        impl IntoColScalar<$ty> for &$ty {
            fn into_scalar(self) -> ScalarValue {
                ScalarValue::Int32(self.to_epoch_days())
            }
        }
    };
}

macro_rules! impl_time_type {
    ($ty:ty) => {
        impl ParquetType for $ty {
            fn data_type() -> IrType {
                IrType::Time64(TimeUnit::Nanosecond)
            }
        }

        impl ParquetListElement for $ty {}

        impl ParquetValueWrite for $ty {
            type Builder = Time64Builder<Self, Nanos>;
        }

        impl<'a> ParquetValueRead<'a> for $ty {
            type Reader = TimeReader<'a, Self>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                TimeReader::bind(field, column)
            }
        }

        impl Time32Target for $ty {
            type MillisBuilder = TimeMillisBuilder<Self>;
        }

        impl Time64Target for $ty {
            type MicrosBuilder = Time64Builder<Self, Micros>;
            type NanosBuilder = Time64Builder<Self, Nanos>;
        }

        impl ParquetFieldCol for $ty {
            type Handle = Col<Self>;

            fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
                leaf_col(path, field_id)
            }
        }

        impl IntoColScalar<$ty> for $ty {
            fn into_scalar(self) -> ScalarValue {
                self.to_scalar()
            }
        }

        impl IntoColScalar<$ty> for &$ty {
            fn into_scalar(self) -> ScalarValue {
                (*self).into_scalar()
            }
        }
    };
}

macro_rules! impl_timestamp_type {
    ($ty:ty, utc: true) => {
        impl_timestamp_type!(@common $ty, Some("UTC"), true);
        impl ZonedTimestampTarget for $ty {}
    };
    ($ty:ty, utc: false) => {
        impl_timestamp_type!(@common $ty, Option::<&'static str>::None, false);
    };
    (@common $ty:ty, $default_tz:expr, $utc:expr) => {
        impl ParquetType for $ty {
            fn data_type() -> IrType {
                IrType::Timestamp(TimeUnit::Microsecond, $default_tz.map(Into::into))
            }
        }

        impl ParquetListElement for $ty {}

        impl ParquetValueWrite for $ty {
            type Builder = TimestampBuilder<Self, Micros>;
        }

        impl<'a> ParquetValueRead<'a> for $ty {
            type Reader = TimestampReader<'a, Self>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                TimestampReader::bind(field, column)
            }
        }

        impl TimestampTarget for $ty {
            const DEFAULT_TZ: Option<&'static str> = $default_tz;
            type MillisBuilder = TimestampBuilder<Self, Millis>;
            type MicrosBuilder = TimestampBuilder<Self, Micros>;
            type NanosBuilder = TimestampBuilder<Self, Nanos>;
        }

        impl ParquetFieldCol for $ty {
            type Handle = Col<Self>;

            fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
                leaf_col(path, field_id)
            }
        }

        impl IntoColScalar<$ty> for $ty {
            fn into_scalar(self) -> ScalarValue {
                self.to_scalar()
            }
        }

        impl IntoColScalar<$ty> for &$ty {
            fn into_scalar(self) -> ScalarValue {
                (*self).into_scalar()
            }
        }
    };
}

#[cfg(feature = "jiff")]
mod jiff_impl {
    use jiff::SignedDuration;
    use jiff::civil::{Date, DateTime, Time, date};
    use par1_format::errors::Result;

    use super::{DateRepr, NANOS_PER_DAY, NANOS_PER_SEC, TimeRepr, TimestampRepr};
    use crate::pred::ScalarValue;

    const UNIX_EPOCH_DATE: Date = date(1970, 1, 1);
    const SECS_PER_DAY: i64 = 86_400;

    fn jiff_time_nanos(t: Time) -> i64 {
        let secs = i64::from(t.hour()) * 3_600 + i64::from(t.minute()) * 60 + i64::from(t.second());
        secs * NANOS_PER_SEC + i64::from(t.subsec_nanosecond())
    }

    fn jiff_datetime_nanos(dt: DateTime) -> i128 {
        let days = i128::from(dt.date().to_epoch_days());
        let time_ns = i128::from(jiff_time_nanos(dt.time()));
        days * i128::from(NANOS_PER_DAY) + time_ns
    }

    impl DateRepr for Date {
        const LABEL: &'static str = "jiff::civil::Date";

        #[inline]
        fn to_epoch_days(&self) -> i32 {
            let days = self.duration_since(UNIX_EPOCH_DATE).as_secs() / SECS_PER_DAY;
            i32::try_from(days).expect("jiff::civil::Date range fits in i32 epoch days")
        }

        #[inline]
        fn from_epoch_days(days: i32) -> Option<Self> {
            UNIX_EPOCH_DATE
                .checked_add(SignedDuration::from_secs(i64::from(days) * SECS_PER_DAY))
                .ok()
        }
    }

    impl TimeRepr for Time {
        const LABEL: &'static str = "jiff::civil::Time";

        #[inline]
        fn to_nanos_since_midnight(&self) -> Result<i64> {
            Ok(jiff_time_nanos(*self))
        }

        #[inline]
        fn to_scalar(&self) -> ScalarValue {
            ScalarValue::TimeNanos(jiff_time_nanos(*self))
        }

        #[inline]
        fn from_nanos_since_midnight(nanos: i64) -> Option<Self> {
            let total_secs = nanos / NANOS_PER_SEC;
            let subsec = i32::try_from(nanos % NANOS_PER_SEC).ok()?;
            let hour = i8::try_from(total_secs / 3_600).ok()?;
            let minute = i8::try_from((total_secs % 3_600) / 60).ok()?;
            let second = i8::try_from(total_secs % 60).ok()?;
            Self::new(hour, minute, second, subsec).ok()
        }
    }

    impl TimestampRepr for DateTime {
        const LABEL: &'static str = "jiff::civil::DateTime";
        const UTC: bool = false;

        #[inline]
        fn to_epoch_nanos(&self) -> Result<i128> {
            Ok(jiff_datetime_nanos(*self))
        }

        #[inline]
        fn to_scalar(&self) -> ScalarValue {
            ScalarValue::TimestampNanos {
                nanos: jiff_datetime_nanos(*self),
                utc: false,
            }
        }

        #[inline]
        fn from_epoch_nanos(nanos: i128) -> Option<Self> {
            let day_ns = i128::from(NANOS_PER_DAY);
            let days = i32::try_from(nanos.div_euclid(day_ns)).ok()?;
            let time_ns = i64::try_from(nanos.rem_euclid(day_ns)).ok()?;
            Some(Self::from_parts(
                Date::from_epoch_days(days)?,
                Time::from_nanos_since_midnight(time_ns)?,
            ))
        }
    }

    impl TimestampRepr for jiff::Timestamp {
        const LABEL: &'static str = "jiff::Timestamp";
        const UTC: bool = true;

        #[inline]
        fn to_epoch_nanos(&self) -> Result<i128> {
            Ok(self.as_nanosecond())
        }

        #[inline]
        fn to_scalar(&self) -> ScalarValue {
            ScalarValue::TimestampNanos {
                nanos: self.as_nanosecond(),
                utc: true,
            }
        }

        #[inline]
        fn from_epoch_nanos(nanos: i128) -> Option<Self> {
            Self::from_nanosecond(nanos).ok()
        }
    }
}

#[cfg(feature = "jiff")]
impl_date_type!(jiff::civil::Date);
#[cfg(feature = "jiff")]
impl_time_type!(jiff::civil::Time);
#[cfg(feature = "jiff")]
impl_timestamp_type!(jiff::civil::DateTime, utc: false);
#[cfg(feature = "jiff")]
impl_timestamp_type!(jiff::Timestamp, utc: true);

#[cfg(feature = "chrono")]
mod chrono_impl {
    use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, NaiveTime, Timelike, Utc};
    use par1_format::errors::{ParquetError, Result};

    use super::{DateRepr, NANOS_PER_SEC, TimeRepr, TimestampRepr};
    use crate::pred::ScalarValue;

    /// `NaiveDate::from_ymd_opt(1970, 1, 1).unwrap().num_days_from_ce()`.
    const UNIX_EPOCH_CE_DAYS: i32 = 719_163;
    const SUBSEC_NANOS_LIMIT: u32 = 1_000_000_000;

    fn reject_leap_second(what: &str) -> ParquetError {
        ParquetError::invalid_input(format!("Parquet {what} does not support leap seconds"))
    }

    fn utc_to_epoch_nanos(dt: DateTime<Utc>, what: &str) -> Result<i128> {
        let subsec = dt.timestamp_subsec_nanos();
        if subsec >= SUBSEC_NANOS_LIMIT {
            return Err(reject_leap_second(what));
        }
        Ok(i128::from(dt.timestamp()) * i128::from(NANOS_PER_SEC) + i128::from(subsec))
    }

    fn utc_to_scalar(dt: DateTime<Utc>, utc: bool) -> ScalarValue {
        let secs = dt.timestamp();
        let subsec = dt.timestamp_subsec_nanos();
        if subsec >= SUBSEC_NANOS_LIMIT {
            ScalarValue::TimestampLeapSecond {
                after_sec: secs,
                utc,
            }
        } else {
            ScalarValue::TimestampNanos {
                nanos: i128::from(secs) * i128::from(NANOS_PER_SEC) + i128::from(subsec),
                utc,
            }
        }
    }

    fn utc_from_epoch_nanos(nanos: i128) -> Option<DateTime<Utc>> {
        let scale = i128::from(NANOS_PER_SEC);
        let secs = i64::try_from(nanos.div_euclid(scale)).ok()?;
        let subsec = u32::try_from(nanos.rem_euclid(scale)).ok()?;
        DateTime::from_timestamp(secs, subsec)
    }

    impl DateRepr for NaiveDate {
        const LABEL: &'static str = "chrono::NaiveDate";

        #[inline]
        fn to_epoch_days(&self) -> i32 {
            self.num_days_from_ce() - UNIX_EPOCH_CE_DAYS
        }

        #[inline]
        fn from_epoch_days(days: i32) -> Option<Self> {
            days.checked_add(UNIX_EPOCH_CE_DAYS)
                .and_then(Self::from_num_days_from_ce_opt)
        }
    }

    impl TimeRepr for NaiveTime {
        const LABEL: &'static str = "chrono::NaiveTime";

        #[inline]
        fn to_nanos_since_midnight(&self) -> Result<i64> {
            let subsec = self.nanosecond();
            if subsec >= SUBSEC_NANOS_LIMIT {
                return Err(reject_leap_second("TIME"));
            }
            Ok(i64::from(self.num_seconds_from_midnight()) * NANOS_PER_SEC + i64::from(subsec))
        }

        #[inline]
        fn to_scalar(&self) -> ScalarValue {
            let secs = i64::from(self.num_seconds_from_midnight());
            let subsec = self.nanosecond();
            if subsec >= SUBSEC_NANOS_LIMIT {
                ScalarValue::TimeLeapSecond { after_sec: secs }
            } else {
                ScalarValue::TimeNanos(secs * NANOS_PER_SEC + i64::from(subsec))
            }
        }

        #[inline]
        fn from_nanos_since_midnight(nanos: i64) -> Option<Self> {
            let secs = u32::try_from(nanos / NANOS_PER_SEC).ok()?;
            let subsec = u32::try_from(nanos % NANOS_PER_SEC).ok()?;
            Self::from_num_seconds_from_midnight_opt(secs, subsec)
        }
    }

    impl TimestampRepr for NaiveDateTime {
        const LABEL: &'static str = "chrono::NaiveDateTime";
        const UTC: bool = false;

        #[inline]
        fn to_epoch_nanos(&self) -> Result<i128> {
            utc_to_epoch_nanos(self.and_utc(), "TIMESTAMP")
        }

        #[inline]
        fn to_scalar(&self) -> ScalarValue {
            utc_to_scalar(self.and_utc(), false)
        }

        #[inline]
        fn from_epoch_nanos(nanos: i128) -> Option<Self> {
            utc_from_epoch_nanos(nanos).map(|dt| dt.naive_utc())
        }
    }

    impl TimestampRepr for DateTime<Utc> {
        const LABEL: &'static str = "chrono::DateTime<chrono::Utc>";
        const UTC: bool = true;

        #[inline]
        fn to_epoch_nanos(&self) -> Result<i128> {
            utc_to_epoch_nanos(*self, "TIMESTAMP")
        }

        #[inline]
        fn to_scalar(&self) -> ScalarValue {
            utc_to_scalar(*self, true)
        }

        #[inline]
        fn from_epoch_nanos(nanos: i128) -> Option<Self> {
            utc_from_epoch_nanos(nanos)
        }
    }
}

#[cfg(feature = "chrono")]
impl_date_type!(chrono::NaiveDate);
#[cfg(feature = "chrono")]
impl_time_type!(chrono::NaiveTime);
#[cfg(feature = "chrono")]
impl_timestamp_type!(chrono::NaiveDateTime, utc: false);
#[cfg(feature = "chrono")]
impl_timestamp_type!(chrono::DateTime<chrono::Utc>, utc: true);
