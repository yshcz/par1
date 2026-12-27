//! Built-in field builders and per-batch readers behind
//! [`ParquetWrite`](trait@crate::ParquetWrite) and
//! [`ParquetRead`](trait@crate::ParquetRead).
//!
//! Exposed for derived code and custom field implementations that want to reuse
//! the built-in [`par1_ir::IrColumn`] buffer logic.
//!
//! # Export groups
//!
//! - Core builders: [`PrimitiveBuilder`], [`DecimalBuilder`], [`BoolBuilder`],
//!   [`OffsetBytesBuilder`] ([`StrBuilder`], [`BytesBuilder`]),
//!   [`FixedBytesBuilder`], [`OptionBuilder`], [`ListBuilder`], and
//!   [`MapBuilder`].
//! - Core readers and helpers: [`PrimitiveReader`], [`DecimalReader`],
//!   [`BoolReader`], [`BytesReader`], [`StrReader`], [`FixedBytesReader`],
//!   [`OptionReader`], [`ListReader`], [`MapReader`], and
//!   [`find_child_field`].
//! - Geospatial codecs: [`WkbBuilder`], [`GeometryReader`], and
//!   [`GeographyReader`] for [`Geometry`] (`IrType::Geometry`) and
//!   [`Geography`] (`IrType::Geography`).
//! - UUID codecs (`uuid` feature): `UuidBuilder` and `UuidReader` for
//!   `uuid::Uuid` (`IrType::Uuid`).
//! - Temporal codecs (`jiff` or `chrono` feature): `DateBuilder`, `DateReader`,
//!   `TimeMillisBuilder`, `Time64Builder`, `TimeReader`, `TimestampBuilder`,
//!   `TimestampReader`, and unit markers `Millis`, `Micros`, and `Nanos`.
//!
//! # Builder and reader contracts
//!
//! - [`ColumnBuilder::push_null_slot`](crate::ColumnBuilder::push_null_slot)
//!   appends a placeholder entry so an enclosing [`OptionBuilder`] stays
//!   aligned with its validity bitmap.
//! - [`ColumnBuilder::truncate`](crate::ColumnBuilder::truncate) discards
//!   trailing buffered entries so composite builders can roll back partial
//!   writes on error without disturbing earlier rows.
//! - [`ColumnBuilder::finish`](crate::ColumnBuilder::finish) emits an
//!   [`par1_ir::IrColumn`] and resets the builder for reuse (including the
//!   leading `0` offset on variable-width, list, and map builders), returning
//!   [`ParquetError::invalid_input`](crate::ParquetError::invalid_input)
//!   if accumulated offsets exceed `i32::MAX`.
//! - [`ParquetValueRead::bind`](crate::ParquetValueRead::bind) resolves
//!   storage layout, type checks, and dictionary indirection once per batch so
//!   per-row reads index directly into validated buffers without re-checking
//!   offsets or re-validating UTF-8.
//!
//! # Temporal mapping (`jiff` and `chrono`)
//!
//! - Default write types: `Date32` for calendar dates, `Time64(Nanosecond)`
//!   for wall-clock times, `Timestamp(Microsecond, None)` for civil/naive
//!   datetimes, and `Timestamp(Microsecond, Some("UTC"))` for UTC instants
//!   (`jiff::Timestamp`, `chrono::DateTime<chrono::Utc>`). Field attributes
//!   (`time_ms`/`us`/`ns`, `timestamp_ms`/`us`/`ns`, `tz`) override these
//!   defaults.
//! - Sub-unit truncation on write uses Euclidean floor rounding (`div_euclid`)
//!   so pre-1970 values stay monotonic; values outside the target `i64` range
//!   and `chrono` leap seconds return
//!   [`ParquetError::invalid_input`](crate::ParquetError::invalid_input).
//! - Reads dispatch once on the column's [`par1_ir::schema::TimeUnit`] during
//!   bind and widen losslessly across units (`Second`, `Millisecond`,
//!   `Microsecond`, `Nanosecond`), while strictly checking the UTC-adjustment
//!   flag (both for `TIMESTAMP` timezone strings and for `TIME`
//!   `adjusted_to_utc` metadata) and target calendar bounds.
//! - [`IntoColScalar`](crate::IntoColScalar) for `chrono` time and datetime
//!   types converts leap-second inputs without panicking into
//!   [`ScalarValue::TimeLeapSecond`](crate::ScalarValue::TimeLeapSecond) and
//!   [`ScalarValue::TimestampLeapSecond`](crate::ScalarValue::TimestampLeapSecond),
//!   positioned strictly between the preceding and following whole seconds.

mod builders;
mod geospatial;
pub(crate) mod readers;
#[cfg(any(feature = "jiff", feature = "chrono"))]
mod temporal;
#[cfg(feature = "uuid")]
mod uuid;

pub use builders::{
    BoolBuilder, BytesBuilder, DecimalBuilder, FixedBytesBuilder, ListBuilder, MapBuilder,
    OffsetBytesBuilder, OptionBuilder, PrimitiveBuilder, StrBuilder,
};
pub use geospatial::{
    Geography, GeographyRead, GeographyReader, GeographyTarget, Geometry, GeometryRead,
    GeometryReader, GeometryTarget, WkbBuilder,
};
pub use readers::{
    BoolReader, BytesReader, DecimalReader, FixedBytesReader, ListReader, MapReader, OptionReader,
    PrimitiveReader, StrReader, find_child_field,
};
#[cfg(any(feature = "jiff", feature = "chrono"))]
pub use temporal::{
    DateBuilder, DateReader, Micros, Millis, Nanos, Time64Builder, TimeMillisBuilder, TimeReader,
    TimestampBuilder, TimestampReader,
};
#[cfg(feature = "uuid")]
pub use uuid::{UuidBuilder, UuidReader};
