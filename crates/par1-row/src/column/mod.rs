//! Built-in field builders and per-batch readers behind
//! [`ParquetWrite`](trait@crate::ParquetWrite) and
//! [`ParquetRead`](trait@crate::ParquetRead).
//!
//! Exposed for derived code and custom field implementations that want to reuse
//! the built-in [`par1_ir::IrColumn`] buffer logic.

mod builders;
pub(crate) mod readers;
#[cfg(any(feature = "jiff", feature = "chrono"))]
mod temporal;
#[cfg(feature = "uuid")]
mod uuid;

pub use builders::{
    BoolBuilder, BytesBuilder, FixedBytesBuilder, ListBuilder, MapBuilder, OffsetBytesBuilder,
    OptionBuilder, PrimitiveBuilder, StrBuilder,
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
