//! Built-in field builders and per-batch readers behind
//! [`ParquetWrite`](trait@crate::ParquetWrite) and
//! [`ParquetRead`](trait@crate::ParquetRead).
//!
//! Exposed for derived code and custom field implementations that want to reuse
//! the built-in [`par1_ir::IrColumn`] buffer logic.

mod builders;
mod readers;

pub use builders::{
    BoolBuilder, BytesBuilder, FixedBytesBuilder, ListBuilder, MapBuilder, OptionBuilder,
    PrimitiveBuilder, StrBuilder,
};
pub use readers::{
    BoolReader, BytesReader, FixedBytesReader, ListReader, MapReader, OptionReader,
    PrimitiveReader, StrReader, find_child_field,
};
