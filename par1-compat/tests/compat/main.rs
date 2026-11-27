//! The conversions against `parquet` 60.2.0: native metadata converted to
//! `parquet`'s must equal what `parquet`'s reader decodes from the bytes the
//! native serializers write, and `parquet`'s values must survive a round
//! trip through the native types. Writer properties convert both ways, and
//! the writers with `parquet`'s types write what `parquet` reads.

mod arrow_writer;
mod basic;
mod chunks;
mod data;
mod generate;
mod metadata;
mod properties;
mod schema;
mod writer;
