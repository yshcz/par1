//! Bidirectional Arrow ↔ Parquet schema conversion: [`mod@write`] (Arrow → Parquet)
//! and [`read`] (Parquet → Arrow).

pub(crate) mod depth;
pub mod read;
pub mod write;

#[cfg(test)]
#[path = "../reader/schema.rs"]
pub(crate) mod native_schema;

pub use read::{
    ArrowSchemaMapping, ArrowSchemaOptions, FieldMatching, Int96Timestamp, LossyTarget,
    MAX_NESTING_DEPTH, ParquetField, ParquetFieldKind, decode_arrow_schema, parquet_to_arrow,
    parquet_to_arrow_requested,
};
pub use write::{
    ARROW_SCHEMA_META_KEY, DEFAULT_SCHEMA_ROOT, PARQUET_FIELD_ID_META_KEY, arrow_to_parquet_schema,
    embed_arrow_schema,
};
#[cfg(test)]
pub(crate) use write::{base64_encode, tests};
