//! Bidirectional Arrow ↔ Parquet schema conversion: [`mod@write`] (Arrow → Parquet)
//! and [`read`] (Parquet → Arrow).

pub(crate) mod arrow_to_ir;
pub(crate) mod depth;
pub(crate) mod ir_to_arrow;
pub mod read;
pub mod write;

pub use ir_to_arrow::{schema_to_arrow, type_to_arrow};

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
pub(crate) mod test_gen;
