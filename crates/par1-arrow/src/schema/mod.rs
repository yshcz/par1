//! Bidirectional Arrow <-> Parquet schema conversion and IR schema helpers.
//!
//! - [`mod@write`] (Arrow -> Parquet): converts an Arrow `Schema` into a
//!   Parquet [`SchemaDescriptor`](par1_format::schema::SchemaDescriptor) via
//!   [`arrow_to_parquet_schema`] and optionally serializes the Arrow schema
//!   into `ARROW:schema` footer metadata via [`embed_arrow_schema`] (requires
//!   the `ipc` feature).
//! - [`read`] (Parquet -> Arrow): derives an Arrow schema and per-field
//!   assembly trees ([`ArrowSchemaMapping`]) from Parquet metadata via
//!   [`parquet_to_arrow`] (optionally applying embedded `ARROW:schema` hints
//!   when the `ipc` feature is enabled) or maps onto a caller-requested schema
//!   via [`parquet_to_arrow_requested`].
//! - Direct IR-to-Arrow translation: [`schema_to_arrow`] and [`type_to_arrow`]
//!   translate `par1-ir` schemas and types directly to Arrow.
//! - GeoArrow WKB support: Arrow fields with
//!   [`ARROW_EXTENSION_NAME_KEY`] set to [`GEOARROW_WKB_EXTENSION_NAME`]
//!   (`"geoarrow.wkb"`) map to and from Parquet `GEOMETRY` and `GEOGRAPHY`
//!   logical types.
//!
//! # Example
//!
//! ```
//! use arrow_schema::{DataType, Field, Schema};
//! use par1_arrow::schema::{
//!     ArrowSchemaOptions, arrow_to_parquet_schema, parquet_to_arrow,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let arrow_schema = Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, true),
//! ]);
//! let parquet_schema = arrow_to_parquet_schema(&arrow_schema, false, None)?;
//! let mapping = parquet_to_arrow(&parquet_schema, None, &ArrowSchemaOptions::default())?;
//!
//! assert_eq!(mapping.schema().fields().len(), 2);
//! assert_eq!(mapping.schema().field(0).data_type(), &DataType::Int64);
//! assert_eq!(mapping.schema().field(1).data_type(), &DataType::Utf8);
//! # Ok(())
//! # }
//! ```

pub(crate) mod arrow_to_ir;
pub(crate) mod depth;
pub(crate) mod geoarrow;
pub(crate) mod ir_to_arrow;
pub mod read;
pub mod write;

pub use geoarrow::{
    ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME,
};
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
