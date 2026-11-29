//! Shared Arrow ↔ Parquet mapping: schema conversion, nested level
//! computation, leaf column splitting, and dictionary/REE normalization.

pub mod dict_input;
pub mod leaf;
pub mod nested;
pub mod read_schema;
pub mod schema;

pub use leaf::LeafColumn;
pub use nested::Levels;
