//! Shared Arrow ↔ Parquet mapping: schema conversion, nested level
//! computation, leaf column splitting, and dictionary/REE normalization.
//!
//! - [`schema`]: bidirectional Arrow ↔ Parquet schema conversion.
//! - [`nested`]: definition and repetition level computation ([`Levels`]) for
//!   nested Arrow columns.
//! - [`leaf`]: splitting Arrow columns into leaf inputs ([`LeafColumn`]).
//! - [`dict_input`]: Arrow `DictionaryArray` and `RunArray` normalization and
//!   dictionary remapping caches.

pub mod dict_input;
pub mod leaf;
pub mod nested;
pub mod schema;

pub use leaf::LeafColumn;
pub use nested::Levels;
