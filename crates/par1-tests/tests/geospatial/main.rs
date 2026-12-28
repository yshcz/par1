//! Cross-crate geospatial interop, writer/reader round-trip, and differential
//! bounding-box pruning tests across `par1-format`, `par1-ir`, `par1-writer`,
//! `par1-reader`, `par1-arrow`, and `parquet` 60.2.0.

#![forbid(unsafe_code)]

mod adversarial;
mod geoarrow_reader;
mod helpers;
mod interop_and_nested;
mod pruning_differential;
mod writer_input_matrix;
mod writer_validation;
