//! Binding host column selectors against a scan's effective schema.
//!
//! A host number such as `90` might refer to an integer score in one file
//! and a floating-point score in another. [`FilterSchema::bind`] identifies
//! the column in the schema selected for the scan. The binding uses
//! [`BoundColumn::value_type`] to convert the literal, even when the column
//! uses a dictionary.
//!
//! ```no_run
//! use par1_bridge::filter::{ColumnUse, FilterSchema};
//! use par1_bridge::ir::IrType;
//! use par1_bridge::reader::{OpenOptions, ParquetFile, col};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let source = std::fs::File::open("users.parquet")?;
//! let file = ParquetFile::open(&source, OpenOptions::default())?;
//! let schema = FilterSchema::new(&file, &[]);
//!
//! let score = col("score");
//! let bound = schema.bind(&score, ColumnUse::Value)?;
//! let _high_score = match bound.value_type() {
//!     IrType::Int32 => score.ge(90_i32),
//!     IrType::Float64 => score.ge(90.0_f64),
//!     _ => return Err("unsupported score type".into()),
//! };
//! # Ok(())
//! # }
//! ```

mod binding;
#[cfg(test)]
mod tests;

pub use binding::{BoundColumn, ColumnUse, FilterSchema};
