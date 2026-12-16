//! Consolidated integration test binary for `par1-writer`.
//!
//! Compiling all integration suites into one binary compiles `helpers` and
//! shared Arrow/Parquet dev-dependency generics once instead of seven times.

mod helpers;

mod api;
mod bloom;
mod encodings;
mod interop;
mod nested;
mod types;
mod verification;
