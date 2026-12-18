//! Integration tests for the native and Arrow writers.
//!
//! Run `cargo test -p par1-tests --test writer` with the default features.
//! Filter by module, for example `cargo test -p par1-tests --test writer api::`.
//! A single test binary shares the Arrow and Parquet helpers across suites.

mod helpers;

mod api;
mod bloom;
mod encodings;
mod interop;
mod nested;
mod types;
mod verification;
