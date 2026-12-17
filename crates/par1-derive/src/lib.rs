//! Procedural derive macros for `par1-row` Parquet record and value traits.
//!
//! `par1-row` defines the traits that bridge plain Rust types and `par1`'s
//! columnar batches, but writing the schema, batch conversion, and column
//! handle implementations by hand for every record type is tedious boilerplate.
//! This crate is the code-generation companion to `par1-row`: it turns a type
//! definition and its `#[parquet(...)]` annotations into those trait
//! implementations at compile time.
//!
//! Prefer enabling the `derive` feature (or `full`) on `par1`, or `derive` on
//! `par1-row`, rather than depending on `par1-derive` directly:
//!
//! ```toml
//! [dependencies]
//! par1 = { version = "0.1.0", features = ["full"] }
//! ```
//!
//! # Choosing a derive
//!
//! All four macros already include schema metadata and typed column handles
//! (`T::cols()`), so pick **one** per type. If a type needs both reading and
//! writing, derive [`ParquetRow`] rather than combining [`ParquetRead`] and
//! [`ParquetWrite`]:
//!
//! | Derive | Schema & `cols()` | Read path | Write path | Typical use |
//! | --- | --- | --- | --- | --- |
//! | [`ParquetRow`] | yes | yes | yes | Owned records read and written with one type |
//! | [`ParquetRead`] | yes | yes | no | Partial projections, zero-copy borrowed views |
//! | [`ParquetWrite`] | yes | no | yes | Write-only structs (e.g. containing `&'a [T]`) |
//! | [`ParquetSchema`] | yes | no | no | Schema, projection, or filter handles only |
//!
//! # Types and annotations
//!
//! Derives support the Rust shapes that map directly onto Parquet's data model.
//! Structs with named fields act as top-level records or nested `Struct`
//! fields, and may carry a single lifetime `'a` to borrow directly from a
//! decoded batch. Single-field `#[parquet(transparent)]` tuple structs reuse
//! their inner column type, and unit enums are stored as UTF-8 strings.
//!
//! Mapping details are tuned with compile-time validated `#[parquet(...)]`
//! attributes. They cover three areas: schema naming and evolution (such as
//! `rename`, `field_id`, and `default`), logical types (such as `timestamp_us`
//! and `decimal(p, s)`), and writer hints (such as compression, encoding,
//! bloom filters, and `sort_by`).
//!
//! Generated code resolves paths through `::par1::row` by default. When
//! depending on `par1-row` directly without `par1`, add
//! `#[parquet(crate = "par1_row")]`.

#![forbid(unsafe_code)]

mod attrs;
mod expand;

use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

use expand::Mode;

/// Derives schema metadata, typed column handles (`cols()`), reading, and
/// writing in one macro.
///
/// Use this instead of combining [`ParquetRead`] and [`ParquetWrite`]. Supports
/// structs with named fields, `#[parquet(transparent)]` tuple structs, and unit
/// enums.
#[proc_macro_derive(ParquetRow, attributes(parquet))]
pub fn derive_parquet_row(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::ROW)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives schema metadata, typed column handles (`cols()`), and reading only.
///
/// Useful for partial projection structs or zero-copy borrowed views with a
/// single lifetime parameter (such as `struct LogRef<'a> { url: &'a str }`).
#[proc_macro_derive(ParquetRead, attributes(parquet))]
pub fn derive_parquet_read(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::READ)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives schema metadata, typed column handles (`cols()`), and writing only.
///
/// Useful for write-only inputs or structs containing borrowed slices such as
/// `&'a [T]`.
#[proc_macro_derive(ParquetWrite, attributes(parquet))]
pub fn derive_parquet_write(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::WRITE)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives schema metadata and typed column handles (`cols()`) without read or
/// write support.
#[proc_macro_derive(ParquetSchema, attributes(parquet))]
pub fn derive_parquet_schema(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::SCHEMA)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
