//! Derive Parquet schemas, typed column handles, and row readers and writers
//! for Rust types.
//!
//! Enable `derive` on `par1` or `par1-row` to use these macros. The `full`
//! feature on `par1` also includes the reader, writer, and bundled codecs.
//!
//! ```toml
//! [dependencies]
//! par1 = { version = "0.2.0", features = ["full"] }
//! ```
//!
//! Generated code resolves paths through `::par1::row` by default. When
//! depending on `par1-row` directly without `par1`, add
//! `#[parquet(crate = "par1_row")]` on each derived type.
//!
//! # Choosing a derive
//!
//! Choose one derive per type. Each macro generates its own schema and
//! column handles, so combining derives produces conflicting implementations.
//! Use [`ParquetRow`] for types you both read and write.
//!
//! | Derive | Schema & handles | Read path | Write path | Typical use |
//! | --- | --- | --- | --- | --- |
//! | [`ParquetRow`] | yes | yes | yes | Owned records read and written with one type |
//! | [`ParquetRead`] | yes | yes | no | Partial projections, zero-copy borrowed views |
//! | [`ParquetWrite`] | yes | no | yes | Write-only structs (e.g. containing `&'a [T]`) |
//! | [`ParquetSchema`] | yes | no | no | Schema, projection, or filter handles only |
//!
//! # Supported types and generics
//!
//! The exact traits generated depend on the Rust item shape:
//!
//! - Named structs (`struct Row { ... }`) implement the record-level traits
//!   (`ParquetSchema`, `T::cols()`, and, depending on the macro, `ParquetRead`
//!   and `ParquetRowView` and/or `ParquetWrite`) as well as the value traits
//!   (`ParquetType`, `ParquetListElement`, `ParquetFieldCol`, and
//!   `ParquetValueRead`/`ParquetValueWrite`), so a named struct works both as a
//!   top-level Parquet table and as a nested `Struct` field. At least one
//!   non-skipped field is required.
//! - Single-field `#[parquet(transparent)]` tuple structs (`struct Id(i64)`)
//!   implement only the value and column-handle traits (`ParquetType`,
//!   `ParquetListElement`, `ParquetFieldCol`, and
//!   `ParquetValueRead`/`ParquetValueWrite`) by delegating to their inner
//!   field. The inner field accepts logical type attributes (`date`, `time_*`,
//!   `timestamp_*`, `tz`, `decimal(p, s)`, `float16`, `uuid`, `geometry`,
//!   `geography`), while
//!   field-naming, default, skip, and writer storage attributes belong on the
//!   enclosing struct field and are rejected at compile time. Transparent
//!   structs do not implement `ParquetSchema`, `cols()`, `ParquetRead`,
//!   `ParquetWrite`, or `ParquetRowView`; use them as fields inside named
//!   structs or elements of lists and maps.
//! - Unit enums (`enum Status { Open, Closed }`) are stored as UTF-8 strings
//!   and implement `as_parquet_str()`, `ParquetEnumStr`, `BytesColType`, and
//!   the value/column-handle traits (`ParquetType`, `ParquetListElement`,
//!   `ParquetFieldCol`, and `ParquetValueRead`/`ParquetValueWrite`). Like
//!   transparent newtypes, they are field value types and do not implement
//!   record-level traits. At least one unit variant is required.
//!
//! Unit structs, non-transparent or multi-field tuple structs, enums with
//! payloads, and Rust unions are rejected at compile time.
//!
//! Type generic parameters (`<T>`) and const generic parameters
//! (`<const N: usize>`) are not supported yet. Named structs and transparent
//! tuple structs may carry a single lifetime `'a` under [`ParquetRead`] or
//! [`ParquetRow`] to borrow directly from a decoded batch; [`ParquetWrite`]
//! and [`ParquetSchema`] accept lifetime parameters as well. Unit enums cannot
//! carry lifetime parameters.
//!
//! # Attributes
//!
//! Attributes are validated at compile time and may be combined in one
//! `#[parquet(a, b)]` or split across multiple `#[parquet(...)]` attributes.
//! Raw identifier prefixes (`r#`) are stripped from default column and variant
//! names.
//!
//! ## Container attributes
//!
//! - `crate = <path>` or `crate = "<path>"`: path to `par1-row` (default
//!   `::par1::row`).
//! - `transparent`: marks a single-field tuple struct as a transparent wrapper
//!   over its inner column type (invalid on named structs and enums).
//! - `rename_all = "<rule>"`: transforms field or variant wire names unless
//!   overridden by `rename` (valid on named structs and unit enums only;
//!   rejected on `#[parquet(transparent)]` tuple structs). Valid rules:
//!   `"lowercase"`, `"UPPERCASE"`, `"PascalCase"`, `"camelCase"`,
//!   `"snake_case"`, `"SCREAMING_SNAKE_CASE"`, and `"kebab-case"`.
//! - `sort_by(<col> [asc|desc] [nulls_first|nulls_last], ...)`: valid on named
//!   structs only; requires at least one column. Defaults are `asc` and
//!   `nulls_last`. Each `<col>` starts with a non-skipped Rust field name
//!   (mapped to its Parquet wire name) and may include dotted nested column
//!   segments such as `meta.ts desc nulls_first`. Supply rows in the declared
//!   order. `write_options::<T>()` records `sorting_columns` metadata and
//!   leaves the input order unchanged.
//!
//! ## Variant attributes
//!
//! - `rename = "<name>"`: overrides the UTF-8 wire string for a unit enum
//!   variant (takes precedence over `rename_all`).
//!
//! ## Field naming and schema evolution
//!
//! - `rename = "<name>"`: overrides the Parquet column name (takes precedence
//!   over `rename_all`).
//! - `field_id = <i32>`: attaches a Parquet `field_id` (`PARQUET:field_id`).
//!   Reads resolve the column by `field_id` and `T::cols()` addresses it by
//!   `field_id`.
//! - `default` or `default = <expr>`: if the column is missing when reading a
//!   file, populates the field with `Default::default()` or `<expr>` (a
//!   standalone string literal `default = "<expr>"` is parsed as a stringified
//!   expression; parenthesize `default = ("...")` for a literal `&'static str`).
//!   Also supplies the value for `skip` fields on read.
//! - `skip`: excludes the field from the Parquet schema, writes, and
//!   `T::cols()`; populated via `Default::default()` or `default = <expr>` on
//!   read. Cannot be combined with `rename`, `field_id`, logical types, or
//!   writer storage attributes. A named struct must keep at least one
//!   non-skipped field.
//!
//! ## Logical type attributes
//!
//! At most one logical type attribute may appear per field. Compatibility with
//! the Rust field type is checked at compile time, and reads verify that the
//! file column matches.
//!
//! - `date`: `Date32` on `i32`, `jiff::civil::Date`, `chrono::NaiveDate`, or
//!   their `Option` wrappers.
//! - `time_ms`: `Time32(Millisecond)` on `i32`, `jiff::civil::Time`,
//!   `chrono::NaiveTime`, or `Option`.
//! - `time_us`, `time_ns`: `Time64(Microsecond | Nanosecond)` on `i64`,
//!   `jiff::civil::Time`, `chrono::NaiveTime`, or `Option`.
//! - `timestamp_ms`, `timestamp_us`, `timestamp_ns`: `Timestamp` in the given
//!   unit on `i64`, `jiff::civil::DateTime`, `jiff::Timestamp`,
//!   `chrono::NaiveDateTime`, `chrono::DateTime<chrono::Utc>`, or `Option`.
//!   Defaults to no timezone for `i64` and civil/naive types, and `"UTC"` for
//!   UTC instant types.
//! - `tz = "<tz>"`: non-empty timezone metadata on a timestamp field. Requires
//!   `timestamp_ms`, `timestamp_us`, or `timestamp_ns`, and is allowed only on
//!   `i64` and UTC instant types (rejected on civil/naive datetimes).
//! - `float16`: `Float16` (raw IEEE 754 binary16 bits) on `u16` or
//!   `Option<u16>`.
//! - `uuid`: `Uuid` on `[u8; 16]`, `uuid::Uuid`, or `Option`. Enforces strict
//!   `IrType::Uuid` matching on read (rejecting unannotated
//!   `FixedSizeBinary(16)`).
//! - `decimal(p, s)`: `Decimal32` on `i32` (`1 <= p <= 9`), `Decimal64` on
//!   `i64` (`1 <= p <= 18`), or `Decimal128` on `i128` (`1 <= p <= 38`), plus
//!   `Option` wrappers, with `0 <= s <= p`.
//! - `geometry` or `geometry(crs = "<crs>")`: planar `GEOMETRY` WKB on
//!   `Vec<u8>`, `&[u8]`, `bytes::Bytes`, `Geometry<T>`, or `Option`. Omitting
//!   `crs` uses `OGC:CRS84`; `crs = ""` is rejected.
//! - `geography` or `geography(crs = "<crs>", algorithm = "<alg>")`: geodesic
//!   `GEOGRAPHY` WKB on `Vec<u8>`, `&[u8]`, `bytes::Bytes`, `Geography<T>`, or
//!   `Option`. Omitting `crs` uses `OGC:CRS84`; `algorithm` accepts
//!   `"spherical"`, `"vincenty"`, `"thomas"`, `"andoyer"`, or `"karney"`
//!   (default `"spherical"`).
//!
//! ## Writer storage attributes
//!
//! Field-level storage attributes are collected by
//! `ParquetSchema::column_settings` and applied automatically by
//! `write_options::<T>()`:
//!
//! - Compression (at most one): `uncompressed`, `snappy`, `lz4`, `lz4_raw`,
//!   `zstd[=level]` (`-131072..=22`, default `1`), `gzip[=level]` (`0..=9`,
//!   default `6`), `brotli[=level]` (`0..=11`, default `1`).
//! - Fallback encoding (at most one): `plain` (`PLAIN`), `rle` (`RLE`),
//!   `delta` (`DELTA_BINARY_PACKED`), `delta_length`
//!   (`DELTA_LENGTH_BYTE_ARRAY`), `delta_byte_array` (`DELTA_BYTE_ARRAY`),
//!   `byte_stream_split` (`BYTE_STREAM_SPLIT`).
//! - Dictionary (at most one): `dict` (enable) or `no_dict` (disable).
//! - Bloom filter: `bloom` or `bloom(fpp = <f64>, ndv = <u64>)`, where `fpp`
//!   lies in `(0.0, 1.0)` (writer default `0.05`) and `ndv >= 1` (writer
//!   default derived from row-group size). Both parameters are optional.
//! - Statistics: `stats = "none" | "chunk" | "page"` (omit statistics,
//!   column-chunk statistics only, or chunk statistics plus page-level Column
//!   Indexes).

#![forbid(unsafe_code)]

mod attrs;
mod expand;

use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

use expand::Mode;

/// Derives schema metadata, typed column handles, reading, and writing in one
/// macro.
///
/// Use this instead of combining [`ParquetRead`] and [`ParquetWrite`]. On
/// named structs, generates `ParquetSchema`, `T::cols()`, `ParquetRead`,
/// `ParquetRowView`, `ParquetWrite`, and nested value traits. On
/// `#[parquet(transparent)]` single-field tuple structs and unit enums,
/// generates value and column-handle traits (`ParquetType`,
/// `ParquetValueRead`, `ParquetValueWrite`, `ParquetFieldCol`) for use as
/// fields inside named structs.
///
/// Supports `#[parquet(...)]` attributes for naming and evolution (`rename`,
/// `rename_all`, `field_id`, `default`, `skip`), logical types (`date`,
/// `time_*`, `timestamp_*`, `tz`, `decimal(p, s)`, `float16`, `uuid`,
/// `geometry`, `geography`), and
/// writer settings (compression, encoding, `dict`/`no_dict`, `bloom`, `stats`,
/// `sort_by`). See the [crate-level attribute guide](crate#attributes) for the
/// full reference, valid ranges, and defaults.
///
/// # Examples
///
/// ```rust,ignore
/// use par1::ParquetRow;
///
/// #[derive(ParquetRow)]
/// #[parquet(transparent)]
/// struct UserId(i64);
///
/// #[derive(ParquetRow)]
/// #[parquet(rename_all = "snake_case")]
/// enum Status {
///     Pending,
///     #[parquet(rename = "done")]
///     Completed,
/// }
///
/// #[derive(ParquetRow)]
/// #[parquet(sort_by(id asc))]
/// struct Record {
///     #[parquet(field_id = 1)]
///     id: UserId,
///     #[parquet(zstd = 3, bloom(fpp = 0.01, ndv = 10_000))]
///     name: String,
///     status: Status,
///     #[parquet(decimal(9, 2))]
///     amount: Option<i32>,
///     #[parquet(default)]
///     note: String,
/// }
/// ```
#[proc_macro_derive(ParquetRow, attributes(parquet))]
pub fn derive_parquet_row(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::ROW)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives schema metadata, typed column handles, and reading only.
///
/// On named structs, generates `ParquetSchema`, `T::cols()`, `ParquetRead`,
/// `ParquetRowView`, and nested read value traits. On
/// `#[parquet(transparent)]` tuple structs and unit enums, generates read-side
/// value and column-handle traits for use as fields.
///
/// Useful for partial projections or zero-copy borrowed views carrying a
/// single lifetime `'a` (read via `T::reader_with(...).next_batch()` or
/// `iter_batch`). See the
/// [crate-level attribute guide](crate#attributes) for all `#[parquet(...)]`
/// options.
///
/// # Example
///
/// ```rust,ignore
/// use par1::ParquetRead;
///
/// #[derive(ParquetRead)]
/// struct LogView<'a> {
///     #[parquet(field_id = 1)]
///     id: i64,
///     url: &'a str,
///     #[parquet(default)]
///     referrer: Option<&'a str>,
/// }
/// ```
#[proc_macro_derive(ParquetRead, attributes(parquet))]
pub fn derive_parquet_read(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::READ)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives schema metadata, typed column handles, and writing only.
///
/// On named structs, generates `ParquetSchema`, `T::cols()`, `ParquetWrite`,
/// and nested write value traits. On `#[parquet(transparent)]` tuple structs
/// and unit enums, generates write-side value and column-handle traits for use
/// as fields.
///
/// Useful for write-only structs containing borrowed slices such as `&'a str`,
/// `&'a [u8]`, or `&'a [T]`. See the
/// [crate-level attribute guide](crate#attributes) for all `#[parquet(...)]`
/// options.
///
/// # Example
///
/// ```rust,ignore
/// use par1::ParquetWrite;
///
/// #[derive(ParquetWrite)]
/// struct BatchRow<'a> {
///     id: i64,
///     tags: &'a [String],
///     #[parquet(zstd)]
///     payload: &'a [u8],
/// }
/// ```
#[proc_macro_derive(ParquetWrite, attributes(parquet))]
pub fn derive_parquet_write(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::WRITE)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives schema metadata and typed column handles without read or write
/// support.
///
/// On named structs, generates `ParquetSchema`, `T::cols()`, and schema-level
/// field traits (`ParquetType`, `ParquetListElement`, `ParquetFieldCol`). On
/// `#[parquet(transparent)]` tuple structs and unit enums, generates
/// schema-level value and column-handle traits for use as fields.
///
/// Useful when a type is only needed to build projections, `write_options`, or
/// compile-time checked filters via `T::cols()`. See the
/// [crate-level attribute guide](crate#attributes) for all `#[parquet(...)]`
/// options.
///
/// # Example
///
/// ```rust,ignore
/// use par1::ParquetSchema;
///
/// #[derive(ParquetSchema)]
/// struct EventFilterSchema {
///     #[parquet(field_id = 1)]
///     id: i64,
///     city: String,
/// }
///
/// let cols = EventFilterSchema::cols();
/// let filter = cols.city.eq("Seoul");
/// ```
#[proc_macro_derive(ParquetSchema, attributes(parquet))]
pub fn derive_parquet_schema(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand::expand(&input, Mode::SCHEMA)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
