//! Read and write Parquet files with par1 in Apache DataFusion.
//!
//! DataFusion plans queries, schedules work across partitions, and runs operators
//! such as joins and aggregates. par1 reads and writes the Parquet files. They
//! exchange Arrow record batches and share DataFusion's object stores.
//!
//! # Getting started
//!
//! Enable `full` for SQL and DataFrame applications with compression support.
//!
//! ```toml
//! [dependencies]
//! par1-datafusion = { version = "0.1", features = ["full"] }
//! ```
//!
//! Register par1 before creating tables. This example reads an existing file
//! with an integer `id` column.
//!
//! ```no_run
//! # #[cfg(all(feature = "sql", feature = "reader"))]
//! # async fn query() -> par1_datafusion::datafusion::common::Result<()> {
//! use par1_datafusion::Par1SessionContextExt;
//! use par1_datafusion::datafusion::prelude::SessionContext;
//!
//! let ctx = SessionContext::new();
//! ctx.register_par1()?;
//! ctx.sql("CREATE EXTERNAL TABLE events STORED AS PARQUET LOCATION 'events.parquet'")
//!     .await?.collect().await?;
//! let batches = ctx.sql("SELECT id FROM events WHERE id > 10")
//!     .await?.collect().await?;
//! # Ok(())
//! # }
//! # fn main() {}
//! ```
//!
//! Registration changes the session's Parquet format for subsequent SQL
//! statements such as `CREATE EXTERNAL TABLE` and `COPY TO`. Existing tables
//! retain their providers. DataFusion's built-in `read_parquet`,
//! `register_parquet`, and `write_parquet` helpers bypass this registry.
//! Use `read_par1`, `register_par1_table`, and `write_par1` for DataFrames.
//!
//! # Choosing an API
//!
//! * **SQL** — Enable `sql` and call `ctx.register_par1()?` once per session.
//! * **DataFrames** — Enable `session` to pass [`Par1Options`] directly to
//!   `ctx.read_par1(path, options)`. This works without global registration.
//! * **Table providers** — Supply [`Par1Format`] to a `ListingTable` to choose
//!   the format for one table. Use [`Par1FormatFactory`] to configure a session.
//! * **Physical plans** — Use the scan or sink directly if your application
//!   already knows the files, schema, and partitioning.
//!
//! # How a query reaches par1
//!
//! ```text
//!          SQL format registry
//!                  │
//!          Par1FormatFactory
//!                  │
//!             Par1Format ◄── ListingTable with an explicit format
//!            ╱          ╲
//!    DataSourceExec    DataSinkExec
//!          │                 │
//!     Par1Source          Par1Sink
//!    files → batches    batches → files
//! ```
//!
//! For a read, the format infers the table schema and reports available file
//! statistics and ordering to DataFusion. The source adapts the query to
//! each file, skips data that cannot match, and streams batches in the
//! requested output schema.
//!
//! For a write, DataFusion routes batches to output files. The sink encodes
//! each file and returns the total row count. Writes support append only.
//!
//! ## API guides in this build
//!
//! * [`Par1Options`] explains how session defaults and per-table options interact.
#![cfg_attr(
    feature = "session",
    doc = "* [`Par1SessionContextExt`] and [`Par1DataFrameExt`] cover registration, reads, and writes."
)]
#![cfg_attr(
    feature = "reader",
    doc = "* [`Par1Source`] explains scans, filtering, and schema evolution. [`load_metadata`] inspects a file independently."
)]
#![cfg_attr(
    feature = "writer",
    doc = "* [`Par1Sink`] covers file layout and encoding. [`create_writer_physical_plan`] builds a write plan."
)]
//!
//! # Features and compatibility
//!
//! | Feature | Default | Enables |
//! | --- | --- | --- |
//! | `reader` | Yes | Schema inference and Parquet scans |
//! | `writer` | Yes | Parquet output |
//! | `codecs` | Yes | Snappy, Gzip, Brotli, LZ4, and Zstd |
//! | `session` | No | Session registration and DataFrame extensions |
//! | `sql` | No | `session` plus DataFusion's SQL parser and planner |
//! | `full` | No | All of the above |
//!
//! With default features, add `sql` for SQL queries or `session` for DataFrames
//! alone. With defaults disabled, select `reader` or `writer` for the operations
//! you need. This crate targets DataFusion 56 and requires Rust 1.95. Its
//! normal dependencies omit both `parquet` and `datafusion-datasource-parquet`.
//!
//! Modular encryption, content-defined chunking, and reader-generated virtual
//! columns such as `file_row_index` are unsupported. Writer planning also
//! rejects unsupported fallback encodings, including ALP, BIT_PACKED, and RLE.

#![forbid(unsafe_code)]

mod format;
mod options;

pub use object_store;

pub use format::{Par1Format, Par1FormatFactory};
pub use options::Par1Options;

#[cfg(feature = "reader")]
mod error;
#[cfg(feature = "reader")]
mod reader;
#[cfg(feature = "reader")]
pub use {
    par1_arrow::reader::{FetchPolicy, ParquetFile, StatisticsTrustPolicy, Utf8Mode},
    reader::{
        Par1FileMetadata, Par1FileMetrics, Par1PruningStatistics, Par1Source, load_metadata,
        ordering_from_prepared_metadata, statistics_from_prepared_metadata,
    },
};

#[cfg(feature = "writer")]
mod writer;
#[cfg(feature = "writer")]
pub use {
    par1_arrow::writer::SortingColumn,
    writer::{Par1Sink, create_writer_physical_plan, table_parquet_options_to_write_options},
};

#[cfg(feature = "session")]
mod session;
#[cfg(feature = "session")]
pub use {
    datafusion,
    session::{
        Par1DataFrameExt, Par1DataFrameWriteOptions, Par1SessionContextExt, Par1SessionStateExt,
        register_par1, register_par1_with_factory, register_par1_with_options,
    },
};

// Keep the original name usable by existing DataFrame callers.
#[cfg(feature = "session")]
#[doc(hidden)]
pub use session::Par1DataFrameWriteOptions as Par1WriteOptions;

const fn assert_send_sync_clone<T: Send + Sync + Clone + 'static>() {}

const _: () = {
    assert_send_sync_clone::<Par1Options>();
    assert_send_sync_clone::<Par1Format>();
    assert_send_sync_clone::<Par1FormatFactory>();
};
