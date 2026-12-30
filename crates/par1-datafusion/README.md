# `par1-datafusion`

Read and write Parquet files with par1 in Apache DataFusion 56. DataFusion
plans the query and runs its operators. par1 turns files into Arrow record
batches for scans and encodes batches for writes.

## Getting started

The `full` feature includes SQL, DataFrame helpers, reading, writing, and
compression. This example uses Tokio to run the query.

```toml
[dependencies]
par1-datafusion = { version = "0.1", features = ["full"] }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Run in a directory where you can create `events.parquet`. The example
writes two events, registers the file as a table, and selects one row.

```rust
use par1_datafusion::Par1SessionContextExt;
use par1_datafusion::datafusion::{common::Result, prelude::SessionContext};

#[tokio::main]
async fn main() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.register_par1()?;

    ctx.sql(
        "COPY (SELECT column1 AS id FROM (VALUES (5), (15)))
         TO 'events.parquet' STORED AS PARQUET",
    )
    .await?
    .collect()
    .await?;

    ctx.sql("CREATE EXTERNAL TABLE events STORED AS PARQUET LOCATION 'events.parquet'")
        .await?
        .collect()
        .await?;

    let batches = ctx.sql("SELECT id FROM events WHERE id > 10")
        .await?
        .collect()
        .await?;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    Ok(())
}
```

From the workspace, run the [SQL and DataFrame example](examples/sql_quickstart.rs)
to try both APIs in a temporary directory.

```bash
cargo run -p par1-datafusion --example sql_quickstart --features full
```

## Choosing an API

| Goal | Entry point |
| --- | --- |
| Use SQL with Parquet tables | Call `register_par1()` before creating tables |
| Read a file or directory | `ctx.read_par1(path, options)` |
| Register one table by name | `ctx.register_par1_table(name, path, options)` |
| Write a DataFrame | `df.write_par1(path, layout, writer_options)` |
| Configure a custom listing table | `Par1Format` |
| Build a physical plan | `Par1Source` or `create_writer_physical_plan` |
| Inspect file statistics and ordering | `load_metadata` and the helpers in the [API documentation](https://docs.rs/par1-datafusion) |

Registration replaces the Parquet format in the current session for future
statements. Existing tables retain their providers. DataFusion's built-in
`read_parquet`, `register_parquet`, and `write_parquet` bypass the registry.

### DataFrames

The DataFrame helpers work without registering a session-wide format.
With the same dependencies and the file above, this program writes one
filtered file. `Par1DataFrameWriteOptions` controls the output layout and
sorting. Use `Par1Options` to change how each file is read or encoded.

```rust
use par1_datafusion::datafusion::{common::Result, prelude::{SessionContext, col, lit}};
use par1_datafusion::{
    FetchPolicy, Par1DataFrameExt, Par1DataFrameWriteOptions, Par1Options,
    Par1SessionContextExt,
};

#[tokio::main]
async fn main() -> Result<()> {
    let ctx = SessionContext::new();
    let options = Par1Options::new().with_fetch_policy(FetchPolicy::Adaptive);
    let events = ctx.read_par1("events.parquet", options).await?;
    let filtered = events.filter(col("id").gt(lit(10_i64)))?;

    let layout = Par1DataFrameWriteOptions::new().with_single_file_output(true);
    filtered.write_par1("filtered.parquet", layout, None).await?;
    Ok(())
}
```

## How a query reaches par1

SQL resolves `PARQUET` through `Par1FormatFactory`. A listing table can
also use a `Par1Format` directly. The format connects DataFusion's physical
plans to par1.

* **Reading.** `Par1Format` infers the table schema, statistics, and ordering.
  `Par1Source` adapts projections and predicates to each file before reading
  batches. Missing fields become nulls and partition values can supply
  columns absent from a file. A valid cached footer can serve both planning
  and scanning. Large footers and page indexes can require additional reads.
* **Filtering.** Statistics, Bloom filters, and page indexes can rule out
  whole regions. For the remaining rows, par1 can evaluate simple conditions
  directly and call DataFusion for expressions over a column or batch.
  Dynamic bounds from sorts and joins can skip more data as the query runs.
* **Writing.** DataFusion routes batches to output files, including Hive
  partitions. `Par1Sink` tracks encoder and upload buffers against DataFusion's
  `MemoryPool`. Single-file and Hive outputs wait for successful input completion.
  In an unpartitioned directory, rotated files are published as they finish.
  Multi-file writes are not atomic. On error, check `Par1Sink::written()` for
  successful files before retrying an append. Only append writes are supported.

### Configuration

`register_par1()` enables `pushdown_filters` and `reorder_filters` on the
session. The format factory reads current session settings when it creates
a format, then applies statement options. To keep existing session settings,
call `register_par1_with_factory(Par1FormatFactory::new())`. To use fixed
base options, call `register_par1_with_options(options)`.

When DataFusion pushes a predicate into a scan, **either** the session or
the scan can enable row filter pushdown. For pruning alone, turn off
`pushdown_filters` in both places. In SQL, run
`SET datafusion.execution.parquet.pushdown_filters = false` after
registration and before creating the table, and keep it disabled while
querying.

For parallel encoding within a file, enable `allow_single_file_parallelism`
and leave `max_row_group_bytes` unset. The writer uses bounded queues for
nonempty schemas. `maximum_parallel_row_group_writers` and
`maximum_buffered_record_batches_per_stream` control their capacities.
A byte limit on row groups selects the sequential writer.

par1's `FileMetadataCache` entries validate `size`, `last_modified`, `e_tag`,
and `version`. Through SQL and `ListingTable`, DataFusion 56 consults its
higher-level `FileStatisticsCache` before invoking
`Par1Format::infer_stats_and_ordering`, and that cache checks only `size`,
`last_modified`, and schema fingerprint. If an object is replaced in place
with the same byte size and `last_modified` timestamp (changing only `e_tag`
or `version`), invalidate the `FileStatisticsCache` entry or disable it with
`CacheManagerConfig::with_file_statistics_cache_limit(0)`.

## Features and compatibility

| Feature | Default | Enables |
| --- | --- | --- |
| `reader` | Yes | Schema inference and scans |
| `writer` | Yes | Parquet output |
| `codecs` | Yes | Snappy, Gzip, Brotli, LZ4, and Zstd |
| `session` | No | Session registration and DataFrame extensions |
| `sql` | No | `session` and DataFusion SQL support |
| `full` | No | All of the above |

This crate requires Rust 1.95 to match DataFusion 56. The core par1 crates
remain on Rust 1.88. Normal dependencies exclude Arrow's `parquet` crate and
`datafusion-datasource-parquet`, including with `full` enabled.

## Benchmarks

End-to-end Apache DataFusion `56.0.0` SQL benchmarks comparing `par1-datafusion`
against DataFusion's built-in Parquet implementation.

### Methodology and Environment

- **Host**: Apple M1 (8 logical cores, 16 GiB RAM, macOS `aarch64`),
  `rustc 1.100.0 (0ef1bc386 2026-11-09)`, Apache DataFusion `56.0.0`.
- **Timing**: alternating best-of-3 runs (`PAR1_BEST=3`) across four matrix
  configurations (`threads=all(8)` vs `threads=1`, `warm` vs `cold` metadata
  cache). Output equivalence across backends is verified on all 27/27 queries:
  22/27 check exact full-row multiset equality across every projected column,
  and the 5 `ORDER BY "EventTime" ... LIMIT k` queries without a tie-breaker
  column check schema, row count, and the ordered `"EventTime"` sequence.
- **Backends**:
  - `default`: DataFusion built-in Parquet (`pushdown_filters = false`).
  - `pushdown`: DataFusion built-in Parquet (`pushdown_filters = true`,
    `reorder_filters = true`).
  - `par1`: `par1-datafusion` (default `pushdown_filters = true`,
    `reorder_filters = true`).
- **Datasets**:
  - **Single-file (22 queries)**: ClickBench `hits_1.parquet` (`174,965,044` B /
    166.9 MiB, 1,000,000 rows, 105 columns, Snappy) over an in-memory
    zero-latency `ObjectStore`.
  - **Multi-file 2 ms RTT (5 queries)**: 8 multi-row-group Parquet files
    (`69,540,833` B / 66.3 MiB, 4 row groups per file, Zstd + Page Index + Bloom
    filter on `UserID`) over a simulated async `LatencyObjectStore` injecting
    `2 ms` RTT per `get_opts` or coalesced `get_ranges` RPC.

### Geomean Summary (Speedup Ratio, Higher is Faster)

| Threads | Metadata Cache | Single-file (22q) vs `default` | Single-file (22q) vs `pushdown` | Multi-file 2 ms RTT (5q) vs `default` | Multi-file 2 ms RTT (5q) vs `pushdown` |
|---|---|---:|---:|---:|---:|
| `all (8)` | `warm` | **1.96x** | **1.59x** | **1.23x** | **1.66x** |
| `all (8)` | `cold` | **1.80x** | **1.42x** | **1.17x** | **1.50x** |
| `1` | `warm` | **2.34x** | **1.70x** | **1.31x** | **1.74x** |
| `1` | `cold` | **2.09x** | **1.52x** | **1.32x** | **1.75x** |

### Representative Per-Query Highlights (`threads=all(8)`, `warm` metadata cache)

`RPC / MiB` reports object-store request rounds and bytes read per query.

| Query | Rows | `default` (RPC / MiB) | `pushdown` (RPC / MiB) | `par1` (RPC / MiB) | vs `default` | vs `pushdown` |
|---|---:|---:|---:|---:|---:|---:|
| `Q0_count` | 1 | 0.28 ms (1 / 0.00) | 0.28 ms (1 / 0.00) | 0.28 ms (1 / 0.00) | 1.00x | 1.00x |
| `Q0_narrow` | 1,000,000 | 32.86 ms (4 / 46.34) | 32.99 ms (4 / 46.34) | 21.53 ms (4 / 48.27) | 1.53x | 1.53x |
| `Q0_wide` | 1,000,000 | 186.89 ms (4 / 166.79) | 187.77 ms (4 / 166.79) | 130.13 ms (4 / 166.83) | 1.44x | 1.44x |
| `Q1` | 1 | 1.05 ms (4 / 0.01) | 1.05 ms (4 / 0.01) | 0.66 ms (4 / 0.01) | 1.61x | 1.60x |
| `Q19` | 4 | 31.45 ms (4 / 42.80) | 2.67 ms (5 / 4.77) | 1.35 ms (5 / 25.52) | 23.34x | 1.98x |
| `Q40_in` | 10 | 5.64 ms (3 / 4.90) | 6.04 ms (11 / 4.90) | 4.05 ms (3 / 5.90) | 1.39x | 1.49x |
| `Q20` (`LIKE`) | 1 | 38.50 ms (4 / 32.10) | 38.61 ms (4 / 32.10) | 20.29 ms (4 / 32.10) | 1.90x | 1.90x |
| `Q22` (`LIKE`/`NOT LIKE`) | 10 | 80.13 ms (4 / 59.63) | 74.51 ms (9 / 40.10) | 42.56 ms (4 / 60.49) | 1.88x | 1.75x |
| `Q23` (105-col `LIKE`+TopK) | 10 | 207.55 ms (4 / 166.79) | 114.50 ms (10 / 166.79) | 55.46 ms (6 / 166.83) | 3.74x | 2.06x |
| `TopK_NullsLast` | 20 | 35.01 ms (4 / 46.34) | 30.64 ms (7 / 46.34) | 11.93 ms (6 / 48.58) | 2.93x | 2.57x |
| `TopK_NullsFirst` | 20 | 30.75 ms (3 / 43.62) | 30.54 ms (5 / 43.62) | 8.52 ms (5 / 44.09) | 3.61x | 3.58x |
| `Join_DimUsers` | 391 | 34.73 ms (4 / 46.34) | 9.07 ms (6 / 26.01) | 5.19 ms (5 / 27.70) | 6.69x | 1.75x |
| `Join_Self` | 25 | 9.21 ms (7 / 15.70) | 6.32 ms (9 / 10.97) | 4.27 ms (8 / 11.75) | 2.15x | 1.48x |
| `Rtt_PointLookup` | 4 | 9.85 ms (12 / 0.91) | 13.66 ms (13 / 0.94) | 8.71 ms (12 / 0.91) | 1.13x | 1.57x |
| `Rtt_SelectiveLike` | 137 | 57.68 ms (32 / 63.31) | 63.25 ms (68 / 64.72) | 45.40 ms (40 / 63.73) | 1.27x | 1.39x |
| `Rtt_MultiFilter` | 97 | 32.59 ms (7 / 11.55) | 60.32 ms (24 / 11.15) | 39.93 ms (21 / 14.50) | 0.82x | 1.51x |
| `Rtt_TopK` | 20 | 16.27 ms (12 / 14.96) | 19.86 ms (22 / 14.99) | 12.66 ms (15 / 12.88) | 1.28x | 1.57x |
| `Rtt_Join` | 391 | 33.85 ms (36 / 11.33) | 44.06 ms (44 / 8.65) | 18.16 ms (42 / 9.91) | 1.86x | 2.43x |

### Caveats (Neutral and Slower Cases)

- **Metadata-only warm `Q0_count`**: neutral (`1.00x`, `0.28 ms` on 8 threads /
  `0.63 ms` on 1 thread) because `COUNT(*)` reads only row-group metadata and
  decodes no data pages.
- **Cold 105-column footer decode (`Q0_count` cold)**: slower than built-in
  DataFusion (`0.92 ms` vs `0.63 ms` `default` `0.69x` / `0.57 ms` `pushdown`
  `0.62x` on 8 threads; `1.93 ms` vs `1.20 ms` / `1.15 ms` on 1 thread) at
  identical `2` RPCs / `0.50 MiB` due to Thrift footer decode overhead across
  105 columns (`Q1` cold 8t `0.98x` vs `pushdown` and `Q19_range` cold 8t
  `0.84x` vs `pushdown` show the same sub-millisecond cold footer cost). On
  cold RTT lookups with Bloom filters (`Rtt_PointLookup` cold 8t), `par1` runs
  in `11.91 ms` vs `13.41 ms` `default` (`1.13x`) / `17.15 ms` `pushdown`
  (`1.44x`) with identical `20` RPC / `4.91 MiB` traffic.
- **Multi-column selective filters over high-RTT storage (`Rtt_MultiFilter`)**:
  slower than `default` (`39.93 ms` vs `32.59 ms` on 8t warm `0.82x`; `42.52 ms`
  vs `35.24 ms` on 8t cold `0.83x`; `61.94 ms` vs `59.62 ms` on 1t warm `0.96x`;
  `65.11 ms` vs `57.53 ms` on 1t cold `0.88x`) because filter-first reads take
  more RPC round trips than one-round full-row-group reads (`21` vs `7` RPCs on
  8t warm), while remaining `1.47x`–`1.92x` faster than DataFusion's built-in
  `pushdown` across all four configurations.

### Reproducing Benchmarks

```bash
# Fetch and verify ClickBench hits_1.parquet
./scripts/fetch-bench-data clickbench

# Run Criterion suite
cargo bench -p par1-bench --bench datafusion_clickbench

# Run alternating best-of-3 matrix table (warm + cold)
PAR1_BEST=3 PAR1_DF_THREADS=all PAR1_DF_CACHE=both \
  cargo bench -p par1-bench --bench datafusion_clickbench
```

## Explicit Limitations

The following features return explicit `DataFusionError::NotImplemented` or
`DataFusionError::Configuration` errors rather than being silently ignored:

- **Parquet Modular Encryption** (`crypto.file_encryption`,
  `crypto.file_decryption`, `crypto.factory_id`).
- **Virtual columns** (`file_row_index` and reader-synthesized virtual columns).
- **Content-Defined Chunking (CDC)** (`content_defined_chunking.enabled`).
- **Unsupported writer fallback encodings** (`ALP`, `BIT_PACKED`, `RLE`, and
  dictionary encodings configured as fallback encodings when dictionary
  encoding is disabled).
