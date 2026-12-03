# par1

An alternative Apache Parquet implementation in Rust, compatible with `arrow-rs`.

See the [API documentation](https://docs.rs/par1) for examples and the full API.

## Workspace Structure

```text
            ┌──────────────────────────────────────────┐
            │                   par1                   │  Top-level facade
            └────┬────────────────┬───────────────┬────┘
                 │                │ (opt-in)      │
                 │    ┌───────────▼───────────┐   │
                 │    │      par1-compat      │   │
                 │    │  arrow-rs `parquet`   │   │
                 │    └───────────┬───────────┘   │
                 │                │               │
      ┌──────────▼────────────────▼──┐     ┌──────▼──────────────────┐
      │         par1-writer          │     │       par1-reader       │
      │    RecordBatch → Parquet     │     │   Parquet → RecordBatch │
      └────┬────────┬────────┬───────┘     └────┬────────┬───────┬───┘
           │        │        │                  │        │       │
           │        │   ┌────▼──────────────────▼────┐   │       │
           │        │   │         par1-arrow         │   │       │
           │        │   │    Arrow ↔ Parquet map     │   │       │
           │        │   └─────────────┬──────────────┘   │       │
           │        │                 │                  │       │
┌──────────▼──┐  ┌──▼─────────────────▼──┐  ┌────────────▼───────▼──┐
│ par1-kernel │  │      par1-format      │  │     par1-compress     │
│             │  │                       │  │                       │
│ Encoding,   │  │ Schema, metadata,     │  │ SegmentBuf and page   │
│ dict, stats │  │ Thrift R/W, framing   │  │ compression codecs    │
│ & levels    │  │                       │  │                       │
└─────────────┘  └───────────────────────┘  └───────────────────────┘
```

## Features

par1 reads and writes Parquet files using native columnar batches. Optional Arrow adapters read and write Arrow record batches. Both paths support flat and nested columns, Data Page v1 and v2, standard encodings, and six compression codecs. The reader supports row filters and pruning by statistics, page index, and Bloom filter.

What does not work yet:

- A built-in async reader driver. Callers can drive the decoder's I/O requests with their own runtime.
- Parquet Modular Encryption.
- The ALP encoding.
- `Union` columns, and reading into `RunEndEncoded` arrays (the writer accepts them).
- Content-defined chunking in the writer.

`par1-format` can be used on its own to read and write Thrift metadata: footers, page headers, page indexes and Bloom filter headers.

For code that already holds arrow-rs's `parquet` types, the opt-in `compat` feature converts `ParquetMetaData` (with statistics and page indexes), `SchemaDescriptor` and `WriterProperties` in both directions, and provides `ArrowWriter` and `FileWriter` that take `parquet`'s types.

## Usage

No Cargo features are enabled by default. Enable `reader` and/or `writer` for native batches (`par1::ir::IrBatch`), and `codecs` or an individual codec for compression. Native entry points are under `par1::reader` and `par1::writer` and remain native when another dependency enables Arrow.

```toml
[dependencies]
par1 = { path = "crates/par1", features = ["reader", "writer", "codecs"] }
```

For Arrow record batches, enable `arrow` with the desired `reader` or `writer` feature. `full` enables both, plus Arrow and the bundled codecs; it does not enable `compat`.

```toml
[dependencies]
par1 = { path = "crates/par1", features = ["full"] }
arrow-array = "60.2"
arrow-schema = "60.2"
```

```rust
use std::fs::File;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use par1::arrow::writer::ParquetWriter;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
        ],
    )?;

    let file = File::create("example.parquet")?;
    let mut writer = ParquetWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}
```

## Single-Threaded Micro Benchmarks

`par1` against `parquet` `60.2.0` (arrow-rs) on synthetic `RecordBatch` data. Each ratio is `parquet`'s time over `par1`'s.

- Data: 4,194,304 rows per case, in memory.
- Settings: default `WriterProperties` (Data Page v1, dictionary and statistics enabled).
- Timing: one pinned core, the fastest of 7 runs that alternate between the two (`PAR1_BENCH_ROWS=4194304 PAR1_BEST=7`).
- Host: AWS EC2 `c6a.2xlarge` (AMD EPYC 7R13), Ubuntu 24.04 x86_64.
- Build: `rustc 1.100.0`, Cargo's default bench profile and `x86-64` target, glibc allocator.

### Writer

`parquet::arrow::ArrowWriter` and `par1::arrow::writer::ParquetWriter` each write one batch, as 4 row groups, into a pre-reserved `Vec<u8>`.

| Case | Description | `parquet` 60.2.0 | `par1` | Ratio |
|---|---|---:|---:|---:|
| `i64_random` | Non-null random `Int64` | 29.61 ms | 4.96 ms | 5.97x |
| `i64_random_null10` | Random `Int64`, 10% null | 49.96 ms | 5.58 ms | 8.95x |
| `i64_card100` | `Int64`, 100 distinct values | 29.98 ms | 10.49 ms | 2.86x |
| `i64_c64k_sparse` | Sparse `Int64`, 65,536 distinct values | 71.18 ms | 23.46 ms | 3.03x |
| `f64_random_null10` | Random `Float64`, 10% null | 53.76 ms | 5.73 ms | 9.38x |
| `primitive` | Multi-column nullable primitives | 461.34 ms | 32.36 ms | 14.26x |
| `bool_random` | Non-null random `Boolean` | 14.05 ms | 0.16 ms | 87.81x |
| `decimal128_random_null10` | Random `Decimal128`, 10% null | 152.05 ms | 15.01 ms | 10.13x |
| `str_c4k_l32` | `Utf8`, 4,096 distinct 32B strings | 129.32 ms | 45.66 ms | 2.83x |
| `str_uniq_l32` | `Utf8`, unique 32B strings | 87.57 ms | 29.11 ms | 3.01x |
| `strview_c4k_l8` | `Utf8View`, 4,096 distinct 8B inline strings | 115.11 ms | 32.54 ms | 3.54x |
| `strview_uniq_l32` | `Utf8View`, unique 32B strings | 91.76 ms | 36.79 ms | 2.49x |
| `list_i64` | `List<Int64>`, 10% null lists and elements | 280.08 ms | 69.05 ms | 4.06x |
| `struct_nullable` | Nullable `Struct<Int32, Int64, Float64>` | 249.30 ms | 27.67 ms | 9.01x |
| `map_str_i64` | `Map<Utf8, Int64>`, 10% null maps and values | 930.18 ms | 226.75 ms | 4.10x |

With compression:

| Case | Codec | `parquet` 60.2.0 | `par1` | Ratio |
|---|---|---:|---:|---:|
| `primitive` | Snappy | 498.94 ms | 56.11 ms | 8.89x |
| `primitive` | ZSTD (default) | 578.39 ms | 133.17 ms | 4.34x |
| `str_c4k_l32` | Snappy | 134.14 ms | 47.32 ms | 2.83x |
| `str_c4k_l32` | ZSTD (default) | 134.42 ms | 50.77 ms | 2.65x |
| `str_uniq_l32` | Snappy | 311.62 ms | 240.15 ms | 1.30x |
| `str_uniq_l32` | ZSTD (default) | 348.13 ms | 274.36 ms | 1.27x |

### Reader

`ParquetRecordBatchReader` and `par1::arrow::reader::ParquetReader` each read a file written by `parquet`'s writer, in batches of 8,192 rows, parsing the footer in every run. The last four cases are written with dictionaries disabled and the named encoding.

| Case | Description | `parquet` 60.2.0 | `par1` | Ratio |
|---|---|---:|---:|---:|
| `i64_random` | Non-null random `Int64` | 2.57 ms | 1.82 ms | 1.41x |
| `i64_random_null10` | Random `Int64`, 10% null | 12.54 ms | 4.13 ms | 3.04x |
| `i64_card100` | `Int64`, 100 distinct values | 7.11 ms | 2.14 ms | 3.32x |
| `i64_c64k_sparse` | Sparse `Int64`, 65,536 distinct values | 7.83 ms | 3.79 ms | 2.07x |
| `f64_random_null10` | Random `Float64`, 10% null | 12.64 ms | 4.22 ms | 3.00x |
| `primitive` | Multi-column nullable primitives | 64.20 ms | 25.39 ms | 2.53x |
| `bool_random` | Non-null random `Boolean` | 1.28 ms | 0.17 ms | 7.53x |
| `decimal128_random_null10` | Random `Decimal128`, 10% null | 27.07 ms | 9.49 ms | 2.85x |
| `str_c4k_l32` | `Utf8`, 4,096 distinct 32B strings | 29.20 ms | 7.25 ms | 4.03x |
| `str_uniq_l32` | `Utf8`, unique 32B strings | 23.77 ms | 12.58 ms | 1.89x |
| `strview_c4k_l8` | `Utf8View`, 4,096 distinct 8B inline strings | 6.18 ms | 3.65 ms | 1.69x |
| `strview_uniq_l32` | `Utf8View`, unique 32B strings | 15.32 ms | 15.33 ms | 1.00x |
| `list_i64` | `List<Int64>`, 10% null lists and elements | 116.95 ms | 44.88 ms | 2.61x |
| `struct_nullable` | Nullable `Struct<Int32, Int64, Float64>` | 44.86 ms | 21.72 ms | 2.07x |
| `map_str_i64` | `Map<Utf8, Int64>`, 10% null maps and values | 242.38 ms | 89.94 ms | 2.69x |
| `dbp_i64_sorted` | `DELTA_BINARY_PACKED` sorted `Int64` | 4.37 ms | 3.15 ms | 1.39x |
| `dlba_str_varlen` | `DELTA_LENGTH_BYTE_ARRAY` variable-length `Utf8` | 16.77 ms | 14.85 ms | 1.13x |
| `dba_str_urls_sorted` | `DELTA_BYTE_ARRAY` sorted URLs | 81.90 ms | 61.49 ms | 1.33x |
| `bss_f64_random` | `BYTE_STREAM_SPLIT` random `Float64` | 4.58 ms | 1.61 ms | 2.84x |

### Other Build Settings

The tables above use Cargo's defaults. Under other build settings, applied to both libraries, the geometric mean of the ratios over the 15 writer cases and the 19 reader cases is:

| Build | Writer | Reader |
|---|---:|---:|
| Default (tables above) | 6.11x | 2.26x |
| Fat LTO, `codegen-units=1`, mimalloc | 6.16x | 2.25x |
| `-C target-cpu=native` | 6.47x | 1.98x |

mimalloc is the distribution's 2.1.2, preloaded with `LD_PRELOAD`. `native` enables AVX2 and BMI2 on this host: `par1` already selects those paths at run time in a default build, so in the reader `parquet` gains more from the flag (1.18x) than `par1` does (1.03x).

### Running Benchmarks

```bash
# Criterion benchmarks
cargo bench -p par1-bench --bench writer
cargo bench -p par1-bench --bench reader
cargo bench -p par1-bench --bench compress
cargo bench -p par1-bench --bench encodings
cargo bench -p par1-bench --bench kernels
cargo bench -p par1-bench --bench fixed_dict

# Alternating best-of-N mode used for the tables above
PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 cargo bench -p par1-bench --bench writer
PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 cargo bench -p par1-bench --bench reader
PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 PAR1_BENCH_COMPRESSION=zstd cargo bench -p par1-bench --bench writer

# Other build settings
CARGO_PROFILE_BENCH_LTO=fat CARGO_PROFILE_BENCH_CODEGEN_UNITS=1 PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 cargo bench -p par1-bench --bench reader
RUSTFLAGS='-C target-cpu=native' PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 cargo bench -p par1-bench --bench reader
```

The `writer` and `reader` benchmarks accept the following environment variables:

- `PAR1_BENCH_ROWS`: rows per case (default `1048576`).
- `PAR1_BENCH_CASES`: comma-separated list of case names to run.
- `PAR1_BENCH_COMPRESSION`: `uncompressed` (default), `snappy`, `zstd`, `lz4_raw`, `lz4`, `gzip`, or `brotli`.
- `PAR1_BENCH_WRITER_VERSION`: `1` (default) or `2` (Data Page v2).
- `PAR1_BEST`: bypasses Criterion and runs `parquet` and `par1` alternately `N` times, reporting the fastest run of each.

`scripts/ec2-bench` provisions an on-demand x86_64 EC2 host in your AWS account (via SSM) and runs them pinned to one core: `./scripts/ec2-bench run -- 'taskset -c 0 env PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 cargo bench -p par1-bench --bench reader'`.

## License

Licensed under the Apache License, Version 2.0 ([LICENSE.txt](https://github.com/yshcz/par1/blob/main/LICENSE.txt)).
