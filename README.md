# par1

[![Crates.io](https://img.shields.io/crates/v/par1.svg)](https://crates.io/crates/par1)
[![Documentation](https://docs.rs/par1/badge.svg)](https://docs.rs/par1)
[![CI](https://github.com/yshcz/par1/actions/workflows/ci.yml/badge.svg)](https://github.com/yshcz/par1/actions/workflows/ci.yml)
[![Miri](https://github.com/yshcz/par1/actions/workflows/miri.yml/badge.svg)](https://github.com/yshcz/par1/actions/workflows/miri.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE.txt)
![MSRV](https://img.shields.io/badge/rustc-1.97+-blue.svg)

par1 is a standalone Apache Parquet implementation in Rust.

par1 is still in a very early stage and APIs may change, though it should cover most common Parquet workloads.

See the [API documentation](https://docs.rs/par1) for examples and the full API.

## Features

- **Format**
  - [x] Flat and nested columns
  - [x] Data Page v1 and v2
  - [x] Standalone Thrift metadata reader/writer
  - [x] Arrow-compatible native columnar representation (`IrBatch`), with a separate `par1-arrow` adapter crate
  - [x] Bidirectional type bridge with the `parquet` crate (separate `par1-compat` adapter crate)
  - [ ] Variant, Geometry/Geography
  - [ ] Parquet Modular Encryption
- **Encodings**
  - [x] `PLAIN`, `RLE_DICTIONARY`, `RLE`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `BYTE_STREAM_SPLIT`
  - [x] Uncompressed, Snappy, ZSTD, LZ4, LZ4_RAW, GZIP, Brotli
  - [x] Runtime SIMD dispatch (AVX2/BMI2 on x86_64, NEON on aarch64)
  - [ ] ALP floating-point encoding
- **Reader**
  - [x] Column projection (by name, path, or field ID)
  - [x] Row-group and page pruning via statistics, `ColumnIndex`/`OffsetIndex`, and Bloom filters
  - [x] Filter pushdown (equality, range, `IN`, `IS NULL`, `Contains`, `LIKE`, dictionary and raw `PLAIN` evaluation)
  - [x] Late materialization and selective decoding (filter-first evaluation, dead-tail skipping, sparse view compaction)
  - [x] Zero-copy `Utf8View`/`BinaryView` decoding, page buffer pooling, and tiled streaming decompression
  - [x] Byte-budgeted batching and I/O prefetching
  - [ ] Virtual columns (`row_number`, `row_group_index`)
- **Writer**
  - [x] Statistics, `ColumnIndex`/`OffsetIndex`, and Bloom filter generation
  - [x] Column-level encoding API for parallel row-group encoding
  - [x] Bulk nested level computation and vectorized encoding kernels
  - [ ] Content-defined chunking (CDC)
- **I/O**
  - [x] Runtime-agnostic I/O scheduling with range coalescing and splitting
  - [x] Built-in async reader and writer drivers
  - [x] `object_store` integration (separate `par1-object-store` adapter crate)

## Usage

par1 exposes 10 additive Cargo features, with none enabled by default; enable only what your build needs.

| Feature | Description |
|---|---|
| `reader` | par1 native Parquet reader |
| `writer` | par1 native Parquet writer |
| `codecs` | All bundled codecs (`snap`, `zstd`, `lz4`, `brotli`, `flate2-zlib-rs`) |
| `snap`, `zstd`, `lz4`, `brotli`, `flate2-zlib-rs`, `flate2-rust_backend` | Individual compression codecs |
| `full` | `reader` + `writer` + `codecs` |

Native (`IrBatch`):

```toml
[dependencies]
par1 = { version = "0.1.0", features = ["full"] }
```

Arrow (`RecordBatch`) — depend on `par1-arrow` directly (`full` enables `ipc`, `reader`, `writer`, and `codecs`). Pair either `par1` or `par1-arrow` with `par1-object-store` for remote storage:

```toml
[dependencies]
par1-arrow = { version = "0.1.0", features = ["full"] }
# Optional: object_store integration (works with either `par1` or `par1-arrow`)
# par1-object-store = { version = "0.1.0", features = ["full"] }
arrow-array = "60.2"
arrow-schema = "60.2"
```

### Writing

```rust
use std::fs::File;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use par1_arrow::writer::ParquetWriter;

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
    let mut writer = ParquetWriter::try_new(file, schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    Ok(())
}
```

### Reading

Read an entire file with defaults via `ParquetReader::open`, or configure projection and filter pushdown with `ReadOptions`:

```rust
use std::fs::File;

use par1_arrow::reader::{
    ColumnPred, ColumnTarget, Filter, OpenOptions, ParquetReader, Projection, ReadOptions,
    ScalarValue,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = File::open("example.parquet")?;
    let metadata = ParquetReader::open_metadata(&file, OpenOptions::default())?;
    let options = ReadOptions::new()
        .with_projection(Projection::Names(vec!["name".into()]))
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("id".into()),
            pred: ColumnPred::Gt(ScalarValue::Int64(1)),
            null_allowed: false,
        });
    let reader = ParquetReader::from_metadata(file, metadata, options)?;

    for batch in reader {
        let batch = batch?;
        println!("{} rows", batch.num_rows());
    }
    Ok(())
}
```

## Benchmarks

Single-threaded ClickBench benchmark comparing `ParquetReader` against `ParquetPushDecoder` (`parquet` 60.2.0).

| Query | `parquet` 60.2.0 | `par1` | Ratio |
|---|---:|---:|---:|
| `Q0_wide` | 377.99 ms | 259.55 ms | 1.46x |
| `Q0_narrow` | 63.07 ms | 45.89 ms | 1.37x |
| `Q1` | 1.42 ms | 0.37 ms | 3.84x |
| `Q10` | 6.33 ms | 2.86 ms | 2.21x |
| `Q11` | 7.71 ms | 3.49 ms | 2.21x |
| `Q12` | 13.40 ms | 10.71 ms | 1.25x |
| `Q13` | 16.69 ms | 12.88 ms | 1.30x |
| `Q14` | 15.79 ms | 11.92 ms | 1.32x |
| `Q19` | 3.59 ms | 0.48 ms | 7.56x |
| `Q20` | 83.17 ms | 42.77 ms | 1.94x |
| `Q21` | 96.86 ms | 41.11 ms | 2.36x |
| `Q22` | 126.11 ms | 46.95 ms | 2.69x |
| `Q23` | 278.46 ms | 140.27 ms | 1.99x |
| `Q24` | 18.72 ms | 14.56 ms | 1.29x |
| `Q27` | 58.36 ms | 44.31 ms | 1.32x |
| `Q28` | 56.43 ms | 45.70 ms | 1.23x |
| `Q30` | 19.39 ms | 12.52 ms | 1.55x |
| `Q36` | 13.39 ms | 10.70 ms | 1.25x |
| `Q37` | 5.88 ms | 2.12 ms | 2.77x |
| `Q38` | 12.12 ms | 5.86 ms | 2.07x |
| `Q39` | 22.07 ms | 17.40 ms | 1.27x |
| `Q40` | 6.86 ms | 1.92 ms | 3.57x |
| `Q41` | 5.94 ms | 1.77 ms | 3.36x |
| `Q42` | 4.70 ms | 1.68 ms | 2.80x |
| **Geomean (24 queries)** | **20.45 ms** | **10.28 ms** | **1.99x** |

- Dataset: ClickBench `hits_1.parquet` (1,000,000 rows, 105 columns, Snappy), read from an in-memory `Bytes` buffer with preloaded metadata, page indexes enabled, 8,192-row batches, and binary/string columns mapped to `Utf8View`.
- Queries: the 22 filter-and-projection queries from `arrow-rs`'s `arrow_reader_clickbench` (`Q1`, `Q10`–`Q14`, `Q19`–`Q24`, `Q27`–`Q28`, `Q30`, `Q36`–`Q42`), plus unfiltered wide (`Q0_wide`, 105 columns) and narrow (`Q0_narrow`) projections.
- Timing: one pinned core (`taskset -c 0`), fastest of 5 alternating runs (`PAR1_BEST=5`).
- Host: AWS EC2 `c6a.2xlarge` (AMD EPYC 7R13), Ubuntu 24.04 x86_64, default Cargo bench profile (`x86-64` target, glibc allocator).

### Running Benchmarks

```bash
# Fetch and verify hits_1.parquet
./scripts/fetch-bench-data clickbench

# Criterion mode
cargo bench -p par1-bench --bench clickbench

# Alternating best-of-N mode used for the table above
PAR1_BEST=5 cargo bench -p par1-bench --bench clickbench

# Filter to specific queries
PAR1_BEST=5 PAR1_BENCH_CASES=Q0_wide,Q23,Q30 cargo bench -p par1-bench --bench clickbench
```

`scripts/ec2-bench` provisions an on-demand x86_64 EC2 host in your AWS account (via SSM) and runs benchmarks pinned to one core:

```bash
./scripts/ec2-bench run -- 'taskset -c 0 env PAR1_BEST=5 cargo bench -p par1-bench --bench clickbench'
```

## License

Licensed under the Apache License, Version 2.0 ([LICENSE.txt](https://github.com/yshcz/par1/blob/main/LICENSE.txt)).
