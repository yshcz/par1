# par1

[![Crates.io](https://img.shields.io/crates/v/par1.svg)](https://crates.io/crates/par1)
[![Documentation](https://docs.rs/par1/badge.svg)](https://docs.rs/par1)
[![CI](https://github.com/yshcz/par1/actions/workflows/ci.yml/badge.svg)](https://github.com/yshcz/par1/actions/workflows/ci.yml)
[![Miri](https://github.com/yshcz/par1/actions/workflows/miri.yml/badge.svg)](https://github.com/yshcz/par1/actions/workflows/miri.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE.txt)
![MSRV](https://img.shields.io/badge/rustc-1.97+-blue.svg)

par1 is an alternative Apache Parquet implementation in Rust.

par1 is still in a very early stage and APIs may change, though it should cover most common Parquet workloads.

See the [API documentation](https://docs.rs/par1) for examples and the full API.

## Features

- **Format**
  - [x] Flat and nested columns
  - [x] Data Page v1 and v2
  - [x] Standalone Thrift metadata reader/writer
  - [x] Arrow-compatible native columnar representation (`IrBatch`) with optional `arrow-rs` adapters
  - [x] Bidirectional type bridge with the `parquet` crate (opt-in `compat` feature)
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
  - [ ] Built-in async reader driver
  - [ ] `object_store` integration

## Usage

par1 exposes 12 additive Cargo features, with none enabled by default. Start from an empty default set and enable only what you need.

| Feature | Description |
|---|---|
| `reader` | par1 native Parquet reader |
| `writer` | par1 native Parquet writer |
| `arrow` | Arrow interop |
| `compat` | `parquet` crate interop (writer only for now; implies `writer` + `arrow`) |
| `codecs` | All bundled codecs (`snap`, `zstd`, `lz4`, `brotli`, `flate2-zlib-rs`) |
| `snap`, `zstd`, `lz4`, `brotli`, `flate2-zlib-rs`, `flate2-rust_backend` | Individual compression codecs |
| `full` | `reader` + `writer` + `codecs` + `arrow` (excludes `compat`) |

Native (`IrBatch`):

```toml
[dependencies]
par1 = { version = "0.1.0", features = ["reader", "writer", "codecs"] }
```

Arrow (`RecordBatch`):

```toml
[dependencies]
par1 = { version = "0.1.0", features = ["full"] }
arrow-array = "60.2"
arrow-schema = "60.2"
```

### Writing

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

### Reading

Read an entire file with defaults via `ParquetReader::open`, or configure projection and filter pushdown with `FileDecoderBuilder`:

```rust
use std::fs::File;

use par1::arrow::reader::{
    ColumnPredicate, ColumnTarget, FileDecoderBuilder, Filter, OpenConfig, Projection,
    ReaderMetadata, ScalarValue,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = File::open("example.parquet")?;
    let metadata = ReaderMetadata::open(&file, OpenConfig::default())?;
    let reader = FileDecoderBuilder::new(metadata)
        .with_projection(Projection::Names(vec!["name".into()]))
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("id".into()),
            predicate: ColumnPredicate::Gt(ScalarValue::Int64(1)),
            null_allowed: false,
        })
        .build_reader(file)?;

    for batch in reader {
        let batch = batch?;
        println!("{} rows", batch.num_rows());
    }
    Ok(())
}
```

## Benchmarks

Single-threaded ClickBench benchmark comparing `ParquetReader` against `ParquetRecordBatchReader` (`parquet` 60.2.0).

| Query | `parquet` 60.2.0 | `par1` | Ratio |
|---|---:|---:|---:|
| `Q0_wide` | 396.56 ms | 264.73 ms | 1.50x |
| `Q0_narrow` | 63.60 ms | 45.64 ms | 1.39x |
| `Q1` | 1.34 ms | 0.36 ms | 3.72x |
| `Q10` | 5.76 ms | 2.85 ms | 2.02x |
| `Q11` | 7.13 ms | 3.48 ms | 2.04x |
| `Q12` | 22.33 ms | 10.72 ms | 2.08x |
| `Q13` | 24.98 ms | 12.87 ms | 1.94x |
| `Q14` | 23.83 ms | 11.92 ms | 2.00x |
| `Q19` | 3.43 ms | 0.47 ms | 7.25x |
| `Q20` | 120.73 ms | 42.54 ms | 2.84x |
| `Q21` | 87.26 ms | 41.13 ms | 2.12x |
| `Q22` | 136.94 ms | 47.32 ms | 2.89x |
| `Q23` | 305.15 ms | 141.46 ms | 2.16x |
| `Q24` | 28.00 ms | 14.66 ms | 1.91x |
| `Q27` | 106.45 ms | 44.66 ms | 2.38x |
| `Q28` | 102.00 ms | 45.94 ms | 2.22x |
| `Q30` | 19.78 ms | 12.59 ms | 1.57x |
| `Q36` | 23.70 ms | 10.82 ms | 2.19x |
| `Q37` | 7.74 ms | 2.15 ms | 3.61x |
| `Q38` | 12.33 ms | 5.92 ms | 2.08x |
| `Q39` | 21.69 ms | 17.32 ms | 1.25x |
| `Q40` | 6.28 ms | 1.95 ms | 3.22x |
| `Q41` | 6.78 ms | 1.78 ms | 3.80x |
| `Q42` | 5.43 ms | 1.73 ms | 3.14x |
| **Geomean (24 queries)** | **24.36 ms** | **10.32 ms** | **2.36x** |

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
