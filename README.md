# par1

An `arrow-rs`-compatible, alternative Apache Parquet implementation in Rust.

## Workspace Structure

```text
                      ┌──────────────────────────────────────────┐
                      │                   par1                   │  Top-level facade
                      └──────┬────────────────────────────┬──────┘
                             │                            │
                             │                (opt-in)    │
                             │      ┌─────────────────────▼──────────────────┐
                             │      │              par1-compat               │
                             │      │  `arrow-rs` `parquet` metadata/props   │
                             │      └───┬─────────────────┬──────────────────┘
                             │          │                 │
               ┌─────────────▼──────────▼──┐  ┌───────────▼─────────────┐
               │        par1-writer        │  │       par1-reader       │
               │   RecordBatch → Parquet   │  │   Parquet → RecordBatch │
               └────┬────────┬────────┬────┘  └────┬────────┬───────┬───┘
                    │        │        │            │        │       │
                    │        │   ┌────▼────────────▼────┐   │       │
                    │        │   │      par1-arrow      │   │       │
                    │        │   │ Arrow ↔ Parquet map  │   │       │
                    │        │   └──────────┬───────────┘   │       │
                    │        │              │               │       │
         ┌──────────▼──┐  ┌──▼──────────────▼──┐  ┌─────────▼───────▼──┐
         │ par1-kernel │  │    par1-format     │  │   par1-compress    │
         │             │  │                    │  │                    │
         │ Encoding,   │  │ Schema, metadata,  │  │ SegmentBuf and     │
         │ dict, stats │  │ Thrift R/W,        │  │ page compression   │
         │ & levels    │  │ file framing       │  │ codecs             │
         └─────────────┘  └────────────────────┘  └────────────────────┘
```

### Crates

- **`par1`** (`crates/par1`): Top-level facade re-exporting `format`, `kernel`, `compress`, `arrow`, `writer`, `reader`, and (with the opt-in `compat` feature) `compat` under a single set of feature flags.
- **`par1-format`** (`crates/par1-format`): Parquet wire format: native types (`types`, `schema`, `statistics`, `metadata`, `errors`), the Thrift Compact Protocol (`thrift`) with page header serialization and decoding (`page_header`), footer and page index serialization and decoding (`metadata`), Split Block Bloom Filters (`bloom_filter`), and file framing (`FileFramer`).
- **`par1-kernel`** (`crates/par1-kernel`): Bit-packing, RLE, PLAIN, delta, byte-stream-split, level, validity/compaction, dictionary interning, and byte statistics kernels (`bitpack`, `rle`, `plain`, `validity`, `stats`, `dict`, `delta`, `byte_stream_split`, `levels`, `spread`).
- **`par1-compress`** (`crates/par1-compress`): Page compression (`Compressor`), decompression (`Decompressor`), `SegmentBuf`, and optional codec crates (`snap`, `zstd`, `lz4_flex`, `flate2`, `brotli`).
- **`par1-arrow`** (`crates/par1-arrow`): Bidirectional Arrow ↔ Parquet schema conversion (`schema`), nested definition and repetition level computation (`Levels`), leaf splitting (`LeafColumn`), and dictionary/REE normalization.
- **`par1-writer`** (`crates/par1-writer`): Arrow `RecordBatch` to Parquet writer (`ParquetWriter`, `FileWriter`, `ColumnEncoder`, `EncodedChunk`).
- **`par1-reader`** (`crates/par1-reader`): Runtime-agnostic Parquet-to-Arrow decoder (`FileDecoder`, `RowGroupDecoder`, `IoScheduler`) and sync front end (`ParquetReader`, `FileDecoderBuilder`).
- **`par1-compat`** (`crates/par1-compat`, opt-in): The only crate that depends on `arrow-rs` `parquet`: conversions in both directions between its types and the native ones (metadata, schema, statistics, bloom filters, writer properties), and `ArrowWriter` / `FileWriter` wrappers with `parquet`'s types.
- **`par1-bench`** (`bench/`, `publish = false`): Writer, reader, compression, encoding, and dictionary benchmarks (`criterion`).

## Features

| Feature | Status | Details |
|---|---|---|
| Synchronous writer | Implemented | `ParquetWriter`, `FileWriter`, and `ColumnEncoder` (`Send` per-column encoding for caller-managed / `rayon` parallelism) |
| Parquet reader | Implemented | Runtime-agnostic `FileDecoder` / `RowGroupDecoder` / `IoScheduler` and sync `ParquetReader` / `FileDecoderBuilder` for flat and nested columns, projection, offset/limit, Arrow dictionary output, all encodings except `ALP`, all six codecs, and optional CRC verification |
| Filtering & pruning | Planned | Row filters, statistics / Page Index / Bloom Filter pruning, and `RowSelection` |
| Arrow types | Implemented | Primitives, decimals (`Decimal32`–`Decimal256`), temporal, strings/binaries/views, `Dictionary`, `RunEndEncoded`, and nested (`Struct`, `List*`, `FixedSizeList`, `Map`) |
| Data pages and encodings | Implemented | Data Page v1 & v2; `PLAIN`, `RLE_DICTIONARY`, `RLE`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `BYTE_STREAM_SPLIT`; optional page CRC-32 |
| Compression | Implemented | `UNCOMPRESSED`, `SNAPPY`, `ZSTD`, `LZ4_RAW`, `LZ4`, `GZIP`, `BROTLI` |
| Metadata and indexes | Implemented | Column/page statistics, Column & Offset Index, Split Block Bloom Filters, embedded Arrow schema |
| Standalone Thrift metadata | Implemented | Native Thrift Compact Protocol (`par1-format`): reading and writing of `FileMetaData`, `PageHeader`, `PageIndex`, and `BloomFilterHeader` |
| Async I/O | Planned | Runtime-agnostic opt-in `async` feature for asynchronous reading and writing |
| Modular encryption | Planned | Parquet Modular Encryption (PME) for footers, pages, and column chunks |
| Upstream `parquet` compat | Partial | Opt-in conversions in both directions for `ParquetMetaData` (with statistics and `PageIndex`), `SchemaDescriptor`, and `WriterProperties`, and `ArrowWriter` / `FileWriter` with `parquet`'s types (`par1-compat`, or the `compat` feature of `par1`). `RowSelection` conversion is planned with the reader |

## Usage

```toml
[dependencies]
par1 = { path = "crates/par1" }
arrow-array = "60.2"
arrow-schema = "60.2"
```

```rust
use std::fs::File;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use par1::ParquetWriter;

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

## Benchmarks

Measured on AWS EC2 `c6a.2xlarge` (AMD EPYC 7R13, 8 vCPU, 16 GiB RAM, Ubuntu 24.04 x86_64, glibc 2.39) with `rustc 1.100.0` (default `x86-64` target, single-core pinned via `taskset -c 0`), comparing `parquet` `60.2.0` (`parquet::arrow::ArrowWriter`) and `par1` (`par1::ParquetWriter`) single-threaded on synthetic `RecordBatch` inputs of 4,194,304 rows per case (4 row groups), using default `WriterProperties` (Data Page v1, dictionary and statistics enabled) into a pre-reserved in-memory `Vec<u8>`. Timings are alternating best-of-7 runs (`PAR1_BENCH_ROWS=4194304 PAR1_BEST=7`).

### Uncompressed (4,194,304 rows)

| Case | Description | `parquet` 60.2.0 | `par1` | Ratio |
|---|---|---:|---:|---:|
| `i64_random` | Non-null random `Int64` | 29.78 ms | 5.63 ms | 5.29x |
| `i64_random_null10` | Random `Int64`, 10% null | 49.35 ms | 7.00 ms | 7.05x |
| `i64_card100` | `Int64`, 100 distinct values | 30.00 ms | 37.73 ms | 0.80x |
| `i64_c64k_sparse` | Sparse `Int64`, 65,536 distinct values | 71.24 ms | 48.39 ms | 1.47x |
| `f64_random_null10` | Random `Float64`, 10% null | 53.71 ms | 7.89 ms | 6.81x |
| `primitive` | Multi-column nullable primitives | 455.63 ms | 41.62 ms | 10.95x |
| `bool_random` | Non-null random `Boolean` | 13.76 ms | 0.16 ms | 86.22x |
| `decimal128_random_null10` | Random `Decimal128`, 10% null | 149.34 ms | 15.81 ms | 9.44x |
| `str_c4k_l32` | `Utf8`, 4,096 distinct 32B strings | 130.70 ms | 64.22 ms | 2.04x |
| `str_uniq_l32` | `Utf8`, unique 32B strings | 85.49 ms | 31.33 ms | 2.73x |
| `strview_c4k_l8` | `Utf8View`, 4,096 distinct 8B inline strings | 114.16 ms | 57.70 ms | 1.98x |
| `strview_uniq_l32` | `Utf8View`, unique 32B strings | 91.62 ms | 41.79 ms | 2.19x |
| `list_i64` | `List<Int64>`, 10% null lists and elements | 288.38 ms | 74.20 ms | 3.89x |
| `struct_nullable` | Nullable `Struct<Int32, Int64, Float64>` | 253.84 ms | 47.21 ms | 5.38x |
| `map_str_i64` | `Map<Utf8, Int64>`, 10% null maps and values | 968.44 ms | 299.52 ms | 3.23x |

### Compressed (4,194,304 rows)

| Case | Codec | `parquet` 60.2.0 | `par1` | Ratio |
|---|---|---:|---:|---:|
| `primitive` | Snappy | 502.12 ms | 67.58 ms | 7.43x |
| `primitive` | ZSTD (default) | 577.22 ms | 142.82 ms | 4.04x |
| `str_c4k_l32` | Snappy | 133.93 ms | 65.46 ms | 2.05x |
| `str_c4k_l32` | ZSTD (default) | 135.73 ms | 69.26 ms | 1.96x |
| `str_uniq_l32` | Snappy | 306.37 ms | 238.85 ms | 1.28x |
| `str_uniq_l32` | ZSTD (default) | 351.04 ms | 279.33 ms | 1.26x |

### Running Benchmarks

```bash
# Criterion benchmarks
cargo bench -p par1-bench --bench writer
cargo bench -p par1-bench --bench compress
cargo bench -p par1-bench --bench encodings
cargo bench -p par1-bench --bench kernels
cargo bench -p par1-bench --bench fixed_dict

# Alternating best-of-N mode used for the tables above
PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 cargo bench -p par1-bench --bench writer
PAR1_BENCH_ROWS=4194304 PAR1_BEST=7 PAR1_BENCH_COMPRESSION=zstd cargo bench -p par1-bench --bench writer
```

The `writer` benchmark accepts the following environment variables:

- `PAR1_BENCH_ROWS`: rows per case (default `1048576`).
- `PAR1_BENCH_CASES`: comma-separated list of case names to run.
- `PAR1_BENCH_COMPRESSION`: `uncompressed` (default), `snappy`, `zstd`, `lz4_raw`, `lz4`, `gzip`, or `brotli`.
- `PAR1_BENCH_WRITER_VERSION`: `1` (default) or `2` (Data Page v2).
- `PAR1_BEST`: bypasses Criterion and runs `parquet` and `par1` alternately `N` times, reporting the fastest run of each.

## License

Licensed under the Apache License, Version 2.0 ([LICENSE.txt](LICENSE.txt)).
