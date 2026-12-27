# par1

[![Crates.io](https://img.shields.io/crates/v/par1.svg)](https://crates.io/crates/par1)
[![Documentation](https://docs.rs/par1/badge.svg)](https://docs.rs/par1)
[![CI](https://github.com/yshcz/par1/actions/workflows/ci.yml/badge.svg)](https://github.com/yshcz/par1/actions/workflows/ci.yml)
[![Miri](https://github.com/yshcz/par1/actions/workflows/miri.yml/badge.svg)](https://github.com/yshcz/par1/actions/workflows/miri.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE.txt)
![MSRV](https://img.shields.io/badge/rustc-1.88+-blue.svg)

par1 is a standalone Apache Parquet implementation in Rust. It aims for high throughput and a small dependency footprint.

The project is in early development. Public APIs may change.

## Features

### Typed Rust rows

- [x] Derive-based reading and writing for plain Rust structs
- [x] Zero-copy borrowed views and type-checked pushdown filters
- [x] Optional date/time and UUID mappings

### Reader

- [x] Column projection and pruning via statistics, page indexes, and Bloom filters
- [x] Filter pushdown with late materialization
- [x] Zero-copy string/binary views and byte-budgeted batching
- [x] Row selection and exclusion by range, index, or mask
- [x] Virtual columns for original row numbers and row group indices

### Writer

- [x] Sequential and column-parallel encoding with per-column options
- [x] Statistics, page indexes, Bloom filters, and optional page checksums
- [ ] Content-defined chunking (CDC)

### Apache Arrow interoperability

- [x] Read and write `arrow-rs` record batches directly via `par1-arrow`
- [x] Zero-copy conversion from native columnar batches to Arrow arrays
- [x] Embedded Arrow schema support (`ARROW:schema`)
- [x] No Arrow dependency in the native reader or writer

### I/O

- [x] Runtime-agnostic I/O scheduling (coalescing, splitting, prefetching)
- [x] Sync, async, and `object_store` drivers

### Format and encodings

- [x] Plain, dictionary, RLE, delta, and byte-stream-split encodings
- [x] Snappy, ZSTD, LZ4, GZIP, and Brotli compression
- [x] Runtime SIMD dispatch (AVX2/BMI2 on x86_64, NEON on aarch64)
- [x] Geometry and Geography logical types, geospatial statistics, and bounding-box pruning
- [ ] ALP floating-point encoding
- [ ] Variant
- [ ] Parquet Modular Encryption

## Quick start

The examples below use `full`, which enables reading, writing, derive macros, and the bundled compression codecs.

```toml
[dependencies]
par1 = { version = "0.2.0", features = ["full"] }
```

For a smaller build, choose individual [feature flags](https://docs.rs/par1#feature-flags). The [par1-arrow](https://docs.rs/par1-arrow) and [par1-object-store](https://docs.rs/par1-object-store) crates provide Arrow and `object_store` integration.

### Write a file

Derive `ParquetRow` for each struct in the schema. This example writes three events to `events.parquet` in the current directory. It overwrites any existing file at that path. For streaming writes, use `RowWriter`.

```rust
use std::collections::BTreeMap;

use par1::ParquetRow;

#[derive(Debug, ParquetRow)]
struct Request {
    city: String,
    headers: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, ParquetRow)]
struct Event {
    id: i64,
    user: Option<String>,
    request: Request,
}

fn main() -> par1::Result<()> {
    let events = vec![
        Event {
            id: 1,
            user: Some("alice".into()),
            request: Request {
                city: "Seoul".into(),
                headers: BTreeMap::from([("accept".into(), vec!["application/json".into()])]),
            },
        },
        Event {
            id: 2,
            user: Some("bob".into()),
            request: Request {
                city: "Tokyo".into(),
                headers: BTreeMap::from([("accept".into(), vec!["text/html".into()])]),
            },
        },
        Event {
            id: 3,
            user: None,
            request: Request {
                city: "Seoul".into(),
                headers: BTreeMap::from([(
                    "accept".into(),
                    vec!["application/json".into(), "*/*".into()],
                )]),
            },
        },
    ];

    par1::write_file("events.parquet", &events)?;
    Ok(())
}
```

### Read selected rows

To read every field into owned values, use `par1::read_file::<Event>("events.parquet")?` with the `Event` type above.

This second example reads the same file and leaves out `user`. It prints only event 3, the one with an ID greater than 1 and a city of Seoul. The strings in `EventView` borrow from the decoded batch and stay valid while iterating that batch.

```rust
use std::collections::BTreeMap;
use std::fs::File;

use par1::{ParquetRead, ParquetRowView, ScanOptions};

#[derive(Debug, ParquetRead)]
struct RequestView<'a> {
    city: &'a str,
    headers: BTreeMap<&'a str, Vec<&'a str>>,
}

#[derive(Debug, ParquetRead)]
struct EventView<'a> {
    id: i64,
    request: RequestView<'a>,
}

fn main() -> par1::Result<()> {
    let c = EventView::cols();
    let options = ScanOptions::new()
        .with_filter(c.id.gt(1))
        .with_filter(c.request.city.eq("Seoul"));

    let mut reader = EventView::reader_with(File::open("events.parquet")?, options)?;
    while let Some(batch) = reader.next_batch()? {
        for row in batch {
            let row = row?;
            println!(
                "id={} city={} headers={:?}",
                row.id, row.request.city, row.request.headers
            );
        }
    }
    Ok(())
}
```

### Keep the original row numbers

Use `ParquetReader` to include each event's position in the file. In the three-row file above, excluding row `1` leaves rows `0` and `2`. Skipping the first remaining row returns the event with `id = 3` and `source_row = 2`.

```rust
use std::fs::File;
use par1::{Columns, ParquetReader, Rows, ScanOptions, VirtualColumn};

fn main() -> par1::Result<()> {
    let options = ScanOptions::new()
        .with_columns(Columns::names(["id"]))
        .with_rows(Rows::exclude_indices([1]))
        .with_offset(1)
        .with_virtual_column(VirtualColumn::row_number("source_row"));

    let mut reader = ParquetReader::open_with(File::open("events.parquet")?, options)?;
    let batch = reader.next().unwrap()?;
    let positions = batch.column(1).unwrap().as_scalar_slice::<i64>().unwrap();
    assert_eq!(positions, &[2]);
    Ok(())
}
```

To filter by position without adding a column to the result, use `.with_filter(par1::row_number().eq(2i64))` on a fresh scan.

## Benchmarks

The table compares single-threaded reads with par1's `ParquetReader` and `parquet` 60.2.0's `ParquetPushDecoder`. The ratio is the `parquet` time divided by the par1 time.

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

### Running benchmarks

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
