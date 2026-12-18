//! Writes one `RecordBatch` per case with `parquet::arrow::ArrowWriter`
//! (`<case>/old`) and `par1_arrow::writer::ParquetWriter` (`<case>/new`), with
//! default `WriterProperties` (see below), into a pre-reserved `Vec<u8>`.
//! Each writer is given its own crate's `WriterProperties`, built once from
//! the same settings; the files differ in `created_by` (`parquet-rs version
//! ..` against `par1 version ..`).
//!
//! Nested cases (`list_*`, `struct_*`, `map_*`) have 1,048,576 top-level
//! rows too. Cases the new writer cannot write yet only have `old`. Before measuring a
//! case, prints `size <case> old=<bytes> new=<bytes>`: the file size from
//! each writer. Set `PAR1_BENCH_ROWS` to change the number of rows (default
//! 1,048,576), and `PAR1_BENCH_CASES` to a comma-separated list of case names
//! to build and run only those. `PAR1_BEST=<reps>` replaces criterion with
//! alternating best-of-`reps` timings (see `best_of`).
//!
//! `PAR1_BENCH_COMPRESSION` (`snappy`, `zstd`, `lz4_raw`, `lz4`, `gzip` or
//! `brotli`, each at its default level; unset or `uncompressed` for none)
//! and `PAR1_BENCH_WRITER_VERSION` (`1`, the default, or `2` for Data Page v2)
//! set both writers' properties, so that the same cases can be run under
//! each setting into separate `CRITERION_HOME`s. `PAR1_BENCH_BLOOM=1` enables
//! bloom filters on every column, with the default `fpp` and `ndv`.

mod common;

use std::hint::black_box;

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use criterion::{Criterion, Throughput, criterion_group};
use par1::{ParquetError, ParquetErrorKind};
use par1_arrow::schema::arrow_to_parquet_schema;
use par1_arrow::writer::{ColumnOptions, DataPageVersion, Encoding, ParquetWriter, WriteOptions};
use par1_format::types::PhysicalType;
use parquet::file::properties::WriterProperties as OldProperties;

use common::{cases, props, rows, selected};

fn write_old(batch: &RecordBatch, props: &OldProperties, out: &mut Vec<u8>) {
    out.clear();
    let props = Some(props.clone());
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut *out, batch.schema(), props).unwrap();
    writer.write(batch).unwrap();
    black_box(writer.close().unwrap());
}

/// Matches `parquet`'s `PARQUET_2_0` fallback encoding defaults per leaf column
/// via public [`WriteOptions`] so V2 timings stay apples-to-apples.
fn options_for_schema(base: &WriteOptions, schema: &Schema) -> WriteOptions {
    if base.data_page_version() != DataPageVersion::V2 {
        return base.clone();
    }
    let Ok(parquet_schema) = arrow_to_parquet_schema(schema, base.coerce_types(), None) else {
        return base.clone();
    };
    let mut opts = base.clone();
    for col in parquet_schema.columns() {
        let encoding = match col.physical_type() {
            PhysicalType::BOOLEAN => Some(Encoding::RLE),
            PhysicalType::INT32 | PhysicalType::INT64 => Some(Encoding::DELTA_BINARY_PACKED),
            PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY => {
                Some(Encoding::DELTA_BYTE_ARRAY)
            }
            _ => None,
        };
        if let Some(encoding) = encoding {
            opts = opts.with_column(
                col.path().clone(),
                ColumnOptions::new().with_encoding(encoding),
            );
        }
    }
    opts
}

fn write_new(
    batch: &RecordBatch,
    props: &WriteOptions,
    out: &mut Vec<u8>,
) -> Result<(), ParquetError> {
    out.clear();
    let mut writer = ParquetWriter::try_new_with(&mut *out, batch.schema(), props.clone())?;
    writer.write(batch)?;
    black_box(writer.finish()?);
    Ok(())
}

fn bench(c: &mut Criterion) {
    let rows = rows();
    let (old_props, props) = props();

    for (name, make) in cases(rows) {
        if !selected(name) {
            continue;
        }

        let batch = make();
        let props = options_for_schema(&props, &batch.schema());
        let mut out = Vec::with_capacity(batch.get_array_memory_size() * 2 + (1 << 20));
        write_old(&batch, &old_props, &mut out);
        let old_size = out.len();
        let new_supported = match write_new(&batch, &props, &mut out) {
            Ok(()) => true,
            Err(e) if matches!(e.kind(), ParquetErrorKind::NYI(_)) => false,
            Err(e) => panic!("{name}: {e}"),
        };

        if new_supported {
            println!("size {name} old={old_size} new={}", out.len());
        } else {
            println!("size {name} old={old_size} new=NYI");
        }

        let mut group = c.benchmark_group(name);
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("old", |b| {
            b.iter(|| write_old(&batch, &old_props, &mut out));
        });

        if new_supported {
            group.bench_function("new", |b| {
                b.iter(|| write_new(&batch, &props, &mut out).unwrap());
            });
        }

        group.finish();
    }
}

/// Times both writers on each selected case alternately, `reps` times, and
/// prints the fastest run of each in milliseconds: on a busy machine this is
/// steadier than criterion's means. `PAR1_BEST_WRITERS=new` times only the new
/// writer, for comparing builds.
fn best_of(reps: usize) {
    let rows = rows();
    let (old_props, props) = props();
    let old = std::env::var("PAR1_BEST_WRITERS").map_or(true, |w| w.contains("old"));

    for (name, make) in cases(rows) {
        if !selected(name) {
            continue;
        }

        let batch = make();
        let props = options_for_schema(&props, &batch.schema());
        let mut out = Vec::with_capacity(batch.get_array_memory_size() * 2 + (1 << 20));

        if write_new(&batch, &props, &mut out).is_err() {
            continue;
        }

        let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);

        for _ in 0..reps {
            if old {
                let t = std::time::Instant::now();
                write_old(&batch, &old_props, &mut out);
                t_old = t_old.min(t.elapsed().as_secs_f64());
            }

            let t = std::time::Instant::now();
            write_new(&batch, &props, &mut out).unwrap();
            t_new = t_new.min(t.elapsed().as_secs_f64());
        }

        let ms = |t: f64| if t == f64::MAX { f64::NAN } else { t * 1e3 };

        println!(
            "best {name:<24} old {:8.2} new {:8.2} old/new {:5.2} bytes {}",
            ms(t_old),
            ms(t_new),
            t_old / t_new,
            out.len()
        );
    }
}

criterion_group!(benches, bench);

fn main() {
    if let Some(reps) = std::env::var("PAR1_BEST").ok().and_then(|v| v.parse().ok()) {
        best_of(reps);
        return;
    }

    benches();
    Criterion::default().configure_from_args().final_summary();
}
