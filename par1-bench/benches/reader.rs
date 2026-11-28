//! Reads one file per case with `parquet`'s
//! `ParquetRecordBatchReader` (`<case>/old`) and `par1::ArrowReader`
//! (`<case>/new`), the mirror of the `writer` benchmark: the same cases,
//! data and environment variables.
//!
//! Each case's batch is written once, in memory, by `parquet`'s
//! `ArrowWriter` with the properties of `PAR1_BENCH_COMPRESSION`,
//! `PAR1_BENCH_WRITER_VERSION` and `PAR1_BENCH_BLOOM` (see the writer
//! benchmark). Each run then opens that file from the same `Bytes` (the
//! footer is parsed in each run) and reads every batch, of 8192 rows for
//! both readers. Before a case is measured, outside the timed runs, both
//! readers read it once and must return the same number of rows; a case
//! the new reader cannot read yet (a nested column, an encoding not built
//! yet) prints `skip <case> <reason>` and is not measured.
//!
//! `PAR1_BENCH_ROWS` sets the number of rows (default 1,048,576),
//! `PAR1_BENCH_CASES` a comma-separated list of the cases to run.
//! `PAR1_BEST=<reps>` replaces criterion with alternating best-of-`reps`
//! timings, one line per case in the writer benchmark's format;
//! `PAR1_BEST_READERS=new` times only the new reader, for comparing builds.

mod common;

use std::hint::black_box;

use arrow_array::RecordBatch;
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group};
use par1::{ArrowReader, OpenConfig, ParquetError, ReadBuilder, ReaderMetadata};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::properties::WriterProperties as OldProperties;

use common::{MakeBatch, cases, props, rows, selected};

/// The rows per batch of both readers.
const BATCH_SIZE: usize = 8192;

/// `batch` written by `parquet`'s writer with `props`.
fn write(batch: &RecordBatch, props: &OldProperties) -> Bytes {
    let mut out = Vec::with_capacity(batch.get_array_memory_size() + (1 << 20));
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props.clone()))
            .unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// Reads every batch of `file` with `parquet`'s reader; the rows read.
fn read_old(file: &Bytes) -> usize {
    let reader = ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .with_batch_size(BATCH_SIZE)
        .build()
        .unwrap();
    let mut rows = 0;
    for batch in reader {
        rows += black_box(batch.unwrap()).num_rows();
    }
    rows
}

/// The new reader of `file`.
fn new_reader(file: &Bytes) -> Result<ArrowReader<Bytes>, ParquetError> {
    let metadata = ReaderMetadata::open(file, OpenConfig::default())?;
    ReadBuilder::new(metadata)
        .with_batch_size(BATCH_SIZE)
        .build_reader(file.clone())
}

/// Reads every batch of `file` with the new reader; the rows read.
fn read_new(file: &Bytes) -> Result<usize, ParquetError> {
    let mut rows = 0;
    for batch in new_reader(file)? {
        rows += black_box(batch?).num_rows();
    }
    Ok(rows)
}

/// The file of a case, written once from `make`, and the reason it is
/// skipped if the new reader cannot read it. Checks that both readers
/// return the same number of rows.
fn prepare(name: &str, make: &MakeBatch, props: &OldProperties) -> (Bytes, Option<String>) {
    let file = write(&make(), props);
    let skip = match read_new(&file) {
        Ok(new_rows) => {
            let old_rows = read_old(&file);
            assert_eq!(new_rows, old_rows, "{name}: rows read by new and old");
            None
        }
        Err(ParquetError::NYI(reason)) => Some(reason),
        Err(e) => panic!("{name}: {e}"),
    };
    (file, skip)
}

fn bench(c: &mut Criterion) {
    let rows = rows();
    let (old_props, _) = props();
    for (name, make) in cases(rows) {
        if !selected(name) {
            continue;
        }
        let (file, skip) = prepare(name, &make, &old_props);
        if let Some(reason) = skip {
            println!("skip {name} {reason}");
            continue;
        }
        println!("size {name} bytes={}", file.len());

        let mut group = c.benchmark_group(name);
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("old", |b| b.iter(|| read_old(&file)));
        group.bench_function("new", |b| b.iter(|| read_new(&file).unwrap()));
        group.finish();
    }
}

/// Times both readers on each selected case alternately, `reps` times, and
/// prints the fastest run of each in milliseconds.
fn best_of(reps: usize) {
    let old = std::env::var("PAR1_BEST_READERS").map_or(true, |r| r.contains("old"));
    let (old_props, _) = props();

    for (name, make) in cases(rows()) {
        if !selected(name) {
            continue;
        }
        let (file, skip) = prepare(name, &make, &old_props);
        if let Some(reason) = skip {
            println!("skip {name:<24} {reason}");
            continue;
        }

        let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
        for _ in 0..reps {
            if old {
                let t = std::time::Instant::now();
                read_old(&file);
                t_old = t_old.min(t.elapsed().as_secs_f64());
            }

            let t = std::time::Instant::now();
            read_new(&file).unwrap();
            t_new = t_new.min(t.elapsed().as_secs_f64());
        }

        let ms = |t: f64| if t == f64::MAX { f64::NAN } else { t * 1e3 };

        println!(
            "best {name:<24} old {:8.2} new {:8.2} old/new {:5.2} bytes {}",
            ms(t_old),
            ms(t_new),
            t_old / t_new,
            file.len()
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
