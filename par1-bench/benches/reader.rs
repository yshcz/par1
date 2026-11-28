//! Reads one file per case with `parquet`'s
//! `ParquetRecordBatchReader` (`<case>/old`) and `par1::ArrowReader`
//! (`<case>/new`), the mirror of the `writer` benchmark: the same cases,
//! data and environment variables, plus the cases of `common/encoded.rs`
//! (DELTA and BYTE_STREAM_SPLIT pages, which `parquet`'s writer writes only
//! when told to).
//!
//! Each case's batch is written once, in memory, by `parquet`'s
//! `ArrowWriter` with the properties of `PAR1_BENCH_COMPRESSION`,
//! `PAR1_BENCH_WRITER_VERSION` and `PAR1_BENCH_BLOOM` (see the writer
//! benchmark). Each run then opens that file from the same `Bytes` (the
//! footer is parsed in each run) and reads every batch, of 8192 rows for
//! both readers. Before a case is measured, outside the timed runs, both
//! readers read it once and must return the same number of rows. A reader
//! that fails or panics on a case does not end the run: the case is timed
//! with the other reader alone and printed as `only <case> <reader> <ms>
//! <other> failed bytes <n> (<reason>)`; a case both readers fail, or on
//! which they disagree about the rows, prints `skip <case> <reason>`.
//!
//! `PAR1_BENCH_ROWS` sets the number of rows (default 1,048,576),
//! `PAR1_BENCH_CASES` a comma-separated list of the cases to run.
//! `PAR1_BEST=<reps>` replaces criterion with alternating best-of-`reps`
//! timings, one line per case in the writer benchmark's format;
//! `PAR1_BEST_READERS=new` times only the new reader, for comparing builds.

mod common;
#[path = "common/encoded.rs"]
mod encoded;

use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};

use arrow_array::RecordBatch;
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group};
use par1::{ArrowReader, OpenConfig, ReadBuilder, ReaderMetadata};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Encoding;
use parquet::file::properties::WriterProperties as OldProperties;

use common::{MakeBatch, cases, props, rows, selected};
use encoded::encoded_cases;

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
fn new_reader(file: &Bytes) -> Result<ArrowReader<Bytes>, par1::ParquetError> {
    let metadata = ReaderMetadata::open(file, OpenConfig::default())?;
    ReadBuilder::new(metadata)
        .with_batch_size(BATCH_SIZE)
        .build_reader(file.clone())
}

/// Reads every batch of `file` with the new reader; the rows read.
fn read_new(file: &Bytes) -> usize {
    let mut rows = 0;
    for batch in new_reader(file).unwrap() {
        rows += black_box(batch.unwrap()).num_rows();
    }
    rows
}

/// The rows `read` returns from `file`, or why it failed or panicked.
fn attempt(read: fn(&Bytes) -> usize, file: &Bytes) -> Result<usize, String> {
    catch_unwind(AssertUnwindSafe(|| read(file))).map_err(|panic| {
        panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .unwrap_or_else(|| "panicked".to_owned())
            .replace('\n', " ")
    })
}

/// A case's file and which readers can read it.
struct Prepared {
    file: Bytes,
    /// Whether the old reader read the file.
    old: bool,
    /// Whether the new reader read the file.
    new: bool,
    /// Why the one reader that could not read the file failed.
    failure: String,
}

/// The file of a case, written once from `make` with `props` (and
/// `encoding`, with dictionaries disabled, if set), read once by each
/// reader. `None` after printing a `skip` line if neither reader can be
/// timed on it.
fn prepare(
    name: &str,
    make: &MakeBatch,
    props: &OldProperties,
    encoding: Option<Encoding>,
) -> Option<Prepared> {
    let props = match encoding {
        None => props.clone(),
        Some(encoding) => props
            .clone()
            .into_builder()
            .set_dictionary_enabled(false)
            .set_encoding(encoding)
            .build(),
    };

    let file = write(&make(), &props);
    if let Some(encoding) = encoding {
        let metadata = ParquetRecordBatchReaderBuilder::try_new(file.clone())
            .unwrap()
            .metadata()
            .clone();
        let chunk = metadata.row_group(0).column(0);
        assert!(
            chunk.encodings().any(|e| e == encoding),
            "{name}: written without {encoding}"
        );
    }

    let (old, new, failure) = match (attempt(read_old, &file), attempt(read_new, &file)) {
        (Ok(old_rows), Ok(new_rows)) if old_rows == new_rows => (true, true, String::new()),
        (Ok(old_rows), Ok(new_rows)) => {
            println!("skip {name:<24} rows read: old {old_rows} new {new_rows}");
            return None;
        }
        (Err(old), Err(new)) => {
            println!("skip {name:<24} old failed ({old}); new failed ({new})");
            return None;
        }
        (Ok(_), Err(reason)) => (true, false, reason),
        (Err(reason), Ok(_)) => (false, true, reason),
    };

    Some(Prepared {
        file,
        old,
        new,
        failure,
    })
}

/// Every selected case: the common ones, then the encoded ones.
fn all_cases(rows: usize) -> Vec<(&'static str, MakeBatch, Option<Encoding>)> {
    cases(rows)
        .into_iter()
        .map(|(name, make)| (name, make, None))
        .chain(
            encoded_cases(rows)
                .into_iter()
                .map(|(name, make, encoding)| (name, make, Some(encoding))),
        )
        .filter(|(name, _, _)| selected(name))
        .collect()
}

fn bench(c: &mut Criterion) {
    let rows = rows();
    let (old_props, _) = props();
    for (name, make, encoding) in all_cases(rows) {
        let Some(case) = prepare(name, &make, &old_props, encoding) else {
            continue;
        };
        println!("size {name} bytes={}", case.file.len());

        let file = &case.file;
        let mut group = c.benchmark_group(name);
        group.throughput(Throughput::Elements(rows as u64));
        if case.old {
            group.bench_function("old", |b| b.iter(|| read_old(file)));
        }
        if case.new {
            group.bench_function("new", |b| b.iter(|| read_new(file)));
        }
        group.finish();
    }
}

/// Times both readers on each selected case alternately, `reps` times, and
/// prints the fastest run of each in milliseconds.
fn best_of(reps: usize) {
    let old_wanted = std::env::var("PAR1_BEST_READERS").map_or(true, |r| r.contains("old"));
    let (old_props, _) = props();

    for (name, make, encoding) in all_cases(rows()) {
        let Some(case) = prepare(name, &make, &old_props, encoding) else {
            continue;
        };
        let file = &case.file;
        let time_old = case.old && old_wanted;

        let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
        for _ in 0..reps {
            if time_old {
                let t = std::time::Instant::now();
                read_old(file);
                t_old = t_old.min(t.elapsed().as_secs_f64());
            }

            if case.new {
                let t = std::time::Instant::now();
                read_new(file);
                t_new = t_new.min(t.elapsed().as_secs_f64());
            }
        }

        let ms = |t: f64| if t == f64::MAX { f64::NAN } else { t * 1e3 };
        let bytes = file.len();
        match (case.old, case.new) {
            (true, true) => println!(
                "best {name:<24} old {:8.2} new {:8.2} old/new {:5.2} bytes {bytes}",
                ms(t_old),
                ms(t_new),
                t_old / t_new,
            ),
            (false, _) => println!(
                "only {name:<24} new {:8.2} old failed bytes {bytes} ({})",
                ms(t_new),
                case.failure
            ),
            (_, false) => println!(
                "only {name:<24} old {:8.2} new failed bytes {bytes} ({})",
                ms(t_old),
                case.failure
            ),
        }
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
