//! One case written with both writers: the data read back in full and
//! through offset-index row selections, the invariants of the new file, and
//! the chunk summaries of both.

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use par1_arrow::writer::{ParquetWriter, WriteOptions};
use parquet::arrow::arrow_reader::{
    ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection, RowSelector,
};
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::PageIndexPolicy;
use parquet::file::reader::{FileReader, SerializedFileReader};

use crate::helpers as common;

/// `batches` written by `par1`'s writer, or its error.
pub fn try_write_new(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    options: WriteOptions,
) -> Result<Bytes, String> {
    let mut out = Vec::new();
    let mut w = ParquetWriter::try_new_with(&mut out, Arc::clone(schema), options)
        .map_err(|e| e.to_string())?;

    for b in batches {
        w.write(b).map_err(|e| e.to_string())?;
    }

    w.finish().map_err(|e| e.to_string())?;
    Ok(Bytes::from(out))
}

/// The rows of `file` that `select` selects, read through the page index.
pub fn read_with_selection(file: &Bytes, select: &RowSelection) -> RecordBatch {
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
    let builder =
        ParquetRecordBatchReaderBuilder::try_new_with_options(file.clone(), options).unwrap();
    let schema = Arc::clone(builder.schema());
    let batches: Vec<_> = builder
        .with_row_selection(select.clone())
        .with_batch_size(1000)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    arrow::compute::concat_batches(&schema, &batches).unwrap()
}

/// Every error of writing `batches` with both writers; those containing
/// `INFO` are not failures (see [`not_info`]).
pub fn compare_with_reference(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriteOptions,
) -> Vec<String> {
    let mut errs = vec![];
    let new = match try_write_new(schema, batches, props.clone()) {
        Ok(f) => f,
        Err(e) => return vec![format!("new writer error {e}")],
    };

    let expected = common::concat(schema, batches);
    let (data, meta) = common::read(&new);
    let old = common::write_old(schema, batches, Some(props));
    let (old_data, old_meta) = common::read(&old);
    let lossy_alike = old_data.columns() == data.columns();

    if data.columns() != expected.columns() {
        errs.push(if lossy_alike {
            "INFO both writers lossy".to_string()
        } else {
            "DATA MISMATCH vs input".to_string()
        });

        for (c, (a, b)) in data.columns().iter().zip(expected.columns()).enumerate() {
            if a != b && !lossy_alike {
                let first = (0..a.len().min(b.len()))
                    .find(|&i| a.slice(i, 1) != b.slice(i, 1))
                    .unwrap_or_else(|| a.len().min(b.len()));

                errs.push(format!(
                    "  column {c}: len {} vs {}, first difference at row {first}",
                    a.len(),
                    b.len()
                ));
            }
        }
    }

    errs.extend(super::check_file_with(&new, Some(props)));

    // Every third row, read through the offset index
    let expected = if lossy_alike { data.clone() } else { expected };

    if expected.num_rows() > 0 {
        let n = expected.num_rows();
        let selectors: Vec<RowSelector> = (0..n)
            .map(|i| match i % 3 {
                1 => RowSelector::select(1),
                _ => RowSelector::skip(1),
            })
            .collect();

        let got = read_with_selection(&new, &RowSelection::from(selectors));

        // Row by row: `take` rejects some valid nested arrays, such as nulls
        // in a required child of a fixed-size list under null slots
        let rows: Vec<usize> = (0..n).filter(|i| i % 3 == 1).collect();

        for (c, col) in expected.columns().iter().enumerate() {
            let got = got.column(c);
            let same = got.len() == rows.len()
                && rows
                    .iter()
                    .enumerate()
                    .all(|(k, &i)| got.slice(k, 1).as_ref() == col.slice(i, 1).as_ref());

            if !same {
                errs.push(format!("column {c}: selected rows differ"));
            }
        }
    }

    if !lossy_alike {
        errs.push("INFO reference reads back differently".to_string());
    } else {
        errs.extend(compare_levels(&old, &new));
        errs.extend(compare_bloom_filters(&old, &new, props));
    }

    if old_meta.file_metadata().schema_descr().root_schema()
        != meta.file_metadata().schema_descr().root_schema()
    {
        errs.push("Parquet schemas differ".to_string());
    }

    if data.schema().fields() != old_data.schema().fields() {
        errs.push("Arrow schemas read back differ".to_string());
    }

    let (so, sn) = (common::summarize(&old_meta), common::summarize(&meta));
    let layout = |s: &[(i64, Vec<common::ChunkSummary>)]| s.iter().map(|r| r.0).collect::<Vec<_>>();

    if layout(&so) == layout(&sn) {
        for (rg, (a, b)) in so.iter().zip(&sn).enumerate() {
            for (c, (x, y)) in a.1.iter().zip(&b.1).enumerate() {
                if x != y {
                    errs.push(format!("rg {rg} col {c}: summary old {x:?}\n new {y:?}"));
                }
            }
        }
    } else if props.max_row_group_bytes().is_none() {
        errs.push(format!(
            "row group layout differs: {:?} vs {:?}",
            layout(&so),
            layout(&sn)
        ));
    }

    errs
}

/// The bloom filter of every column chunk of `file`, by row group.
pub fn bloom_filters(file: &Bytes) -> Vec<Vec<Option<Sbbf>>> {
    let reader = SerializedFileReader::new(file.clone()).unwrap();

    reader
        .metadata()
        .row_groups()
        .iter()
        .map(|rg| {
            rg.columns()
                .iter()
                .map(|c| Sbbf::read_from_column_chunk(c, file).unwrap())
                .collect()
        })
        .collect()
}

/// The differences between the bloom filters of `new` and of the
/// reference's file `old` of the same rows, both written with `props`: each
/// chunk has one in both or in neither, with equal bitsets. Files of other
/// row groups are not compared. Without filters for dictionary-encoded
/// chunks, a chunk that one writer wrote in pages of the fallback encoding
/// and the other with its dictionary only has a filter in one file: an
/// `INFO`.
pub fn compare_bloom_filters(old: &Bytes, new: &Bytes, props: &WriteOptions) -> Vec<String> {
    let (fo, fnew) = (bloom_filters(old), bloom_filters(new));
    let rows = |f: &Bytes| {
        let m = super::read_metadata(f);
        m.row_groups()
            .iter()
            .map(|r| r.num_rows())
            .collect::<Vec<_>>()
    };

    if rows(old) != rows(new) {
        return vec!["INFO bloom filters of other row groups not compared".to_string()];
    }

    let new_meta = super::read_metadata(new);
    let mut errs = vec![];
    for (rg, (a, b)) in fo.iter().zip(&fnew).enumerate() {
        for (c, (x, y)) in a.iter().zip(b).enumerate() {
            if new_meta.row_group(rg).column(c).column_type() == parquet::basic::Type::BOOLEAN {
                if y.is_some() {
                    errs.push(format!(
                        "rg {rg} col {c}: unexpected bloom filter on BOOLEAN column"
                    ));
                }
                continue;
            }
            match (x, y) {
                (Some(x), Some(y)) if super::bitset(x) != super::bitset(y) => errs.push(format!(
                    "rg {rg} col {c}: bloom filter bitsets differ, {} vs {} blocks",
                    x.num_blocks(),
                    y.num_blocks()
                )),
                (Some(_), Some(_)) | (None, None) => {}
                _ => errs.push(format!(
                    "{}rg {rg} col {c}: bloom filter in old {} new {}",
                    if props.bloom_filter_for_dictionary() {
                        ""
                    } else {
                        "INFO "
                    },
                    x.is_some(),
                    y.is_some()
                )),
            }
        }
    }

    errs
}

/// The differences between the levels and values of each leaf column of
/// `old` and `new`, over all row groups.
pub fn compare_levels(old: &Bytes, new: &Bytes) -> Vec<String> {
    let (a, b) = (super::file_levels(old), super::file_levels(new));
    let mut errs = vec![];
    for (c, (x, y)) in a.iter().zip(&b).enumerate() {
        let first = |p: &dyn Fn(usize) -> bool, n: usize| (0..n).find(|&i| p(i));
        let n = x.vals.len().min(y.vals.len());
        let diff = first(
            &|i| x.defs[i] != y.defs[i] || x.reps.get(i) != y.reps.get(i) || x.vals[i] != y.vals[i],
            n,
        );

        if x.vals.len() != y.vals.len() || diff.is_some() {
            errs.push(format!(
                "column {c}: levels differ from the reference: {} vs {} levels, first difference at {diff:?}",
                x.vals.len(),
                y.vals.len()
            ));
        }
    }

    if a.len() != b.len() {
        errs.push(format!("{} vs {} leaf columns", a.len(), b.len()));
    }

    errs
}

/// The errors of `errs` that are failures.
pub fn not_info(errs: &[String]) -> Vec<&String> {
    errs.iter().filter(|e| !e.contains("INFO")).collect()
}

/// Runs `case` for the seeds `start..start + count`, and fails with the seeds
/// whose errors include failures, printing the first ones.
pub fn run_seeds(
    start: u64,
    count: u64,
    case: impl Fn(u64) -> Vec<String> + std::panic::RefUnwindSafe,
) {
    let mut failed = vec![];
    for seed in start..start + count {
        let errs = match std::panic::catch_unwind(|| case(seed)) {
            Ok(e) => e,
            Err(p) => {
                let msg = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                vec![format!("PANIC {msg:?}")]
            }
        };

        if common::verbose() {
            for e in errs.iter().filter(|e| e.contains("INFO")) {
                eprintln!("seed {seed}: {e}");
            }
        }

        if !not_info(&errs).is_empty() {
            for e in errs.iter().take(12) {
                eprintln!("seed {seed}: {e}");
            }
            failed.push(seed);
        }
    }

    assert!(failed.is_empty(), "failing seeds {failed:?} (see stderr)");
}
