//! Sinks that fail: once, after a short write or not, at every write call;
//! or from a byte on, at every byte of a file with bloom filters at either
//! position and page indexes. A writer that keeps being used after the error
//! must not finish with `Ok` and a file that does not hold the rows it
//! accepted, and once a call failed every later call that writes must fail
//! and write nothing, `finish_into_inner` and `finish` included.
//!
//! `PAR1_FULL_TESTS=1` fails every write call and every byte rather than a
//! subset.

use crate::helpers;

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;
use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use par1_arrow::writer::{
    BloomFilterOptions, BloomFilterPosition, LeafColumn, ParquetWriter, WriteOptions,
};
use par1_tests::reference::write_options_to_parquet;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// Fails the `fail_at`-th call to `write` (1-based) after writing half of the
/// buffer in the call before, so `write_all` fails with a partial write.
struct Flaky {
    out: Vec<u8>,
    calls: usize,
    fail_at: usize,
    partial: bool,
}

impl Write for Flaky {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.calls += 1;

        if self.calls + 1 == self.fail_at && self.partial && buf.len() > 1 {
            let half = buf.len() / 2;
            self.out.extend_from_slice(&buf[..half]);
            return Ok(half);
        }

        if self.calls == self.fail_at {
            return Err(std::io::Error::other("injected failure"));
        }

        self.out.extend_from_slice(buf);

        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn batches() -> (SchemaRef, Vec<RecordBatch>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, true),
        Field::new("s", DataType::Utf8, false),
    ]));

    let batches = (0..6)
        .map(|b| {
            let n = 3000;
            let i: Int64Array = (0..n)
                .map(|k| (k % 9 != 0).then_some((b * n + k) as i64 * 7919 % 100_003))
                .collect();

            let s: StringArray = (0..n)
                .map(|k| Some(format!("v{}", (b * n + k) % 997)))
                .collect();

            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(i), Arc::new(s)]).unwrap()
        })
        .collect();

    (schema, batches)
}

fn options() -> WriteOptions {
    WriteOptions::new()
        .with_max_row_group_rows(Some(4000))
        .with_data_page_bytes(2000)
}

#[derive(Debug, PartialEq)]
enum Outcome {
    /// Finalizing returned an error.
    Error,
    /// Finalizing returned Ok and the file holds exactly the accepted rows.
    Ok,
    /// Finalizing returned Ok but the file is unreadable or holds other rows.
    Corrupt(String),
}

fn read_all(file: Bytes) -> Result<RecordBatch, String> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| e.to_string())?;
    let schema = Arc::clone(builder.schema());
    let batches: Vec<RecordBatch> = builder
        .build()
        .map_err(|e| e.to_string())?
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    arrow::compute::concat_batches(&schema, &batches).map_err(|e| e.to_string())
}

/// Writes every batch, ignoring errors after the first, then finishes, as a
/// caller that logs and carries on would.
fn run_scenario(new: bool, fail_at: usize, partial: bool, keep_going: bool) -> Outcome {
    let (schema, batches) = batches();
    let mut sink = Flaky {
        out: vec![],
        calls: 0,
        fail_at,
        partial,
    };
    let mut accepted = vec![];
    let opts = options();
    let outcome = if new {
        match ParquetWriter::try_new_with(&mut sink, Arc::clone(&schema), opts) {
            Err(_) => Outcome::Error,
            Ok(mut w) => {
                let mut failed = false;
                for b in &batches {
                    if failed && !keep_going {
                        break;
                    }
                    match w.write(b) {
                        Ok(()) => accepted.push(b.clone()),
                        Err(_) => failed = true,
                    }
                }
                match w.finish() {
                    Err(_) => Outcome::Error,
                    Ok(_) => Outcome::Ok,
                }
            }
        }
    } else {
        let ref_props = write_options_to_parquet(&opts, &schema).unwrap();
        match parquet::arrow::ArrowWriter::try_new(&mut sink, Arc::clone(&schema), Some(ref_props))
        {
            Err(_) => Outcome::Error,
            Ok(mut w) => {
                let mut failed = false;
                for b in &batches {
                    if failed && !keep_going {
                        break;
                    }
                    match w.write(b) {
                        Ok(()) => accepted.push(b.clone()),
                        Err(_) => failed = true,
                    }
                }
                match w.close() {
                    Err(_) => Outcome::Error,
                    Ok(_) => Outcome::Ok,
                }
            }
        }
    };
    match outcome {
        Outcome::Ok => {
            let file = Bytes::from(std::mem::take(&mut sink.out));
            match read_all(file) {
                Err(e) => Outcome::Corrupt(format!("unreadable: {e}")),
                Ok(got) => {
                    let want = arrow::compute::concat_batches(&schema, &accepted).unwrap();
                    if got == want {
                        Outcome::Ok
                    } else {
                        Outcome::Corrupt(format!(
                            "{} rows read, {} accepted",
                            got.num_rows(),
                            want.num_rows()
                        ))
                    }
                }
            }
        }
        o => o,
    }
}

fn sweep(new: bool, partial: bool, keep_going: bool) -> Vec<(usize, Outcome)> {
    let mut out = vec![];

    // Every write call with `PAR1_FULL_TESTS`, else the first ones and every
    // fifth after them
    let points = (1..200).filter(|&f| helpers::full() || f < 24 || f % 5 == 0);

    for fail_at in points {
        out.push((fail_at, run_scenario(new, fail_at, partial, keep_going)));
    }

    out
}

fn corrupt(v: &[(usize, Outcome)]) -> Vec<&(usize, Outcome)> {
    v.iter()
        .filter(|(_, o)| matches!(o, Outcome::Corrupt(_)))
        .collect()
}

#[test]
fn reference_never_reports_success_for_a_corrupt_file() {
    for partial in [false, true] {
        for keep_going in [false, true] {
            let old = sweep(false, partial, keep_going);
            assert!(
                corrupt(&old).is_empty(),
                "partial {partial} keep_going {keep_going}: {:?}",
                corrupt(&old)
            );
        }
    }
}

#[test]
fn close_after_a_sink_error_never_reports_success_for_a_corrupt_file() {
    let mut bad = vec![];
    for partial in [false, true] {
        for keep_going in [false, true] {
            let new = sweep(true, partial, keep_going);

            for c in corrupt(&new) {
                bad.push(format!(
                    "partial {partial} keep_going {keep_going} fail_at {}: {:?}",
                    c.0, c.1
                ));
            }
        }
    }

    assert!(bad.is_empty(), "{} cases:\n{}", bad.len(), bad.join("\n"));
}

/// One batch, a `flush_row_group` that fails after the sink took half of a
/// write, then `finish`, which must not report success for a file no reader
/// can open.
#[test]
fn close_after_a_failed_partial_flush() {
    let (schema, batches) = batches();
    let mut sink = Flaky {
        out: vec![],
        calls: 0,
        fail_at: 2,
        partial: true,
    };

    let mut w = ParquetWriter::try_new(&mut sink, Arc::clone(&schema)).unwrap();
    w.write(&batches[0]).unwrap();
    assert!(
        w.flush_row_group().is_err(),
        "the injected failure surfaces"
    );
    let closed = w.finish();
    let file = Bytes::from(std::mem::take(&mut sink.out));
    let read = read_all(file);

    assert!(
        closed.is_err() || read.is_ok(),
        "finish returned Ok, but the file does not read: {:?}",
        read.err()
    );
}

/// The same calls on `parquet::arrow::ArrowWriter`.
#[test]
fn reference_close_after_failed_flush() {
    let (schema, batches) = batches();
    let mut sink = Flaky {
        out: vec![],
        calls: 0,
        fail_at: 2,
        partial: true,
    };

    let mut w = parquet::arrow::ArrowWriter::try_new(&mut sink, Arc::clone(&schema), None).unwrap();
    w.write(&batches[0]).unwrap();
    let flushed = w.flush();
    let closed = w.close();
    let file = Bytes::from(std::mem::take(&mut sink.out));
    let read = read_all(file);
    assert!(flushed.is_err());
    assert!(closed.is_err() || read.is_ok());
}

/// A failed `flush_row_group` whose sink took nothing, then `finish`, which
/// must not write a file with the rows once and a second, empty row group.
#[test]
fn close_after_a_failed_flush_without_partial_write() {
    let (schema, batches) = batches();
    let mut sink = Flaky {
        out: vec![],
        calls: 0,
        fail_at: 1,
        partial: false,
    };

    let mut w = ParquetWriter::try_new(&mut sink, Arc::clone(&schema)).unwrap();
    w.write(&batches[0]).unwrap();
    assert!(w.flush_row_group().is_err());

    if w.finish().is_err() {
        return;
    }

    let file = Bytes::from(std::mem::take(&mut sink.out));
    let meta = parquet::file::metadata::ParquetMetaDataReader::new()
        .parse_and_finish(&file)
        .unwrap();

    let rows: Vec<i64> = meta.row_groups().iter().map(|r| r.num_rows()).collect();
    assert_eq!(rows, vec![3000]);
}

/// Takes `limit` bytes, the last of them in a short write if `partial`,
/// then fails every write; fails every flush if `fail_flush`.
#[derive(Debug, Default)]
struct Limited {
    /// Shared so callers can inspect bytes written across consuming calls.
    out: Rc<RefCell<Vec<u8>>>,
    limit: usize,
    partial: bool,
    fail_flush: bool,
}

impl Write for Limited {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut out = self.out.borrow_mut();
        let room = self.limit - out.len();

        if room >= buf.len() || (self.partial && room > 0) {
            let n = room.min(buf.len());
            out.extend_from_slice(&buf[..n]);
            return Ok(n);
        }

        Err(std::io::Error::other("full"))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self.fail_flush {
            true => Err(std::io::Error::other("flush")),
            false => Ok(()),
        }
    }
}

fn tail_batches() -> (SchemaRef, Vec<RecordBatch>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, true),
        Field::new("s", DataType::Utf8, false),
    ]));

    let batches = (0..3)
        .map(|b| {
            let n = 300;
            let i: Int64Array = (0..n)
                .map(|k| (k % 9 != 0).then_some((b * n + k) as i64 * 7919 % 100_003))
                .collect();

            let s: StringArray = (0..n)
                .map(|k| Some(format!("v{}", (b * n + k) % 97)))
                .collect();

            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(i), Arc::new(s)]).unwrap()
        })
        .collect();

    (schema, batches)
}

/// Bloom filters at `position`, column and offset indexes, two row groups.
fn tail_options(position: BloomFilterPosition) -> WriteOptions {
    WriteOptions::new()
        .with_bloom_filter(Some(BloomFilterOptions::new().with_ndv(50)))
        .with_bloom_filter_position(position)
        .with_max_row_group_rows(Some(450))
        .with_data_page_bytes(500)
}

/// The failure points of a file of `len` bytes whose last `tail` bytes
/// follow the rows: every byte of the tail, and of the rest every byte with
/// `PAR1_FULL_TESTS`, else every 11th.
fn limits(len: usize, tail: usize) -> impl Iterator<Item = usize> {
    (0..len).filter(move |&l| helpers::full() || l >= len - tail || l % 11 == 0)
}

/// The sequential calls of `ParquetWriter` up to `finish_into_inner` or
/// `finish`, with the sink failing at `limit`: after the first that fails,
/// every method is called and those that write must fail and leave the sink
/// as it is.
fn arrow_writer_case(
    position: BloomFilterPosition,
    limit: usize,
    partial: bool,
) -> Result<(), String> {
    let (schema, batches) = tail_batches();
    let sink = Limited {
        limit,
        partial,
        ..Default::default()
    };

    let mut w = ParquetWriter::try_new_with(sink, schema, tail_options(position))
        .map_err(|_| "try_new_with failed".to_string())?;
    let mut first = None;
    {
        let mut step = |name: &'static str, ok: bool| {
            if first.is_none() && !ok {
                first = Some(name);
            }
            first.is_none()
        };

        let _ = step("write", w.write(&batches[0]).is_ok())
            && step("write", w.write(&batches[1]).is_ok())
            && step("flush_row_group", w.flush_row_group().is_ok())
            && step("flush", w.flush().is_ok())
            && step("write", w.write(&batches[2]).is_ok());
    }

    if first.is_none() {
        let consumed = match limit % 2 {
            0 => w.finish_into_inner().map(|_| ()),
            _ => w.finish().map(|_| ()),
        };
        return match consumed {
            Err(_) => Ok(()),
            Ok(()) => Err("no call failed, yet the sink took only part of the file".to_string()),
        };
    }
    let first = first.unwrap();

    let held = w.inner().out.borrow().len();
    let mut ok = vec![];

    if w.write(&batches[0]).is_ok() {
        ok.push("write");
    }

    if w.flush_row_group().is_ok() {
        ok.push("flush_row_group");
    }

    if w.flush().is_ok() {
        ok.push("flush");
    }

    w.append_metadata("k", Some("v".to_string()));
    let m = w.metrics();
    let _ = (
        w.row_groups().len(),
        m.buffered_rows,
        m.estimated_row_group_bytes,
        m.memory_bytes,
        m.bytes_written,
    );

    let wrote = w.inner().out.borrow().len() != held;
    let consumed = match limit % 2 {
        0 => w.finish_into_inner().map(|_| ()),
        _ => w.finish().map(|_| ()),
    };

    if consumed.is_ok() {
        ok.push(if limit.is_multiple_of(2) {
            "finish_into_inner"
        } else {
            "finish"
        });
    }

    match (ok.is_empty(), wrote) {
        (true, false) => Ok(()),
        _ => Err(format!(
            "after {first} failed: {ok:?} succeeded, the sink took more bytes: {wrote}"
        )),
    }
}

/// The chunk-assembly calls of `ParquetWriter` (`begin_row_group` /
/// `RowGroupWriter`) with the sink failing at `limit`, as
/// [`arrow_writer_case`].
fn file_writer_case(
    position: BloomFilterPosition,
    limit: usize,
    partial: bool,
) -> Result<(), String> {
    let (schema, batches) = tail_batches();
    let sink = Limited {
        limit,
        partial,
        ..Default::default()
    };

    let out = Rc::clone(&sink.out);
    let mut w = ParquetWriter::try_new_with(sink, Arc::clone(&schema), tail_options(position))
        .map_err(|_| "try_new_with failed".to_string())?;
    let mut encoders = w.column_encoders().unwrap();
    let leaves = |b: &RecordBatch| -> Vec<LeafColumn> {
        schema
            .fields()
            .iter()
            .zip(b.columns())
            .flat_map(|(f, c)| LeafColumn::compute(f, c).unwrap())
            .collect()
    };

    let mut row_group =
        |w: &mut ParquetWriter<Limited>, b: &RecordBatch| -> Result<(), &'static str> {
            let mut rg = w.begin_row_group().map_err(|_| "begin_row_group")?;

            for (encoder, leaf) in encoders.iter_mut().zip(leaves(b)) {
                encoder.write(&leaf).unwrap();
                let mut chunk = encoder.finish_chunk().unwrap();
                rg.append(&mut chunk).map_err(|_| "append")?;
                encoder.recycle(chunk);
            }

            rg.finish().map_err(|_| "finish_row_group")
        };

    let mut first = None;
    for b in &batches {
        if let Err(name) = row_group(&mut w, b) {
            first = Some(name);
            break;
        }
    }

    let Some(first) = first else {
        return match w.finish() {
            Err(_) => Ok(()),
            Ok(_) => Err("finish succeeded, yet the sink took only part of the file".to_string()),
        };
    };

    let held = out.borrow().len();
    let mut ok = vec![];

    if row_group(&mut w, &batches[0]).is_ok() {
        ok.push("a row group");
    }

    if w.write_row_group(&mut []).is_ok() {
        ok.push("write_row_group");
    }

    if w.flush().is_ok() {
        ok.push("flush");
    }

    w.append_metadata("k", Some("v".to_string()));
    let _ = w.column_encoders();
    let wrote = out.borrow().len() != held;

    if w.finish().is_ok() {
        ok.push("finish");
    }

    match (ok.is_empty(), wrote) {
        (true, false) => Ok(()),
        _ => Err(format!(
            "after {first} failed: {ok:?} succeeded, the sink took more bytes: {wrote}"
        )),
    }
}

/// The length of the complete file, and of its part after the rows.
fn file_len(position: BloomFilterPosition) -> (usize, usize) {
    let (schema, batches) = tail_batches();
    let mut w = ParquetWriter::try_new_with(Vec::new(), schema, tail_options(position)).unwrap();
    for b in &batches {
        w.write(b).unwrap();
    }

    w.flush_row_group().unwrap();
    let rows = w.metrics().bytes_written as usize;
    let (_, file) = w.finish_into_inner().unwrap();
    (file.len(), file.len() - rows)
}

/// [`arrow_writer_case`] or [`file_writer_case`] at every limit of
/// [`limits`], the short write at the limit at every third.
fn sweep_limits(
    case: fn(BloomFilterPosition, usize, bool) -> Result<(), String>,
    position: BloomFilterPosition,
) {
    let (len, tail) = file_len(position);
    let mut bad = vec![];
    for limit in limits(len, tail) {
        for partial in [false, true] {
            if partial && !helpers::full() && !limit.is_multiple_of(3) {
                continue;
            }

            if let Err(e) = case(position, limit, partial) {
                bad.push(format!("partial {partial} limit {limit}/{len}: {e}"));
            }
        }
    }

    assert!(
        bad.is_empty(),
        "{} cases:\n{}",
        bad.len(),
        bad[..bad.len().min(20)].join("\n")
    );
}

#[test]
fn arrow_writer_calls_fail_after_a_failure_at_any_byte_filters_after_row_groups() {
    sweep_limits(arrow_writer_case, BloomFilterPosition::AfterRowGroup);
}

#[test]
fn arrow_writer_calls_fail_after_a_failure_at_any_byte_filters_at_end() {
    sweep_limits(arrow_writer_case, BloomFilterPosition::End);
}

#[test]
fn file_writer_calls_fail_after_a_failure_at_any_byte_filters_after_row_groups() {
    sweep_limits(file_writer_case, BloomFilterPosition::AfterRowGroup);
}

#[test]
fn file_writer_calls_fail_after_a_failure_at_any_byte_filters_at_end() {
    sweep_limits(file_writer_case, BloomFilterPosition::End);
}

/// Finalizing at any byte of the end of the file must fail rather than
/// returning a truncated sink.
#[test]
fn into_inner_fails_on_truncated_tail() {
    for position in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End] {
        let (len, tail) = file_len(position);
        let (schema, batches) = tail_batches();

        for limit in len - tail..len {
            let sink = Limited {
                limit,
                ..Default::default()
            };

            let mut w =
                ParquetWriter::try_new_with(sink, Arc::clone(&schema), tail_options(position))
                    .unwrap();

            for b in &batches {
                w.write(b).unwrap();
            }

            w.flush_row_group().unwrap();
            w.flush().unwrap();
            assert!(
                w.finish_into_inner().is_err(),
                "{position:?} limit {limit}: finish_into_inner succeeded"
            );
        }
    }
}

/// A footer that never reached the sink because flushing it failed.
#[test]
fn into_inner_fails_on_footer_flush_error() {
    let (schema, batches) = tail_batches();
    let sink = Limited {
        limit: usize::MAX,
        fail_flush: true,
        ..Default::default()
    };

    let mut w = ParquetWriter::try_new(sink, schema).unwrap();
    w.write(&batches[0]).unwrap();
    assert!(
        w.finish_into_inner().is_err(),
        "flush failed but finish_into_inner returned the sink"
    );
}
